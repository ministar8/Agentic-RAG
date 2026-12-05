"""启动自检：把「服务起来了但检索不可用」挡在第一个用户请求之前。

**为什么不在 `infra/`**：`infra/` 是底座，`retrieval/` 会 import 它；自检要同时
摸 Qdrant、TEI、检索链与模型，放回 infra 就成了 `infra → retrieval` 的反向依赖。
自检只能放在最上层 `services/`。

失败分两类，只有一类阻断启动：
- 阻断（blocking）：缺配置、连不上、集合为空 —— 抛 `StartupError`，进程不该接流量；
- 提示（advisory）：不影响可用性，只进报告——例如清理上次进程被杀留下的 `running` 行。
  清理失败说明不了服务不可用，没理由把进程挡在门外。

自检不做「尽量修好」：连不上就是连不上，报清楚比自动降级更有用——降级会让
后面的失败看起来像检索质量问题。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from qdrant_client import models

from src.agents.contracts import ChatModelFactory
from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import aembed_query
from src.infra.llm import OpenAICompatibleChat, StubChat, build_chat_model
from src.infra.reranker import arerank_scores
from src.retrieval.bootstrap import awarmup as default_warmup
from src.retrieval.context import RetrievalContext
from src.services.threads import run_db

logger = logging.getLogger(__name__)

PROBE = "自检探针：单位银行结算账户开立材料"


@dataclass(frozen=True)
class Check:
    """一项自检结果。`blocking=False` 的失败只进报告，不阻断启动。"""

    name: str
    ok: bool
    detail: str
    elapsed_ms: float
    blocking: bool = True
    log_detail: str | None = None


class StartupError(RuntimeError):
    """阻断级自检失败。消息里带全部失败项，避免「修一个再起一次」。"""

    def __init__(self, failed: list[Check]) -> None:
        """把全部失败项拼进消息，避免「修一个再起一次」。"""
        self.failed = failed
        lines = "\n".join(f"  - {c.name}: {c.log_detail or c.detail}" for c in failed)
        super().__init__(f"启动自检失败（{len(failed)} 项）：\n{lines}")


async def _timed(name: str, fn: Callable[[], Awaitable[str]], *, blocking: bool = True) -> Check:
    """跑一项检查并计时；任何异常都翻译成可读结论，不向外抛。"""
    t0 = time.perf_counter()
    log_detail = None
    try:
        detail = await fn()
        ok = True
    except Exception as e:  # noqa: BLE001 - 自检要把任何异常翻译成可读结论
        logger.error("自检 %s 失败", name, exc_info=e)
        detail = "检查失败（详情见服务日志）"
        log_detail = f"{type(e).__name__}: {str(e)[:200]}"
        ok = False
    return Check(
        name,
        ok,
        str(detail),
        round((time.perf_counter() - t0) * 1000, 1),
        blocking,
        log_detail,
    )


async def _check_qdrant() -> str:
    cols = (await (await vs.get_async_client()).get_collections()).collections
    return f"Qdrant 可达（{len(cols)} 个集合）"


def _index_meta_count() -> int | None:
    if not C.INDEX_META.exists():
        return None
    count = json.loads(C.INDEX_META.read_text(encoding="utf-8")).get("count")
    if count is None:
        return None
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise RuntimeError(f"index_meta.json 的 count 无效：{count!r}")
    return count


async def _check_collection() -> str:
    client = await vs.get_async_client()
    collection = C.QDRANT_COLLECTION
    if not await client.collection_exists(collection):
        raise RuntimeError(f"集合 {collection} 不存在，先跑 python -m src.ingestion.indexer")
    info = await client.get_collection(collection)
    vectors = info.config.params.vectors
    if not isinstance(vectors, models.VectorParams):
        raise RuntimeError("集合必须使用单未命名向量配置")
    if vectors.size != C.EMBEDDING_DIM:
        raise RuntimeError(f"集合向量维度 {vectors.size} 与配置 {C.EMBEDDING_DIM} 不符")
    if vectors.distance != models.Distance.COSINE:
        raise RuntimeError(f"集合距离度量 {vectors.distance.value} 与配置 Cosine 不符")
    n = (await client.count(collection, exact=True)).count
    if n == 0:
        raise RuntimeError(f"集合 {collection} 为空")
    # 只判非空会放过残缺集合：rebuild 是 drop → 分批 upsert，中断后可能只剩几十点。
    # 元数据只在全部断言通过后才写，是可信基准，有就按它核对点数。
    want = _index_meta_count()
    if want is not None and n != want:
        raise RuntimeError(
            f"集合 {n} 点与元数据 {want} 点不符（疑似重建中断），"
            "先跑 python -m src.ingestion.indexer"
        )
    return f"集合校验通过：{n} 点 / {vectors.size} 维 / {vectors.distance.value}"


async def _check_embedding() -> str:
    vec = await aembed_query(PROBE)
    if vec.shape != (C.EMBEDDING_DIM,):
        raise RuntimeError(f"维度 {vec.shape} 与配置 {C.EMBEDDING_DIM} 不符")
    return f"向量服务可用（{C.EMBEDDING_DIM} 维）"


async def _check_rerank() -> str:
    scores = await arerank_scores(PROBE, ["单位银行结算账户开立需提交材料", "无关文本"])
    if len(scores) != 2:
        raise RuntimeError(f"返回 {len(scores)} 个分数，期望 2")
    return "重排服务可用"


async def _check_llm(*, probe: bool = False, model_factory: ChatModelFactory | None = None) -> str:
    """检查模型配置；`probe=True` 才发真实请求（可能产生费用）。

    **不用 `_llm_type` 这类私有字段分派，也不强转成具体客户端**：新增一种 provider 时，
    这里不该因为缺一个 `.model` 属性而抛 `AttributeError`，更不该把它误判成 stub。
    认识的实现才读具体字段，其余只报类型——自检宁可说得少，也不能说错。
    """
    factory = model_factory if model_factory is not None else build_chat_model
    model = factory(None, None)
    if isinstance(model, StubChat):
        return "stub（不联网，仅用于验证图）"
    if not isinstance(model, OpenAICompatibleChat):
        return f"{type(model).__name__}（未知客户端：仅校验构造，不探测联网）"
    label = getattr(model, "model", None) or "未命名"
    detail = f"模型 {label} 配置有效"
    if not probe:
        return f"{detail}（仅配置校验；--probe-llm 才发真实请求）"
    answer = (await model.ainvoke("只回复 OK。")).content
    return f"{detail}（真实请求成功，响应 {len(answer)} 字）"


async def _check_warmup(context: RetrievalContext | None = None) -> str:
    r = await (context.store.warmup() if context is not None else default_warmup())
    n = r["n_chunks"]
    want = _index_meta_count()
    if want is None:
        client = await vs.get_async_client()
        want = (await client.count(C.QDRANT_COLLECTION, exact=True)).count
    if n != want:
        raise RuntimeError(f"预热 {n} 块与元数据/集合 {want} 点不符")
    return f"{n} 块语料已预热（{r['elapsed_ms']} ms）"


async def preflight(
    *,
    warmup: bool = True,
    strict: bool = True,
    probe_llm: bool = False,
    retrieval_context: RetrievalContext | None = None,
    model_factory: ChatModelFactory | None = None,
    cleanup_stale: Callable[[], int] | None = None,
) -> list[Check]:
    """跑一遍自检。strict=True 时有阻断项失败就抛 `StartupError`。

    `cleanup_stale` 给启动路径用：传一个「把残留 running 行标成终态、返回处理条数」的
    回调（通常是 `RunStore.mark_stale_running`），清理结果作为**非阻断**项进报告。
    放在自检里而不是单独一步，是因为它和自检回答的是同一个问题——「现在能不能接流量」；
    多一条日志步骤反而容易被漏看。

    顺序有意为之：先做本地、最快失败的检查（僵尸清理、连接、集合），最后才预热语料
    ——预热会把 491 块全扫进内存，前面已经失败时没必要付这个成本。
    """
    checks: list[Check] = []
    if cleanup_stale is not None:

        async def _stale() -> str:
            # 走 run_db：回调是同步 SQLite（RunStore.mark_stale_running）。启动期虽然
            # 没有并发，但「同步 DB 一律出事件循环」是本层的不变量，这里不能开特例。
            n = await run_db(cleanup_stale)
            return f"清理 {n} 条僵尸 running 记录" if n else "无残留 running 记录"

        checks.append(await _timed("runs", _stale, blocking=False))

    checks.extend(
        [
            await _timed("qdrant", _check_qdrant),
            await _timed("collection", _check_collection),
            await _timed("embedding", _check_embedding),
            await _timed("rerank", _check_rerank),
            await _timed("llm", lambda: _check_llm(probe=probe_llm, model_factory=model_factory)),
        ]
    )
    if warmup:
        checks.append(await _timed("warmup", lambda: _check_warmup(retrieval_context)))

    failed = [c for c in checks if not c.ok and c.blocking]
    if strict and failed:
        raise StartupError(failed)
    return checks


def report(checks: list[Check]) -> str:
    """一行一项，给启动日志用。"""
    if not checks:
        return "（无检查项）"
    width = max(len(c.name) for c in checks)
    lines = []
    for c in checks:
        mark = "PASS" if c.ok else ("FAIL" if c.blocking else "WARN")
        detail = c.log_detail or c.detail
        lines.append(f"{mark}  {c.name:<{width}}  {c.elapsed_ms:>7.1f}ms  {detail}")
    return "\n".join(lines)


async def main(argv: list[str] | None = None) -> int:
    """命令行入口：跑自检并打印报告，有阻断项失败则退出码 1。"""
    import argparse

    from src.infra.logging import setup_logging

    ap = argparse.ArgumentParser(description="启动自检（Qdrant / TEI / 模型 / 语料预热）")
    ap.add_argument("--no-warmup", action="store_true", help="跳过语料预热")
    ap.add_argument("--no-strict", action="store_true", help="有失败也只报告，不抛错")
    ap.add_argument("--probe-llm", action="store_true", help="发送真实模型探针，可能产生 API 费用")
    args = ap.parse_args(argv)

    setup_logging()
    try:
        checks = await preflight(
            warmup=not args.no_warmup,
            strict=not args.no_strict,
            probe_llm=args.probe_llm,
        )
    except StartupError as e:
        print(e)
        return 1
    print(report(checks))
    return 0 if all(c.ok or not c.blocking for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
