"""启动自检：把「服务起来了但检索不可用」挡在第一个用户请求之前。

**为什么不在 `infra/`**：`infra/` 是底座，`retrieval/` 会 import 它；自检要同时
摸 Qdrant、TEI、检索链与模型，放回 infra 就成了 `infra → retrieval` 的反向依赖。
自检只能放在最上层 `service/`。

失败分两类，只有一类阻断启动：
- 阻断（blocking）：缺配置、连不上、集合为空 —— 抛 `StartupError`，进程不该接流量；
- 提示（advisory）：不影响可用性，只进报告（当前没有，预留给延迟类检查）。

自检不做「尽量修好」：连不上就是连不上，报清楚比自动降级更有用——降级会让
后面的失败看起来像检索质量问题。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import cast

from src.agents.contracts import ChatModelFactory
from src.infra import settings as C
from src.infra import vectorstore as vs
from src.infra.embeddings import aembed_query
from src.infra.llm import OpenAICompatibleChat, build_chat_model
from src.infra.reranker import arerank_scores
from src.retrieval.bootstrap import awarmup as default_warmup
from src.retrieval.context import RetrievalContext

PROBE = "自检探针：单位银行结算账户开立材料"


@dataclass(frozen=True)
class Check:
    """一项自检结果。`blocking=False` 的失败只进报告，不阻断启动。"""

    name: str
    ok: bool
    detail: str
    elapsed_ms: float
    blocking: bool = True


class StartupError(RuntimeError):
    """阻断级自检失败。消息里带全部失败项，避免「修一个再起一次」。"""

    def __init__(self, failed: list[Check]) -> None:
        """把全部失败项拼进消息，避免「修一个再起一次」。"""
        self.failed = failed
        lines = "\n".join(f"  - {c.name}: {c.detail}" for c in failed)
        super().__init__(f"启动自检失败（{len(failed)} 项）：\n{lines}")


async def _timed(name: str, fn: Callable[[], Awaitable[str]], *, blocking: bool = True) -> Check:
    """跑一项检查并计时；任何异常都翻译成可读结论，不向外抛。"""
    t0 = time.perf_counter()
    try:
        detail = await fn()
        ok = True
    except Exception as e:  # noqa: BLE001 - 自检要把任何异常翻译成可读结论
        detail = f"{type(e).__name__}: {str(e)[:200]}"
        ok = False
    return Check(name, ok, str(detail), round((time.perf_counter() - t0) * 1000, 1), blocking)


async def _check_qdrant() -> str:
    cols = (await (await vs.get_async_client()).get_collections()).collections
    return f"{C.QDRANT_HOST}:{C.QDRANT_PORT} 可达（{len(cols)} 个集合）"


async def _check_collection() -> str:
    client = await vs.get_async_client()
    if not await client.collection_exists(vs.COLLECTION):
        raise RuntimeError(f"集合 {vs.COLLECTION} 不存在，先跑 python -m src.ingestion.indexer")
    n = (await client.count(vs.COLLECTION, exact=True)).count
    if n == 0:
        raise RuntimeError(f"集合 {vs.COLLECTION} 为空")
    # 只判非空会放过残缺集合：rebuild 是 drop → 分批 upsert，中断后可能只剩几十点。
    # 元数据只在全部断言通过后才写，是可信基准，有就按它核对点数。
    if C.INDEX_META.exists():
        want = json.loads(C.INDEX_META.read_text(encoding="utf-8")).get("count")
        if want is not None and n != want:
            raise RuntimeError(
                f"集合 {n} 点与元数据 {want} 点不符（疑似重建中断），"
                "先跑 python -m src.ingestion.indexer"
            )
    return f"{vs.COLLECTION}：{n} 点"


async def _check_embedding() -> str:
    vec = await aembed_query(PROBE)
    if vec.shape != (C.EMBEDDING_DIM,):
        raise RuntimeError(f"维度 {vec.shape} 与配置 {C.EMBEDDING_DIM} 不符")
    return f"{C.EMBEDDING_URL} 可用（{C.EMBEDDING_DIM} 维）"


async def _check_rerank() -> str:
    scores = await arerank_scores(PROBE, ["单位银行结算账户开立需提交材料", "无关文本"])
    if len(scores) != 2:
        raise RuntimeError(f"返回 {len(scores)} 个分数，期望 2")
    return f"{C.RERANK_URL} 可用"


async def _check_llm(*, probe: bool = False, model_factory: ChatModelFactory | None = None) -> str:
    factory = model_factory if model_factory is not None else build_chat_model
    model = factory(None, None)
    if model._llm_type == "stub":
        return "stub（不联网，仅用于验证图）"
    compatible = cast(OpenAICompatibleChat, model)
    detail = f"{compatible.model} @ {compatible.base_url}"
    if not probe:
        return f"{detail}（仅配置校验；--probe-llm 才发真实请求）"
    answer = (await model.ainvoke("只回复 OK。")).content
    return f"{detail}（真实请求成功，响应 {len(answer)} 字）"


async def _check_warmup(context: RetrievalContext | None = None) -> str:
    r = await (context.store.warmup() if context is not None else default_warmup())
    return f"{r['n_chunks']} 块语料已预热（{r['elapsed_ms']} ms）"


async def preflight(
    *,
    warmup: bool = True,
    strict: bool = True,
    probe_llm: bool = False,
    retrieval_context: RetrievalContext | None = None,
    model_factory: ChatModelFactory | None = None,
) -> list[Check]:
    """跑一遍自检。strict=True 时有阻断项失败就抛 `StartupError`。

    顺序有意为之：先测连接与集合（最快失败、最贵修复），最后才预热语料
    ——预热会把 491 块全扫进内存，前面已经失败时没必要付这个成本。
    """
    checks = [
        await _timed("qdrant", _check_qdrant),
        await _timed("collection", _check_collection),
        await _timed("embedding", _check_embedding),
        await _timed("rerank", _check_rerank),
        await _timed("llm", lambda: _check_llm(probe=probe_llm, model_factory=model_factory)),
    ]
    if warmup:
        checks.append(await _timed("warmup", lambda: _check_warmup(retrieval_context)))

    failed = [c for c in checks if not c.ok and c.blocking]
    if strict and failed:
        raise StartupError(failed)
    return checks


def report(checks: list[Check]) -> str:
    """一行一项，给启动日志用。"""
    width = max(len(c.name) for c in checks)
    lines = []
    for c in checks:
        mark = "PASS" if c.ok else ("FAIL" if c.blocking else "WARN")
        lines.append(f"{mark}  {c.name:<{width}}  {c.elapsed_ms:>7.1f}ms  {c.detail}")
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
