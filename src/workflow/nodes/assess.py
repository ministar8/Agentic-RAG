"""assess：证据是否足够 + 决定下一步。

**决定在这里做，边只翻译**。本节点写 `decision`，`edges.follow_decision` 直接
返回它——路由函数里不再有任何判断，三个决策点（是否重试 / 如何补救 / 何时放弃）
全部落在节点里，可单测、可计数、可归因。

**两种判据，同一套决策**（`configurable.assess_mode`，缺省取 `settings.ASSESS_MODE`）：

| 模式 | 判据 | 是否调模型 |
|---|---|---|
| `heuristic`（默认） | 零参数：证据为空 / top-k 无一条来自语义路 | 否 |
| `llm` | ISSUP 式评判：模型读证据判「能否回答」 | **每题 1 次** |

**为什么不再用 top_score 阈值**：证据包的 score 是池内 min-max 归一后的混合分，
跨查询不可比，拿它当质量门限是假精度；且实测 15 个相关度信号方向全部相反
（失败时重排分反而更高），见 `data/eval/reports/assess_criterion.md`。

**干预必须与失败模式匹配**（这是本节点最重要的设计约束，依据
`data/eval/reports/rewrite_ceiling.md` 的实测）：

| 失败形态 | 判定原因 | 干预 | 依据 |
|---|---|---|---|
| 没有文档可用 | `no_evidence` | `rewrite` 换查询入口 | 无从展开，只能换入口 |
| 术语不匹配 | `semantic_miss`（仅 heuristic） | `rewrite` | 语义路全失；llm 模式由模型判 |
| 有文档但缺答案 | `llm_insufficient` | `expand` 扩大覆盖 | 覆盖 cov 2→4 名 +24.48pp；改写 −5.00pp |

旧实现把「有文档但缺答案」也交给改写，实测该干预**方向为负**——正确文档已在
候选里，改写只动召回入口，救不了证据组织。扩覆盖是同一份候选多取几份文档，
上界已用完美判据验证过（难集 100 题，84 题属多文档，故以「应命中集合被覆盖的比例」
为主指标：M 2→4 由 0.5252 升到 0.7700；「至少一份命中」的 any 口径因 M=2 已接近
饱和（0.91）只 +7.00pp，**两个口径的差距正说明瓶颈是多文档覆盖不全**）。

`max_attempts` 从 `RunnableConfig` 的 `configurable` 取，不读 state：state 会被
checkpointer 固化进会话，而旋钮应该每次调用可变。`config` 在节点里是注入的
普通 dict，单测时直接传 `{"configurable": {"max_attempts": 2}}` 即可。
"""

from __future__ import annotations

import re
import time

from langchain_core.runnables import RunnableConfig

from src.infra import settings as S
from src.infra.llm import get_chat_model
from src.prompts import load as load_prompt
from src.workflow.nodes._common import entry
from src.workflow.state import GraphState

DEFAULT_MAX_ATTEMPTS = 2

# 扩覆盖的目标文档份数。取 4 的依据：离线标定「答案在证据中」的覆盖率
# M=2 为 67.1%、M=4 为 89.5%；文档级 any_hit 由 0.9100 升到 0.9800（+7.00pp）。
# 再往上（M>4）收益递减而 token 线性增长，不作为默认。
EXPAND_GROUP_DOCS = 4

# 单条证据喂给判据的正文上限。8 条 × 240 字约 2K token，控制单次判据成本。
EVIDENCE_ITEM_CHARS = 240


def _signals(evidence: list[dict]) -> dict:
    """可计算的证据信号。**只记录不决策**的项也在里面，供后续标定阈值。"""
    n = len(evidence)
    dual = sum(1 for e in evidence if len(e.get("hit_by") or []) >= 2)
    semantic = sum(1 for e in evidence if "semantic" in (e.get("hit_by") or []))
    return {
        "n_evidence": n,
        "n_docs": len({e.get("doc_id") for e in evidence}),
        "dual_route": dual,
        "dual_route_ratio": round(dual / n, 3) if n else 0.0,
        "semantic_hit": semantic,
        "versions": sorted({e.get("version") or "" for e in evidence}),
    }


def render_evidence(evidence: list[dict]) -> str:
    """把证据渲染成判据可读的紧凑清单（标题 / 章节 / 效力 / 正文截断）。

    正文必须截断：分组证据包可能有 8 条整块正文，全量喂进去单次判据就要 6K+ token，
    而判据只需要判断「有没有对应条款」，不需要读完整段。

    Args:
        evidence: EvidencePack 的 evidence 列表。

    Returns:
        逐条形如 `[1] 标题 / 章节 / 效力 / 正文片段` 的多行文本。
    """
    lines = []
    for i, e in enumerate(evidence, 1):
        body = " ".join((e.get("content") or "").split())[:EVIDENCE_ITEM_CHARS]
        title = e.get("doc_title") or e.get("doc_id") or "未标标题"
        lines.append(
            f"[{i}] {title} / {e.get('section') or '未标章节'} / "
            f"{e.get('status') or '未知效力'} / {body}"
        )
    return "\n".join(lines)


# 判据输出的行首装饰：markdown 加粗/标题/引用/代码围栏与「判定：」之类前缀。
# 真模型常不按契约走（加 ``` 或 **），只认裸首行会让判据静默失效。
_LINE_DECOR_RE = re.compile(r"^[`*>#~\s]+|[\s`*]+$")
_LABEL_RE = re.compile(r"^(判定|结论|结果|输出)[：:]\s*")


def _clean_line(line: str) -> str:
    """去掉行首装饰与标签前缀，返回可比对的纯文本。"""
    return _LABEL_RE.sub("", _LINE_DECOR_RE.sub("", line.strip())).strip()


def parse_verdict(text: str) -> tuple[bool, str, bool]:
    """解析判据输出，返回 (是否充分, 完整说明, 是否解析成功)。

    **解析失败按「充分」放行**：判据是优化项而非安全项，判据坏了不该让每一题
    都误触发扩覆盖、白烧一次检索。但**不能静默**——第三返回值让调用方写一条
    `errors`，否则判据在半条链路上失效而 trace 完全看不出来。

    先认「不足 / 不充分」再认「充分」：前者与后者字形相近，顺序反了会把
    「不充分」判成充分。判定词只在前两行找，且要求**行首**，避免把
    「缺少：充分的条件」这类理由文字误读成结论。

    Args:
        text: 模型原始输出。

    Returns:
        (sufficient, 完整说明, 是否解析成功)。说明保留「缺少」「理由」两行，
        否则 trace 与评测报告里只剩「不足」两个字、无法归因。
    """
    raw = (text or "").splitlines()
    lines = [s for s in (_clean_line(x) for x in raw[:4]) if s]
    # 代码围栏清洗后可能只剩分隔符，剔除但不丢其它行
    lines = [s for s in lines if s.strip("`~- ")]
    detail = " | ".join(lines)[:200]
    for line in lines[:2]:
        if line.startswith(("不足", "不充分")) or "不充分" in line[:6]:
            return False, detail, True
        if line.startswith("充分"):
            return True, detail, True
    return True, f"判据输出无法解析，按充分放行：{detail[:80]}", False


def _early_verdict(reason: str, mode: str) -> dict:
    """早退路径的 verdict。字段集合必须与正常路径完全一致。

    `to_response` 把 verdict 原样透出，下游按 `verdict["mode"]` 归因时，
    少一个键就是 KeyError。曾有两个早退分支只写 3 个键、正常分支写 5 个。
    """
    return {"sufficient": False, "reason": reason, "signals": {}, "judge": None, "mode": mode}


def _llm_judge(
    state: GraphState, evidence: list[dict], cfg: dict
) -> tuple[bool, str, str | None, str | None]:
    """调模型判证据充分性；运行期故障与解析失败都按充分放行，但必须留痕。

    **模板错误不吞**：`format_messages` 抛错说明提示词契约坏了，属于代码 bug，
    静默降级会让整条链路悄悄失效；放在 try 外让它直接暴露。
    **模型运行期故障一律 fail-safe**：只捕 `LLMError` 不够，超时、返回结构异常、
    厂商 SDK 抛的裸异常都会让这一轮问答整个崩掉——判据是优化项，不值得这个代价。

    Args:
        state: 图状态（取 question）。
        evidence: 当前证据列表。
        cfg: `configurable` 字典（取 channel_id / model）。

    Returns:
        (sufficient, 说明, 错误类型或 None, 错误信息或 None)。
    """
    channel_id, model = cfg.get("channel_id"), cfg.get("model")
    msgs = load_prompt("assess").format_messages(
        evidence=render_evidence(evidence), question=state.get("question") or ""
    )
    try:
        content = get_chat_model(channel_id, model).invoke(msgs).content
    except Exception as e:  # noqa: BLE001 - 判据是优化项，任何运行期故障都降级
        return True, f"判据调用失败（{e}），按充分放行", type(e).__name__, str(e)

    text = content if isinstance(content, str) else str(content or "")
    sufficient, detail, parsed = parse_verdict(text)
    if not parsed:
        return True, detail, "VerdictParseError", detail
    return sufficient, detail, None, None


def assess(state: GraphState, config: RunnableConfig) -> dict:
    """判定证据是否足够，写 `decision` 决定下一步。

    决策优先级（不可随意调换，每一条都有实测依据，见模块 docstring 的表）：
    充分 → 超限 → 无证据可扩（改写）→ 扩覆盖 → 已扩过仍不足（降级）。
    """
    t0 = time.perf_counter()
    pack = state.get("pack")
    attempts = int(state.get("attempts") or 0)
    cfg = (config or {}).get("configurable") or {}
    # 不能用 `or DEFAULT`：max_attempts=0 是 falsy，会被静默替换成默认值 2
    raw = cfg.get("max_attempts")
    max_attempts = DEFAULT_MAX_ATTEMPTS if raw is None else int(raw)
    if max_attempts < 1:
        raise ValueError(f"max_attempts 必须 ≥ 1（至少检索一次），得到 {max_attempts}")

    raw_mode = cfg.get("assess_mode")
    # 显式传空串是配置错误，要暴露；不能用 `or` 静默换回默认（与 max_attempts=0 同类坑）
    mode = str(raw_mode if raw_mode is not None else S.ASSESS_MODE).strip().lower()
    if mode not in ("heuristic", "llm"):
        raise ValueError(f"assess_mode 必须是 heuristic 或 llm，得到 {mode!r}")

    # 检索层故障：pack 为 None 说明连证据包都没拿到，与「拿到空包」是两回事
    if pack is None:
        return {
            "verdict": _early_verdict("retrieval_error", mode),
            "decision": "generate",
            "trace": [entry(state, "assess", "verdict", "检索故障，直接收尾，不改写", t0)],
        }

    if pack.get("query_status") == "empty_query":
        return {
            "verdict": _early_verdict("empty_query", mode),
            "decision": "generate",
            "trace": [entry(state, "assess", "verdict", "归一后无检索价值，直接追问", t0)],
        }

    evidence = pack.get("evidence") or []
    sig = _signals(evidence)
    errors: list[dict] = []
    judge: str | None = None

    if not evidence:
        verdict = {
            "sufficient": False,
            "reason": "no_evidence",
            "signals": sig,
            "judge": judge,
            "mode": mode,
        }
        reason = "证据为空"
    elif mode == "llm":
        sufficient, judge, err_type, err_msg = _llm_judge(state, evidence, cfg)
        if err_type:
            errors.append(
                {
                    "turn": int(state.get("turn") or 0),
                    "node": "assess",
                    "attempt": attempts,
                    # 用异常类名，不硬编码 LLMError：解析失败也要能归因
                    "type": err_type,
                    "message": (err_msg or "")[:300],
                }
            )
        verdict = {
            "sufficient": sufficient,
            "reason": "llm_sufficient" if sufficient else "llm_insufficient",
            "signals": sig,
            "judge": judge,
            "mode": mode,
        }
        reason = f"判据判定：{judge}"
    elif sig["semantic_hit"] == 0:
        verdict = {
            "sufficient": False,
            "reason": "semantic_miss",
            "signals": sig,
            "judge": judge,
            "mode": mode,
        }
        reason = "top-k 无一条来自语义路，疑似术语不匹配"
    else:
        verdict = {
            "sufficient": True,
            "reason": "evidence_ok",
            "signals": sig,
            "judge": judge,
            "mode": mode,
        }
        reason = f"证据 {sig['n_evidence']} 块 / {sig['n_docs']} 份文档"

    current_group = state.get("group_docs")
    can_expand = current_group is None or int(current_group) < EXPAND_GROUP_DOCS

    if verdict["sufficient"]:
        decision = "generate"
    elif attempts >= max_attempts:
        decision = "generate"  # 超限：降级生成，显式标注证据不足
        reason += f"；已达上限 {max_attempts} 次，降级生成"
    elif verdict["reason"] in ("no_evidence", "semantic_miss"):
        decision = "rewrite"  # 入口失败：没有可展开的文档，只能换查询
        reason += f"；可改写重试（已检索 {attempts}/{max_attempts} 次）"
    elif can_expand:
        decision = "expand"  # 有文档但缺答案：同一份候选多取几份
        reason += f"；扩覆盖至 {EXPAND_GROUP_DOCS} 份文档（已检索 {attempts}/{max_attempts} 次）"
    else:
        decision = "generate"  # 已扩过仍不足：不再改写，降级并标注
        reason += f"；已扩至 {EXPAND_GROUP_DOCS} 份文档仍不足，降级生成"

    out: dict = {
        "verdict": verdict,
        "decision": decision,
        "trace": [
            entry(state, "assess", "verdict", reason, t0, decision=decision, mode=mode, **sig)
        ],
    }
    if decision == "expand":
        out["group_docs"] = EXPAND_GROUP_DOCS
    if errors:
        out["errors"] = errors
    return out
