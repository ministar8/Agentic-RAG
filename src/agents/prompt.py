"""Agent 系统提示：`prompts/answer.md`（仅 system 段）+ 工具使用规则。

**为什么复用 answer.md 而不是另写一份**：证据约束（只用证据、逐条标 [编号]、
版本冲突先说明适用版本）是全项目唯一的事实性护栏，换编排范式不该换掉它。
`create_agent` 只需要一段 system 字符串；问题、历史与证据由 agent 的消息与
`rag_search` 的 ToolMessage 承担，所以 `answer.md` 不再有 user 段模板。

代价是 `prompt_sha` 只覆盖 `prompts/` 里的文件，不覆盖本文件追加的工具段。
`route_node` 将 `prompt_sha`、`TOOL_GUIDE_VERSION` 与 `TOOL_GUIDE_SHA` 组合后写入 meta，
保证工具指南变化可溯源。
"""

from __future__ import annotations

import hashlib

from src.prompts import load
from src.tools.contracts import MAX_TOOL_CALLS

TOOL_GUIDE_VERSION = "2026-11-29.3"

# 改这段等于改判据：模型会不会在没检索时硬答，取决于第 1、4 条。
TOOL_GUIDE = f"""
【工具使用】
你可以调用 `rag_search` 在制度知识库中检索证据。

1. 问题涉及制度条款、账户类型、办理材料、流程、时限、审批权限时，**必须先检索再回答**；
   不得凭记忆或常识作答。
2. 优先一次检索解决问题；查询必须保留问题中全部显式地域、账户类型和业务动作，
   多地比较首次查询就要覆盖所有地域，不得只写一个地域或替换账户类型。
   若返回证据明显不含答案，可以换更具体的查询再检索一次，**同一轮最多 {MAX_TOOL_CALLS} 次**。
   第二次只补仍缺失的地域或文档；检索无果就如实说明，不要反复换说法试探。
3. 工具返回文本：首行是 `query_status=ok`，随后是 `evidence:`；每条证据以
   `[rank] doc_id=... | doc_title=... | section=... | version=... | status=...` 开头，
   下一行是证据正文。结论用 `evidence_ranks` 引用这些实际出现的 rank；不得自行在 text 中
   书写 [编号]，不得推测或使用未出现的编号。多次检索时，已有证据的编号继续有效。
4. `query_status` 不是 `ok`，或没有 `evidence` 条目时，直接回答「知识库中未检索到相关依据」，
   并说明还需要什么信息，不得编造条款。

【最终答案输出】
完成检索后必须调用 `AnswerDraft` 结构化工具返回最终答案，不要在主消息文本中输出答案。
`claims[].text` 写不带引用标记的结论；`claims[].evidence_ranks` 填对应证据 rank。
程序会校验 rank 并负责把引用渲染到结论末尾；证据不足时也要通过 AnswerDraft 说明。
""".strip()

TOOL_GUIDE_SHA = hashlib.sha256(TOOL_GUIDE.encode("utf-8")).hexdigest()[:8]


def answer_system_prompt() -> str:
    """拼装 agent 的 system prompt。模板取值失败就当场报错，不静默降级。"""
    template = load("answer")
    first = template.messages[0]
    system = getattr(getattr(first, "prompt", None), "template", None)
    if not isinstance(system, str) or not system.strip():
        raise ValueError("answer.md 的 system 段不可用，无法装配 agent 提示词")
    return f"{system.strip()}\n\n{TOOL_GUIDE}"
