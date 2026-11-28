"""Agent 系统提示：`prompts/answer.md` 的 system 段 + 工具使用规则。

**为什么复用 answer.md 而不是另写一份**：证据约束（只用证据、逐条标 [编号]、
版本冲突先说明适用版本）是全项目唯一的事实性护栏，换编排范式不该换掉它。
`create_agent` 只需要一段 system 字符串，所以这里取模板的 system 段原文，
user 段（问题/历史/证据）由 agent 的工具结果与消息历史自然承担。

代价是 `prompt_sha` 只覆盖 `prompts/` 里的文件，不覆盖本文件追加的工具段。
需要精确溯源时以 `prompt_sha` + `TOOL_GUIDE` 版本号一起记录。
"""

from __future__ import annotations

from src.prompts import load

# 改这段等于改判据：模型会不会在没检索时硬答，取决于第 1、4 条。
TOOL_GUIDE = """
【工具使用】
你可以调用 `rag_search` 在制度知识库中检索证据。

1. 问题涉及制度条款、账户类型、办理材料、流程、时限、审批权限时，**必须先检索再回答**；
   不得凭记忆或常识作答。
2. 优先一次检索解决问题；若返回证据明显不含答案，可以换更具体的查询再检索一次，
   **同一轮最多两次**。检索无果就如实说明，不要反复换说法试探。
3. 工具返回 JSON：`evidence` 是编号证据列表，每项含 `rank`、`doc_id`、`section`、`content`。
   引用时使用 `rank` 作为编号，形如 [3]；没有对应证据的结论不要写。
4. `query_status` 不是 `ok`，或 `evidence` 为空时，直接回答「知识库中未检索到相关依据」，
   并说明还需要什么信息，不得编造条款。
""".strip()


def answer_system_prompt() -> str:
    """拼装 agent 的 system prompt。模板取值失败就当场报错，不静默降级。"""
    template = load("answer")
    first = template.messages[0]
    system = getattr(getattr(first, "prompt", None), "template", None)
    if not isinstance(system, str) or not system.strip():
        raise ValueError("answer.md 的 system 段不可用，无法装配 agent 提示词")
    return f"{system.strip()}\n\n{TOOL_GUIDE}"
