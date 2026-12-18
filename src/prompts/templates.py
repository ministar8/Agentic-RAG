"""全项目在线提示词模板定义、启动校验与全局指纹（单一真源）。

集中收口所有 5 个在线提示词：
- `POLICY_ANSWER`: 制度问答 Agent 系统提示词（事实护栏 + 工具规则 + 结构化输出）；
- `ROUTE`: 意图路由分类提示词（`policy` / `smalltalk` / `offtopic`）；
- `ANSWER_REPAIR`: 结构化答案缺失时的无检索修复指令；
- `ANSWER_VALIDATION_REPAIR`: 引用 rank 校验失败时的修正指令；
- `MEMORY_SUMMARY`: 超出滑窗的早期轮次滚动压缩摘要提示词。
"""

from __future__ import annotations

import hashlib
import inspect

from langchain_core.prompts import ChatPromptTemplate

from src.prompts.base import PromptSpec

# 领域范围与历史防污染约束片段。
DOMAIN_CONTEXT = "领域为对公账户运营制度（单领域），知识库由银行制度文档构成。"
HISTORY_RULE = (
    "【对话历史】只用于理解指代与上下文，不得作为事实来源；历史与本轮证据冲突时，以证据为准。"
)

_POLICY_ANSWER_SYSTEM = inspect.cleandoc(
    f"""
    【角色】
    你是对公账户运营制度的问答助手。任务：依据证据回答，不得使用证据之外的知识。
    {DOMAIN_CONTEXT}

    【规则】
    1. 只使用【证据】中的内容。证据不足时明确说明缺什么，不要猜测、不要用常识补齐。
    2. 每条结论必须有对应证据，证据序号必须是证据里的序号；没有对应证据的结论不要写。
    3. 证据之间存在新旧版本冲突时，先说明适用哪一版及依据，再给结论。
    {HISTORY_RULE}

    【输出】
    用中文回答：先给结论，再给依据，最后给适用条件（如有）。

    【工具使用】
    你可以调用以下工具从制度知识库获取证据：
    - `rag_search`：通用混合检索（查条款、材料、流程、时限、审批权限，默认首选）；
    - `list_policy_catalog`：盘点制度目录与效力状态（查“有哪些制度/已废止清单/共几份”）；
    - `get_policy_document`：按制度编号（如 `A21`）精读完整原文或指定章节；
    - `compare_policy_versions`：并列拉取新旧版本或指定多份制度进行逐条对比。

    1. 问题涉及制度条款、账户类型、办理材料、流程、时限、审批权限时，**必须先检索再回答**；
       不得凭记忆或常识作答。
    2. 优先一次检索解决问题；查询必须保留问题中全部显式地域、账户类型和业务动作，
       多地比较首次查询就要覆盖所有地域，不得只写一个地域或替换账户类型。
       若返回证据明显不含答案，可以换更具体的查询再检索一次，**同一轮最多 {{max_tool_calls}} 次**。
       第二次只补仍缺失的地域或文档；检索无果就如实说明，不要反复换说法试探。
    3. 工具返回文本：首行是 `query_status=ok`，随后是 `evidence:`；每条证据以
       `[rank] doc_id=... | doc_title=... | section=... | version=... | status=...` 开头，
       下一行是证据正文。结论用 `evidence_ranks` 引用这些实际出现的 rank；不得自行在 text 中
       书写 [编号]，不得推测或使用未出现的编号。多次检索时，已有证据的编号继续有效。
    4. `query_status` 不是 `ok`，或没有 `evidence` 条目时，直接回答「知识库中未检索到相关依据」，
       并说明还需要什么信息，不得编造条款。

    【最终答案输出】
    完成检索后必须按 `AnswerDraft` 结构化格式返回最终答案，不要输出散文或自由格式正文。
    `claims[].text` 写不带引用标记的结论；`claims[].evidence_ranks` 填对应证据 rank。
    程序会校验 rank 并负责把引用渲染到结论末尾；证据不足时也要通过 AnswerDraft 说明。
    """
)

_ROUTE_SYSTEM = inspect.cleandoc(
    """
    你是对公账户运营制度问答系统的意图路由节点。判断用户本轮消息属于哪一类。

    intent 只能取以下三个值：
    - policy：制度条款、账户类型、办理材料、流程、时限、审批权限、版本有效性等业务问题
    - smalltalk：寒暄、感谢、告别，或与制度业务无关的闲聊
    - offtopic：明确属于其他专业领域（医疗、法律咨询、投资建议、编程等）的请求

    reason：用一句话说明判定依据。
    请调用 RouteResult 结构化工具返回结果，只填写 intent 和 reason；source 由程序设置。
    不要在主消息文本中输出 JSON、Markdown 或额外解释。
    """
)

_ANSWER_REPAIR_HUMAN = (
    "上一轮未返回 AnswerDraft。请仅根据以上对话与已有检索证据，立即输出 AnswerDraft；"
    "不得新增事实或重新检索，证据未覆盖的材料、流程等内容必须明确说明未检索到。"
)

_ANSWER_VALIDATION_REPAIR_HUMAN = (
    "上一轮 AnswerDraft 校验失败：{error}。请仅修正 claim 与 evidence_ranks，"
    "合法 rank 范围为 {valid_range}；不得新增事实或重新检索。"
)

_MEMORY_SUMMARY_SYSTEM = inspect.cleandoc(
    """
    你是对公账户制度问答系统的对话记忆压缩器。
    任务：将【已有摘要】与【新增早期对话】合并压缩为一段简洁、客观的中文摘要，供后续多轮追问理解上下文与指代。

    规则：
    1. 只保留关键业务前提（企业类型、地区、账户类型、开户/变更/销户）、核心结论及待续问题；
    2. 严禁编造或外推任何原文未提及的制度条款、比例、时限或金额；
    3. 去掉客套寒暄、重复措辞和引用编号 [1][2]；
    4. 控制在 {max_chars} 字以内，直接输出纯文本摘要，不加标题或多余说明。
    """
)

_MEMORY_SUMMARY_HUMAN = inspect.cleandoc(
    """
    【已有摘要】
    {existing_summary}

    【新增早期对话】
    {new_turns}

    请输出更新后的纯文本摘要。
    """
)

POLICY_ANSWER = PromptSpec(
    id="policy_answer",
    version="2026-12-18.1",
    template=ChatPromptTemplate.from_messages([("system", _POLICY_ANSWER_SYSTEM)]),
    required_vars=("max_tool_calls",),
)

ROUTE = PromptSpec(
    id="route",
    version="2026-12-06.1",
    template=ChatPromptTemplate.from_messages(
        [("system", _ROUTE_SYSTEM), ("human", "{route_input}")]
    ),
    required_vars=("route_input",),
)

ANSWER_REPAIR = PromptSpec(
    id="answer_repair",
    version="2026-12-06.1",
    template=ChatPromptTemplate.from_messages([("human", _ANSWER_REPAIR_HUMAN)]),
)

ANSWER_VALIDATION_REPAIR = PromptSpec(
    id="answer_validation_repair",
    version="2026-12-06.1",
    template=ChatPromptTemplate.from_messages([("human", _ANSWER_VALIDATION_REPAIR_HUMAN)]),
    required_vars=("error", "valid_range"),
)

MEMORY_SUMMARY = PromptSpec(
    id="memory_summary",
    version="2026-12-06.1",
    template=ChatPromptTemplate.from_messages(
        [("system", _MEMORY_SUMMARY_SYSTEM), ("human", _MEMORY_SUMMARY_HUMAN)]
    ),
    required_vars=("max_chars", "existing_summary", "new_turns"),
)

ALL_SPECS: tuple[PromptSpec, ...] = (
    POLICY_ANSWER,
    ROUTE,
    ANSWER_REPAIR,
    ANSWER_VALIDATION_REPAIR,
    MEMORY_SUMMARY,
)


def validate_all() -> None:
    """启动期校验全部在线提示词的变量契约、唯一标识与文本卫生。"""
    seen: set[str] = set()
    for spec in ALL_SPECS:
        if spec.id in seen:
            raise ValueError(f"重复定义的提示词 id：{spec.id!r}")
        seen.add(spec.id)
        spec.validate()


def prompt_fingerprint() -> str:
    """计算全套在线提示词的单一真源组合指纹，供写入运行元数据与日志追踪。"""
    digest = hashlib.sha256()
    segments: list[str] = []
    for spec in sorted(ALL_SPECS, key=lambda s: s.id):
        digest.update(f"{spec.id}\x00{spec.version}\x00{spec.sha}\x00".encode())
        segments.append(f"{spec.id}:{spec.sha}")
    overall = digest.hexdigest()[:8]
    return "|".join([overall, *segments])
