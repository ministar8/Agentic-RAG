"""答案侧的引用指标：越界编号与无据断言。

这三个函数从旧编排的 `generate` 节点搬来：只依赖正则，不依赖图状态。
搬出的理由不是「换个地方放」，而是它们本来就不属于编排——「答案里有没有
编、引用有没有越界」是可复用判定，生产侧做答案质检、生成侧评测
（`evals/graph_eval.py`）都要用同一份实现，各写一份必然分叉。

`render_evidence` 的编号是引用校验的唯一依据：编号必须与 evidence 下标一致，
否则「合法引用」会系统性地判错。
"""

from __future__ import annotations

import re

# 引用标记：[1] [12]
CITE_RE = re.compile(r"\[(\d{1,3})\]")

# 事实信号：数字+单位、义务/禁止词、阈值词。只用来挑「最可能编」的分句，
# 宁可少报——把过渡句算进来，人工就得通读全文，抽检就退化成全检。
_FACT_RE = re.compile(
    r"\d+\s*(?:个?工作日|天|日|个月|月|年|元|万元|%|份|联|次)"
    r"|应当|必须|不得|禁止|需|应"
    r"|以上|以下|超过|不超过|至少|不少于|以内"
)

# 纯话语标记与「关于证据本身」的元陈述：不是对制度内容的事实断言，无需引用。
_DISCOURSE_RE = re.compile(
    r"^(需要说明的是|需要指出的是|值得注意的是|综上|综上所述|以下|因此|所以|另外|此外"
    r"|如你需要|如需|请提供|请补充|建议|也就是说|换言之)"
    r"|本轮证据|证据(中|里)?(没有|未|不足)|资料未覆盖|需查阅|才能回答|未给出"
)


def render_evidence(evidence: list[dict]) -> str:
    """把证据渲染成带编号的块。

    Args:
        evidence: EvidencePack 的 evidence 列表。

    Returns:
        逐条形如 `[1] 文档《标题》版本（效力）· 章节` 后接正文的文本；空列表返回「（无）」。
    """
    if not evidence:
        return "（无）"
    blocks = []
    for i, e in enumerate(evidence, 1):
        head = (
            f"[{i}] {e.get('doc_id', '')}《{e.get('doc_title', '')}》"
            f"{e.get('version', '')}（{e.get('status', '')}）· {e.get('section', '')}"
        )
        blocks.append(f"{head}\n{(e.get('content') or '').strip()}")
    return "\n\n".join(blocks)


def bad_citations(answer: str, n_evidence: int) -> list[int]:
    """答案里越界的引用编号，用于自动算「引用合法率」。

    Args:
        answer: 模型答案。
        n_evidence: 本轮证据条数，合法编号是 1..n_evidence。

    Returns:
        越界编号的升序去重列表。
    """
    return sorted({int(x) for x in CITE_RE.findall(answer) if not 1 <= int(x) <= n_evidence})


def uncited_claims(answer: str, max_items: int = 5) -> list[str]:
    """挑出「像事实陈述但没有引用」的**分句**——靶向抽检的入口。

    按分句切（含逗号）而不是整句：中文常用「依据 [1]，办理前还应完成身份识别」
    这种结构，整句看有引用，后半句的断言其实没有依据，按整句切会漏掉。

    但**引用在分句之后**时不能算无据：「A25 也明确"…"，… [2]」里前面的分句
    属于同一处已引用陈述，只是引用挂在句末。故判据是「本句内该分句**之后**
    还有没有引用」——有则跳过，无才是真正无据的 trailing 断言。

    本函数**不阻断生成**，只把高风险分句记进 trace，供人工只看这些；让它影响
    status 会把「文风问题」和「事实错误」混成一个标签，反而不可归因。

    Args:
        answer: 模型答案。
        max_items: 最多返回多少条，避免长答案把 trace 撑爆。

    Returns:
        截断到 60 字的无据分句列表。
    """
    out: list[str] = []
    for sent in re.split(r"[。！？\n]", answer or ""):
        if not sent.strip():
            continue
        parts = re.split(r"[，；]", sent)
        for i, part in enumerate(parts):
            # 去掉 markdown 项目符号与编号，否则「- 需要说明的是」躲过 ^ 锚点
            s = re.sub(r"^[-*•]\s*|^\d+[.、)]\s*", "", part.strip()).strip()
            if not s or CITE_RE.search(s):
                continue
            if CITE_RE.search("，".join(parts[i + 1 :])):
                continue  # 引用在本句后文，该分句属已引用陈述的一部分
            if _DISCOURSE_RE.search(s):
                continue
            if _FACT_RE.search(s):
                out.append(s[:60])
    return out[:max_items]
