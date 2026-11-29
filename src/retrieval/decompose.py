"""多意图查询分解与证据合并（检索策略，不是编排决策）。

**为什么在 retrieval/ 而不是图节点**：`attempts` 的契约是「本轮检索次数」，
且有不变量 `len(tried) == attempts`、assess 用 `attempts >= max_attempts` 判超限。
若分解做成图节点跑两次检索，attempts 记 1 还是 2 都会破坏契约。放在 `retrieve()`
内部则「一次工具调用 = 一次 attempt」，图、state、assess 全不受影响。
分解本质是查询→证据的变换，属检索策略，正是本层职责。

**判据检测的是查询结构，不是检索质量**：本项目已实测证明相关度类质量信号
方向相反（失败时分数反而更高，见 reports/assess_criterion.md），故质量判据不可行。
而「是否含多个意图」是表层可判定的，不依赖分数——这是本策略与自纠正判据的关键区别。

**合并用轮转，不用 RRF、不按分数排序**：
- 证据 `score` 是池内 min-max 归一后的混合分，**跨子查询不可比**，禁止按分数合并；
- RRF 按「两列表共现」加分，而模板/近重复块在两个子查询里都出现 → 被强化 → 实测更差
  （合并题上 RRF +3.7pp vs 轮转 +6.4pp）；
- 轮转强制覆盖多样性，且不依赖子查询顺序（配额法实测对顺序敏感）。

**触发器口径**：子句边界 `[，；,;]` + 通用多意图词；或文本含至少两个显式地域词。
**刻意不用题库构造常量**（`，另外，`/`；还有，`/`，顺带问下，`）——那等于用
测试数据的生成规则解测试数据，是信息泄漏。地域拆分不依赖「分别/地方」等比较词，
因为模型改写查询时可能丢失这些修饰词。

**局限**：无比较标记的多地域列举不会拆分；真实多意图查询也可能用「那…呢」
或「还想问」而无标记，这类仍会漏。地域拆分只解决「一次工具调用覆盖多个属地」，
不改变同一轮最多两次工具调用的预算。
"""

from __future__ import annotations

import re

from src.retrieval.contracts import EvidenceItem, EvidencePack
from src.retrieval.normalize import explicit_regions

# 子句边界 + 通用多意图词。不要求词后也有标点，故不同于题库构造模式。
_INTENT_RE = re.compile(r"[，；,;]\s*(?:另外|还有|以及|同时|顺带)")


def split_intents(query: str) -> list[str]:
    """按多意图标记或显式多地域比较切分；切不出两段则原样返回。"""
    parts = [p.strip() for p in _INTENT_RE.split(query or "") if p.strip()]
    if len(parts) >= 2:
        return parts
    regions = explicit_regions(query or "")
    if len(regions) >= 2:
        regional = []
        for keep in regions:
            text = query
            for other in regions:
                if other != keep:
                    text = text.replace(other, "")
            text = re.sub(r"\s+", " ", text)
            text = re.sub(r"([、,，;；])\1+", r"\1", text)
            text = re.sub(r"[、,，;；]\s*(?=的)", "", text).strip(" 、,，;；")
            if text:
                regional.append(text)
        if len(regional) >= 2:
            return regional
    return [query]


def merge_evidence(packs: list[EvidencePack], top_k: int) -> list[EvidenceItem]:
    """轮转合并各子查询的证据，按 chunk_id 去重，总数不超过 top_k。

    轮转而非拼接：拼接会让第一个子查询占满预算，失去分解的意义。
    去重后不足 top_k 时按轮转继续从更深处补齐；候选耗尽则返回实际条数
    （与 `pack()` 的「装得下才装」一致，不硬凑）。
    """
    lists = [p.get("evidence") or [] for p in packs]
    picked: list[EvidenceItem] = []
    seen: set[str] = set()
    depth = max((len(x) for x in lists), default=0)
    for i in range(depth):
        for lst in lists:
            if i >= len(lst):
                continue
            e = lst[i]
            cid = e.get("chunk_id")
            if cid in seen:
                continue
            seen.add(cid)
            picked.append(e)
            if len(picked) >= top_k:
                return _renumber(picked)
    return _renumber(picked)


def _renumber(evidence: list[EvidenceItem]) -> list[EvidenceItem]:
    """重编 rank：合并后的名次是新的，不能沿用各子查询内的旧 rank。"""
    out: list[EvidenceItem] = [{**e, "rank": i} for i, e in enumerate(evidence, start=1)]
    return out
