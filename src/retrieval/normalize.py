"""查询归一：纯规则，不调 LLM（在线链第 ① 步）。

职责：
1. 全半角统一（NFKC）、去口语填充、压缩空白；
2. 领域别名归一：变体术语替换成规范词，并给出扩展词供关键词路使用；
3. 抽线索：账户类型 / 地域 / 时间·版本指向，产出**条件化**的过滤候选。

版本过滤候选只在 `time_mode == "current"` 时给出（D25：一刀切实测
整体 −3.53pp，问「当时的规定」的题 −19.37pp）。U06 定稿的三类指向：
`version_conflict`（新旧对照，新旧都要）/ `historical`（问历史时点）/
`current`（问现行，默认）——前两类均不施加过滤。

`clues` 里的账户类型 / 地域 / 日期**当前不参与排序**，只随证据包输出供诊断与溯源：
payload 里没有 city 字段，地域不能当 filter；若要利用，只能对 doc_title 做字面
加权，属**未验证的升级路径**（未做 A/B，不得当作已生效能力引用）。
"""

from __future__ import annotations

import re
import unicodedata

from src.retrieval.contracts import NormalizedQuery, QueryClues, TimeMode

# 口语填充：去掉不损失检索信息
_FILLERS = (
    "请问",
    "帮我",
    "我想知道",
    "我想",
    "我想问",
    "麻烦",
    "你好",
    "您好",
    "告诉",
    "说说",
    "讲讲",
    "解释一下",
    "解释",
    "介绍一下",
    "介绍",
    # 「动词+一下」必须整词剥：只剥「一下」会在句尾留下悬空的「说/讲」
    "说一下",
    "讲一下",
    "聊一下",
    "问一下",
    "请教一下",
    "看一下",
    "一下",
    "什么呢",
    "么呢",
    "呀",
    "啊",
    "呢",
    "吗",
    "吧",
    "咯",
    "这个",
    "那个",
    "一个",
    "相关",
    "关于",
    "对于",
)

# 受保护的领域词：以填充词开头/结尾，剥离前必须让位
# （否则「介绍信」被剥成「信」、「解释权」成「权」、「一下子」成「子」）
_PROTECTED = (
    "介绍信",
    "解释权",
    "解释说明",
    "一次性",
    "一下子",
    "一个人",
    "相关部门",
    "相关文件",
    "相关规定",
    "相关信息",
    "相关要求",
    "相关内容",
    "相关条款",
    "相关业务",
    "相关材料",
    "相关手续",
    "相关账户",
    "相关凭证",
)

# 领域别名组：任一变体出现在查询里 → 替换为组内首个（规范词），
# 组内其他词加入扩展词表（给关键词路补召回）。
ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("对公账户", "单位银行结算账户", "对公结算账户", "单位账户", "对公户"),
    ("基本存款账户", "基本账户", "基本户"),
    ("一般存款账户", "一般账户", "一般户"),
    ("专用存款账户", "专用账户", "专用户"),
    ("临时存款账户", "临时账户", "临时户"),
    ("开立账户", "开户", "开立", "开设账户"),
    ("撤销账户", "销户", "注销账户", "关闭账户", "撤销"),
    ("账户变更", "变更", "信息变更", "变更账户"),
    ("预留印鉴", "印鉴", "预留印章"),
    ("尽职调查", "尽调"),
    ("大额交易", "大额"),
    ("反洗钱", "洗钱"),
)

# 账户类型线索。**当前只随证据包输出供诊断，不参与排序**：
# 曾设想对 doc_title 做字面加权，但未做 A/B、无加权代码，不得当作已生效能力。
_ACCOUNT_TYPES = (
    "基本存款账户",
    "一般存款账户",
    "专用存款账户",
    "临时存款账户",
    "基本户",
    "一般户",
    "专用户",
    "临时户",
    "核准类",
    "备案类",
    "工程款",
    "保证金",
    "预算单位",
    "异地",
    "外币",
)

# 地域线索（doc_title 里出现的范围词）
_REGIONS = (
    "全国",
    "北京",
    "上海",
    "天津",
    "重庆",
    "广东",
    "深圳",
    "江苏",
    "苏州",
    "浙江",
    "四川",
    "成都",
    "湖北",
    "武汉",
    "陕西",
    "西安",
    "山东",
    "青岛",
    "福建",
    "厦门",
    "辽宁",
    "大连",
    "河南",
    "湖南",
    "安徽",
    "江西",
    "河北",
    "山西",
    "云南",
    "贵州",
    "广西",
    "新疆",
    "西藏",
    "内蒙古",
    "宁夏",
    "青海",
    "甘肃",
    "海南",
    "吉林",
    "黑龙江",
)

# ── 时间 / 版本指向（三类，决定是否施加现行过滤）────────────────
# version_conflict：新旧对照（「还能按旧的吗」「按哪版执行」「废止版」）——
#   答案常需同时引用新旧两版，过滤会删掉半份答案（实测该类 −19.4pp）。
# historical：问历史时点的规定（「当时」「2019年3月的」）——需要旧版，不过滤。
# current：问现行（默认）——tier 4 才施加 status=现行有效。

# 版本对照表述（命中即 version_conflict，优先于 historical）
_CONFLICT_MARKERS = (
    "废止",
    "旧规程",
    "旧文件",
    "旧规定",
    "旧版",
    "旧表",
    "旧模板",
    "旧参数",
    "旧值",
    "旧数字",
    "旧口径",
    "旧要求",
    "旧流程",
    "老办法",
    "老规定",
    "老同事",
    "年前的",
    "还在用",
    "新旧",
    "两版",
    "哪版",
    "哪套",
    "哪份",
    "哪一份有效",
    "修订稿",
    "征求意见稿",
    "送审稿",
    "修订前",
    "修改前",
    "调整前",
    "原来那套",
    "原来的",
    "沿用",
    "还按这个",
    "还按那个",
    "还能按",
    "还能拿",
    "混入",
    "同时返回",
    "同时给出",
    "都检索到",
    "还能检索到",
    "同时显示",
    "判断哪",
    "按哪版",
    "看哪版",
    "按哪套",
    "以哪",
)

# 历史时点表述。
# 「已废止 / 废止前」不在此列：两词都含「废止」，会先命中 _CONFLICT_MARKERS
# 被判成 version_conflict（原表里这两个词永远不可达）。两类都不施加过滤、
# 行为等价，故删掉死条目，避免后来人以为它们有独立语义。
# 「失效前」不含任何冲突词，仍然可达，保留。
_HISTORICAL_MARKERS = (
    "当时",
    "那时",
    "那会",
    "以前",
    "之前",
    "原先",
    "原规定",
    "过去",
    "当年",
    "曾经",
    "最初",
    "去年",
    "前年",
    "失效前",
)

# 「不看历史」类负向上下文：提到历史但明确排除，不判 historical
_NEG_HISTORY_RE = re.compile(r"(不看|不说|别提|不谈|不考虑)历史")

# 显式日期（2019年3月 / 3月15日）；紧跟事件动词的是**事件日期**而非规则时点
_DATE_RE = re.compile(
    r"(20\d{2})\s*年(?:\s*\d{1,2}\s*月)?(?:\s*\d{1,2}\s*日)?|\d{1,2}\s*月\s*\d{1,2}\s*日"
)
_EVENT_VERBS = (
    "受理",
    "启用",
    "开户",
    # 以下与 ALIAS_GROUPS 的事件动词兄弟词保持同步：漏一个就会让同义问法
    # 翻转 time_mode（「2019年3月开户的…」判 current，换成「开立」判 historical，
    # 于是问现行的题混入已废止块）。改别名组时必须同步这里。
    "开立",
    "开设",
    "变更",
    "修改",
    "销户",
    "注销",
    "撤销",
    "关闭",
    "新办",
    "新受理",
    "申请",
    "通过",
    "提交",
    "交",
    "办",
    "续办",
    "刚办",
    "刚申请",
    "新收",
    "收的",
    "存入",
    "发起",
    "续存",
)

# 有检索价值的字符：数字 / 拉丁字母 / CJK。标点与空白不算。
_CONTENT_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")


def _strip_edge_fillers(text: str) -> str:
    """只从查询首尾剥离口语填充，不动中间。

    两个约束：
    1. 整串 replace 会误伤领域词（介绍信→信、解释权→权、一下子→子），
       所以只动首尾；
    2. 首尾也可能恰好落在领域词上——「介绍信的开立流程」以「介绍」开头，
       只做第 1 条仍会剥成「信的开立流程」。命中 `_PROTECTED` 的那一侧不剥。

    另外必须**先剥最长前缀、再剥最长后缀**，不能逐词同时试两侧：
    「请问一下」会被「问一下」从尾部命中而剥成「请」。

    受保护判定必须**每轮基于当前文本重算**：剥掉「请问」后，
    「请问介绍信怎么开立」已变成受保护词开头，沿用剥离前的判定会继续
    剥成「信怎么开立」（同理「麻烦解释一下解释权」→「权」）。

    中间残留的填充词对检索几乎无害（BM25 侧另有停用词表），安全优先。
    """
    fillers = sorted(_FILLERS, key=len, reverse=True)
    changed = True
    while changed and text:
        changed = False
        if not any(text.startswith(p) for p in _PROTECTED):
            for f in fillers:
                if text.startswith(f) and text[len(f) :].strip():
                    text = text[len(f) :].lstrip()
                    changed = True
                    break
        if changed:
            continue
        if not any(text.endswith(p) for p in _PROTECTED):
            for f in fillers:
                if text.endswith(f) and text[: -len(f)].strip():
                    text = text[: -len(f)].rstrip()
                    changed = True
                    break
    return text


def _replace_aliases(text: str) -> tuple[str, list[str]]:
    """把变体术语替换为规范词，返回（新文本, 扩展词）。

    只做「长词优先、长度 ≥3」的替换，短动词（开立/销户/变更等）只扩展不替换——
    否则「开立临时户」会被替成「开立账户临时存款账户」这种叠词。
    规范词已在文中时只扩展不替换，避免「基本存款账户和基本户」被替成
    「基本存款账户和基本存款账户」。
    """
    expansions: list[str] = []
    variants = sorted(
        ((w, g) for g in ALIAS_GROUPS for w in g[1:]),
        key=lambda x: -len(x[0]),
    )
    for w, group in variants:
        if len(w) < 3:
            if w in text:
                expansions.extend(x for x in group if x != w and x not in text)
            continue
        if w in text:
            if group[0] not in text:
                text = text.replace(w, group[0])
            expansions.extend(x for x in group if x != group[0] and x not in text)
    return text, list(dict.fromkeys(expansions))


def explicit_regions(text: str) -> list[str]:
    """按出现顺序返回文本中显式提到的地域词。"""
    return sorted((region for region in _REGIONS if region in text), key=text.index)


def has_content(text: str) -> bool:
    """归一后的文本是否还有检索价值（空查询护栏的判据）。

    判为「无内容」的三类：空串、纯标点/空白、**只剩口语填充词**。
    第三类是本函数存在的理由：`请问一下` 归一后剩 `一下`，字符非空、
    但对检索与生成都没有信息量，必须与真空查询同等对待。

    判据放在归一模块而不是 pipeline，是因为填充词表在这里；pipeline 只消费
    结论，避免两处各维护一份词表。
    """
    if not text or not _CONTENT_RE.search(text):
        return False
    rest = text
    for f in sorted(_FILLERS, key=len, reverse=True):
        rest = rest.replace(f, "")
    return bool(_CONTENT_RE.search(rest))


def normalize(query: str) -> NormalizedQuery:
    """归一化查询并抽线索。纯规则、确定性、不调 LLM。"""
    raw = query
    text = unicodedata.normalize("NFKC", query)
    text = re.sub(r"\s+", " ", text).strip()

    # 去口语填充：只剥首尾（整串替换会误伤介绍信/解释权等领域词）
    text = _strip_edge_fillers(text)
    if not text:
        text = raw.strip()

    text, expansions = _replace_aliases(text)

    account_type = next((t for t in _ACCOUNT_TYPES if t in text), None)
    region = next((r for r in _REGIONS if r in raw), None)

    # 时间 / 版本指向（U06 定稿，三类）：
    #   version_conflict — 新旧对照题，新旧文档都要，不施加过滤（优先级最高）
    #   historical — 问历史时点的规定，需要旧版，不施加过滤
    #   current — 问现行（默认），tier 4 才施加 status=现行有效（D25 条件化）
    date_hint: str | None = None
    m = _DATE_RE.search(raw)
    if m:
        date_hint = m.group(0).strip()

    time_mode: TimeMode
    if any(x in raw for x in _CONFLICT_MARKERS):
        time_mode = "version_conflict"
    else:
        hist = any(x in raw for x in _HISTORICAL_MARKERS)
        if "历史" in raw and not _NEG_HISTORY_RE.search(raw):
            hist = True
        if (
            date_hint
            and m is not None
            and not any(v in raw[max(0, m.start() - 6) : m.end() + 6] for v in _EVENT_VERBS)
        ):
            hist = True  # 日期指向规则时点；事件日期（受理/开户…）不据此判历史
        time_mode = "historical" if hist else "current"

    # 过滤候选：仅 current 模式给出（tier 4 才消费）
    filters: dict[str, str] = {}
    if time_mode == "current":
        filters["status"] = "现行有效"

    clues: QueryClues = {
        "account_type": account_type,
        "region": region,
        "time_mode": time_mode,
        "date_hint": date_hint,
    }
    return {
        "raw": raw,
        "normalized": text,
        "expanded_terms": expansions,
        "clues": clues,
        "filters": filters,
    }
