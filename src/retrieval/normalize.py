"""查询归一化与意图线索抽取（在线检索链第 ① 步，纯规则、零 LLM）。

主要职责：
- 文本清洗：NFKC 全半角统一、空白压缩与首尾口语填充词剥离（保护领域固定词）；
- 别名归一：将长变体术语替换为规范词，并产出 `expanded_terms` 供关键词路扩展召回；
- 线索与条件过滤：抽取账户类型、地域与日期线索（仅用于诊断溯源），并判定时间意图
  `time_mode`（`version_conflict` / `historical` / `current`）；仅 `current` 生成
  `status=现行有效` 过滤条件；
- 空查询护栏：提供 `has_content()` 拦截无检索价值的纯填充/纯标点输入。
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

# 预按长度降序排列的口语填充词表，避免每次查询重复排序。
_FILLERS_BY_LEN: tuple[str, ...] = tuple(sorted(_FILLERS, key=len, reverse=True))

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

# 预按变体长度降序排列的 `(变体, 所属别名组)` 列表。
_ALIAS_VARIANTS: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    sorted(((w, g) for g in ALIAS_GROUPS for w in g[1:]), key=lambda x: -len(x[0]))
)

# 账户类型线索（仅输出至 clues 供诊断溯源，不参与排序与过滤；
# 在别名替换后匹配，因此基本户/一般户/专用户/临时户已归一为对应全称）。
_ACCOUNT_TYPES = (
    "基本存款账户",
    "一般存款账户",
    "专用存款账户",
    "临时存款账户",
    "核准类",
    "备案类",
    "工程款",
    "保证金",
    "预算单位",
    "异地",
    "外币",
)

# 地域线索（doc_title 里出现的范围词；除写入 clues.region 外，
# 也供 explicit_regions() 在多地域拆分时识别显式属地）。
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

# 时间/版本指向判据（优先级：version_conflict > historical > current）：
# - version_conflict / historical：需保留旧版或新旧对照，不施加状态过滤；
# - current（默认）：在档 4 施加 status="现行有效" 过滤。

# 版本对照触发词（命中即判 version_conflict，优先于 historical）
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
    "以哪",
)

# 历史时点触发词（不含「废止」相关词，因后者由 _CONFLICT_MARKERS 优先命中）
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
    # 与 ALIAS_GROUPS 中的账户生命周期动词保持同步，避免同义问法导致 time_mode 翻转。
    "开立",
    "开设",
    "变更",
    "修改",
    "销户",
    "注销",
    "撤销",
    "关闭",
    "申请",
    "通过",
    "交",
    "办",
    "新收",
    "收的",
    "存入",
    "发起",
    "续存",
)

# 有检索价值的字符：数字 / 拉丁字母 / CJK。标点与空白不算。
_CONTENT_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")


def _strip_edge_fillers(text: str) -> str:
    """迭代剥离查询首尾的口语填充词，不动句中文本。

    每轮先按长度降序尝试前缀、再尝试后缀；任意一侧命中 `_PROTECTED` 领域词时停止剥离
    该侧，且不把整串剥为空串。

    Args:
        text: 空白压缩后的查询文本。

    Returns:
        剥离首尾口语填充词后的文本。
    """
    changed = True
    while changed and text:
        changed = False
        if not any(text.startswith(p) for p in _PROTECTED):
            for f in _FILLERS_BY_LEN:
                if text.startswith(f) and text[len(f) :].strip():
                    text = text[len(f) :].lstrip()
                    changed = True
                    break
        if changed:
            continue
        if not any(text.endswith(p) for p in _PROTECTED):
            for f in _FILLERS_BY_LEN:
                if text.endswith(f) and text[: -len(f)].strip():
                    text = text[: -len(f)].rstrip()
                    changed = True
                    break
    return text


def _replace_aliases(text: str) -> tuple[str, list[str]]:
    """将领域变体词归一为规范词，并收集关键词路扩展词。

    按变体长度降序匹配：长度 >= 3 且规范词尚未出现时执行替换；短词（如「开立」「销户」）
    仅扩展不替换，避免产生叠词。

    Args:
        text: 剥离口语填充后的查询文本。

    Returns:
        `(替换后文本, 去重扩展词列表)` 二元组。
    """
    expansions: list[str] = []
    for w, group in _ALIAS_VARIANTS:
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
    """按首次出现位置升序返回文本中显式提到的地域词。

    Args:
        text: 待检测的查询或文本。

    Returns:
        命中的地域词列表（去重且按在 `text` 中出现顺序排列）。
    """
    return sorted((region for region in _REGIONS if region in text), key=text.index)


def has_content(text: str) -> bool:
    """判断归一后的文本是否仍有检索价值（空查询护栏）。

    拦截空串、纯标点/空白，以及剥离填充词后无有效字符的纯口语输入（如「请问一下」）。

    Args:
        text: 经 `normalize()` 处理后的文本。

    Returns:
        剥离填充词后仍含数字、拉丁字母或 CJK 字符时返回 True，否则返回 False。
    """
    if not text or not _CONTENT_RE.search(text):
        return False
    rest = text
    for f in _FILLERS_BY_LEN:
        rest = rest.replace(f, "")
    return bool(_CONTENT_RE.search(rest))


def normalize(query: str) -> NormalizedQuery:
    """归一化查询并抽取线索与过滤候选（纯规则、确定性、不调 LLM）。

    Args:
        query: 用户原始查询文本。

    Returns:
        包含规范化文本、别名扩展词、结构化线索及条件化过滤条件的 `NormalizedQuery`。
    """
    # 1. 全半角统一、压缩空白并剥离首尾口语填充
    raw = query
    nfkc = unicodedata.normalize("NFKC", query)
    text = re.sub(r"\s+", " ", nfkc).strip()
    text = _strip_edge_fillers(text)

    # 2. 领域别名归一与基础线索抽取
    text, expansions = _replace_aliases(text)
    account_type = next((t for t in _ACCOUNT_TYPES if t in text), None)
    regions = explicit_regions(nfkc)
    region = regions[0] if regions else None

    # 3. 判定时间/版本意图（version_conflict > historical > current）与条件化过滤
    date_hint: str | None = None
    m = _DATE_RE.search(nfkc)
    if m:
        date_hint = m.group(0).strip()

    time_mode: TimeMode
    if any(x in nfkc for x in _CONFLICT_MARKERS):
        time_mode = "version_conflict"
    else:
        hist = any(x in nfkc for x in _HISTORICAL_MARKERS)
        if "历史" in nfkc and not _NEG_HISTORY_RE.search(nfkc):
            hist = True
        if (
            date_hint
            and m is not None
            and not any(v in nfkc[max(0, m.start() - 6) : m.end() + 6] for v in _EVENT_VERBS)
        ):
            # 日期附近无账户事件动词时视为询问历史规则时点
            hist = True
        time_mode = "historical" if hist else "current"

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
