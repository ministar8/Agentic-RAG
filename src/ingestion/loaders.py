"""PDF → Markdown：抽正文、剔版面噪声、抽 front matter 元数据。

每一步都留可复核的证据：`clean_diff/<doc_id>.md` 记录删了哪些行、依据是什么，
`load_report.md` 汇总 L1–L14 断言。断言不过就不算加载成功——清洗阶段漏掉的页眉会一路
带进切块与检索，事后再从答案的怪异处倒推，基本查不到根源。

噪声识别全用「整行匹配」的保守规则：宁可漏删一行，也不误删正文里的引用句。
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import load_workbook  # type: ignore[import-untyped]
from pypdf import PdfReader

from src.infra import settings as C
from src.ingestion.contract import doc_sort_key, sha256_of

# 页码行：独占一行的「第 N 页」。混在段落中间的页码不动，避免误伤正文里的页码引用。
PAGE_NO_RE = re.compile(r"^第\s*\d+\s*页$")
# 中文章节编号「一、二、」：PDF 没有 Markdown 层级，靠它升成 `## `，切块才有节边界。
SECTION_RE = re.compile(r"^[一二三四五六七八九十]+、")
# 源文件名即编号来源，`A01_xxx.pdf`；编号同时决定文档顺序与 chunk_id 前缀。
DOC_FILE_RE = re.compile(r"^(A\d{2,3})_(.+)\.pdf$")
# 用例「出处」列里散落的编号，只截取 A + 序号部分，前后文字一律不要。
DOC_ID_IN_CASE_RE = re.compile(r"(A\d{2,3})")
# Windows 文件名禁用字符，标题里出现时统一替换，否则写 md 会直接失败。
UNSAFE_CHARS = re.compile(r'[\\/:*?"<>|]')


# 抽取规则统一写成「键 + 可选分隔符 + 值」：PDF 抽出的表格里竖线、全角冒号、半角冒号
# 三种分隔符都会出现，只认一种就会漏掉整列字段。
FIELD_PATTERNS = {
    "status": re.compile(r"文件状态\s*[|：:]?\s*([^\s|]+)"),
    "version": re.compile(r"版本号?\s*[|：:]?\s*((?:V[\d.]+(?:-DRAFT)?)|(?:\d{4}(?:-\d{2})?版))"),
    "effective_date": re.compile(r"生效日期\s*[|：:]?\s*([^\s|]+)"),
    "expire_date": re.compile(r"失效日期\s*[|：:]?\s*([^\s|]+)"),
    "family": re.compile(r"文档家族\s*[|：:]?\s*([^\s|]+)"),
    "role": re.compile(r"文档角色\s*[|：:]?\s*([^\s|]+)"),
    "dept": re.compile(r"制定部门\s*[|：:]?\s*([^\s|]+)"),
    "account_type": re.compile(r"账户类型\s*[|：:]?\s*([^\s|]+)"),
}

# 这两项缺失即视为抽取失败：状态决定这份制度能否被引用，生效日期决定时效判断。
REQUIRED = ("status", "effective_date")

# 语料按 100 份设计：少一份说明加载漏了，而不是「少一点都不影响」。
EXPECTED_DOCS = 100
# 单份少于 500 字基本是扫描页或抽取失败，这类文档进语料只会稀释检索。
MIN_DOC_CHARS = 500
# 标题长度 6–40 字：更短的多半是被误抓的元数据键，更长的通常是被折行的正文句。
TITLE_MIN_LEN = 6
TITLE_MAX_LEN = 40
# 三态即业务口径，评测按它分层；新增取值必须同步改 normalize_status，否则直接报错。
STATUS_VALUES = ("现行有效", "已废止", "征求意见稿/从未生效")
# 连续重复行的删除量上限：超限说明规则过宽，可能把正文里的排比句一并吃掉了。
MAX_DEDUPE_REMOVED = 120


def safe_name(text: str) -> str:
    """把标题转成可用作文件名的字符串，剔除文件系统禁用字符。

    Args:
        text: 文档标题，可能含冒号、斜杠、问号等禁用字符。

    Returns:
        禁用字符替换为 `-`、首尾空白去掉后的字符串；标题缺失时为空串，由调用方
        （文件名里的 doc_id 前缀）兜底。
    """
    return UNSAFE_CHARS.sub("-", text).strip()


def write_text_lf(path: Path, text: str) -> None:
    """以 UTF-8 + LF 写文件，保证跨平台产物字节一致。

    换行固定为 LF：md 与 jsonl 的 sha256 在 Windows 与 CI 上必须相同，否则同一份语料
    会算出两个指纹，索引被反复误判为过期。

    Args:
        path: 目标路径，父目录须已存在。
        text: 待写入的全文内容。
    """
    path.write_text(text, encoding="utf-8", newline="\n")


def extract_pages(pdf: Path) -> list[str]:
    """逐页抽文本，每页一个字符串。

    pypdf 对纯图页返回 `None`，这里统一折算成空串：下游的「整册是否全空」判断与空行
    过滤就不必再区分 `None` 这一种情况。

    Args:
        pdf: PDF 路径。

    Returns:
        页文本列表，长度等于页数、顺序即页序。解析失败（加密、文件损坏）直接上抛，
        由 `main` 按文档计入失败清单，不在这一层吞异常。
    """
    reader = PdfReader(str(pdf))
    return [page.extract_text() or "" for page in reader.pages]


# 页眉两行固定文案，按整行匹配：正文里提到「安澜银行」的句子带着上下文，不会被命中。
BANNER_RE = re.compile(
    r"^安澜银行\s*·\s*对公账户运营(制度|资料)$"
    r"|^内部操作资料\s*·\s*严禁以草稿或失效版本办理业务$"
)
# 封面的独立编号行；只在每页前三行判定（见 strip_noise），防止删掉正文里的编号引用。
DOC_ID_LINE_RE = re.compile(r"^A\d{2,3}$")


# 页脚占位「— 本页以下无正文 —」，两侧破折号个数不固定，故用 {2,} 而非定长。
FOOTER_RE = re.compile(r"^—{2,}\s*本页以下无正文\s*—{2,}$")


def strip_noise(pages: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """按行剔除版面噪声，返回清洗后的页文本与被删行清单。

    两处边界要留意：页首独立编号只在本页前三行判定，避免删掉正文里的编号引用；连续
    重复行只与上一行比较，跨页重复的页眉交给正则那一支处理，两套规则不重叠。

    Args:
        pages: 原始页文本列表。

    Returns:
        `(cleaned, removed)`：`cleaned` 与入参等长、逐页对应；`removed` 每项为
        `(被删行内容, 删除依据)`，依据会写进 `clean_diff` 供人工抽查清洗规则。
    """
    removed: list[tuple[str, str]] = []
    cleaned: list[str] = []

    for page in pages:
        out: list[str] = []
        for idx, raw in enumerate(page.splitlines()):
            line = raw.strip()

            if PAGE_NO_RE.match(line):
                removed.append((line, "页码正则"))
                continue
            if FOOTER_RE.match(line):
                removed.append((line, "页脚占位"))
                continue
            if BANNER_RE.match(line):
                removed.append((line, "页眉横幅"))
                continue
            # 只在前三行判编号行：正文引用「制度编号 A01」是常见写法，放宽行号就会误删。
            if idx < 3 and DOC_ID_LINE_RE.match(line):
                removed.append((line, "页首独立编号"))
                continue

            # 只与上一行比较：跨页重复的页眉已由正则拦住，这里处理的是行内连排的重复。
            if out and out[-1] == line:
                removed.append((line, "连续重复行"))
                continue

            out.append(line)

        # 连续空行折成一行：分页处常留一串空行，保留会撑大 char_len，也让切块多出空段。
        packed = [ln for i, ln in enumerate(out) if ln or (i and out[i - 1])]
        cleaned.append("\n".join(packed).strip())

    return cleaned, removed


# 元数据表的键行；值常被折到下一行，交给 strip_metadata_block 的跳过状态处理。
META_KEY_LINE_RE = re.compile(
    r"^(制度编号|文件状态|版本号|生效日期|失效日期|制定部门|账户类型|密级|文档家族|文档角色|适用账户/主题)$"
)
# 键值同行的写法（制度编号 A01 |），没有折行可言，整行删掉即可。
META_INLINE_RE = re.compile(r"^制度编号\s*A\d{2,3}\s*\|")
# 这几行是正文里的使用提示，不是元数据值；遇到它即视为「跳过下一行值」结束。
KEEP_MARKERS = ("使用提示",)
# 列表/条目起始：项目符号、中文序号、阿拉伯数字编号、带圈数字。它们单独成段，不参与折行合并。
BULLET_RE = re.compile(r"^(?:[•·・\-*]|[（(]?[一二三四五六七八九十]+[)）]|\d+[.、)]|[①-⑩])")
# 只有以句末标点收尾才允许封段，否则会把半句话切到下一段，语义断在半截。
SENT_TAIL = "。！？；"


# 宽松版横幅：清洗后仍像页眉的行一律计为残留，宁可误计也不放过。
RESIDUAL_BANNER_RE = re.compile(r"^(?:安澜银行.*(?:运营制度|运营资料)|内部操作资料.*办理业务)$")
# 残留页码的宽容形态：第 3 页、第 3 页 / 共 10 页、Page 3 of 10。
RESIDUAL_PAGE_RE = re.compile(
    r"^(?:第\s*\d+\s*页(?:\s*[/／]?\s*共\s*\d+\s*页)?|共\s*\d+\s*页|page\s*\d+(?:\s*(?:of|/)\s*\d+)?)$",
    re.IGNORECASE,
)
# 用子串而非整行匹配：残留的页脚前后还带着破折号等可变内容。
RESIDUAL_FOOTER = "本页以下无正文"

# (页码, 行文本)；页码在合并折行时沿用段首所在页，最后插成 <!-- page:N --> 标记。
PageLine = tuple[int, str]


def residual_counts(lines: list[str]) -> dict[str, int]:
    """统计清洗后正文里仍残留的噪声行数，供 L8–L13 断言使用。

    只数不改：任何非零都说明上游清洗规则漏了一类版面元素。标题行与页码标记行先跳过，
    它们本来就是有意保留的结构标记，算进来会让计数器永远不清零。

    Args:
        lines: 正文行列表（已去掉 front matter）。

    Returns:
        `banner`/`page`/`footer`/`meta` 四个计数，分别对应页眉横幅、页码、页脚占位
        与元数据键。
    """
    counts = {"banner": 0, "page": 0, "footer": 0, "meta": 0}
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("<!--"):
            continue
        if RESIDUAL_BANNER_RE.match(line):
            counts["banner"] += 1
        if RESIDUAL_PAGE_RE.match(line):
            counts["page"] += 1
        # 限 40 字内再判：正文引用这句话时通常带上下文，行长会明显更长。
        if RESIDUAL_FOOTER in line and len(line) <= 40:
            counts["footer"] += 1
        if META_KEY_LINE_RE.match(line) or META_INLINE_RE.match(line):
            counts["meta"] += 1
    return counts


def strip_metadata_block(lines: list[PageLine], title: str) -> list[PageLine]:
    """删掉「键 + 值」形态的元数据块，包括被折到下一行的值。

    PDF 抽文本常把「文件状态 | 现行有效」拆成两行，所以命中键行后要进入「跳过下一行
    值」的状态；直到遇到空行、`## ` 标题、章节编号、下一个键行，或「使用提示」这类
    保留标记才退出——否则一个值会顺着吃掉紧随其后的正文。

    Args:
        lines: `(页码, 行文本)` 列表。
        title: 文档标题，单独成行出现时也删（md 里已有 `# 标题`）；空串表示不按标题过滤。

    Returns:
        过滤后的 `(页码, 行文本)` 列表，页码信息原样保留，供后续插页码标记。
    """
    out: list[PageLine] = []
    skip_value = False

    for page, line in lines:
        stripped = line.strip()

        if title and stripped == title:
            continue

        if skip_value:
            is_boundary = (
                not stripped
                or stripped.startswith("## ")
                or SECTION_RE.match(stripped)
                or META_KEY_LINE_RE.match(stripped)
                or any(m in stripped for m in KEEP_MARKERS)
            )
            if not is_boundary:
                continue
            skip_value = False

        if META_INLINE_RE.match(stripped):
            continue
        if META_KEY_LINE_RE.match(stripped):
            skip_value = True
            continue

        out.append((page, line))

    return out


def merge_wrapped_lines(lines: list[PageLine]) -> list[PageLine]:
    """把 PDF 的硬换行拼回整段，并把被版面拆散的表格单元拼成一行。

    两个启发式：连续 4 行以上、中位行长不足 15 字的多半是表格单元格，拼成一行后仍可读；
    普通段落按「累计 ≥120 字且以句末标点收尾」封段，避免段落碎成短句，也不让半句话
    单独成段。

    Args:
        lines: `(页码, 行文本)` 列表。

    Returns:
        合并后的 `(页码, 行文本)` 列表，页码沿用段首所在页；空行与 `## ` 标题行原样
        保留，充当段落分隔。
    """
    out: list[PageLine] = []
    buf: list[str] = []
    buf_page = 0

    def flush() -> None:
        nonlocal buf_page
        if buf:
            out.append((buf_page, "".join(buf)))
            buf.clear()
            buf_page = 0

    i = 0
    while i < len(lines):
        page, raw = lines[i]
        line = raw.strip()

        if not line:
            flush()
            out.append((page, raw))
            i += 1
            continue

        if line.startswith("## "):
            flush()
            out.append((page, line))
            i += 1
            continue

        if BULLET_RE.match(line):
            flush()
            buf_page = page
            buf.append(line)
            i += 1
            continue

        j = i
        block: list[PageLine] = []
        while (
            j < len(lines)
            and lines[j][1].strip()
            and not lines[j][1].strip().startswith("## ")
            and not BULLET_RE.match(lines[j][1].strip())
        ):
            block.append((lines[j][0], lines[j][1].strip()))
            j += 1

        # 表格启发式：连续 4 行以上且中位行长不足 15 字，基本是版面把一行拆成了多个
        # 单元格；用中位数而非均值，是怕个别长单元格把整块拉高、漏判。
        if len(block) >= 4 and statistics.median(len(x[1]) for x in block) < 15:
            flush()
            cells = " ".join(x[1] for x in block)
            out.append((block[0][0], cells))
            i = j
            continue

        if not buf:
            buf_page = page
        buf.append(line)
        # 段落：累计够 120 字且以句末标点收尾才封段——断句位置由标点决定，不由长度或
        # 页边界决定，跨页的半句话要接着拼完。
        if sum(len(x) for x in buf) >= 120 and line[-1] in SENT_TAIL:
            flush()
        i += 1

    flush()
    return out


def to_markdown_body(pages: list[str], title: str = "") -> str:
    """把清洗后的页文本转成 md 正文：条目编号升为 `## `，并在翻页处插页码标记。

    中文章节用「一、」编号，没有 Markdown 层级，这里统一提成 `## `，切块才有节边界可
    依；页码标记插在页切换处，回溯页码时不必再读一遍 PDF。

    Args:
        pages: 清洗后的页文本列表。
        title: 文档标题，用于剔除正文里重复出现的标题行；默认空串表示不过滤。

    Returns:
        以单个换行结尾的正文，连续空行已折叠成一行。
    """
    tagged: list[PageLine] = []
    for idx, page in enumerate(pages, start=1):
        for line in page.splitlines():
            stripped = line.strip()
            tagged.append((idx, f"## {stripped}" if SECTION_RE.match(stripped) else line))

    lines = strip_metadata_block(tagged, title)
    lines = merge_wrapped_lines(lines)

    out: list[str] = []
    last_page = 0
    for page_no, text in lines:
        if page_no != last_page:
            out.append(f"<!-- page:{page_no} -->")
            last_page = page_no
        out.append(text)

    packed: list[str] = []
    for line in out:
        if not line.strip() and packed and not packed[-1].strip():
            continue
        packed.append(line)

    return "\n".join(packed).strip() + "\n"


def normalize_status(raw: str) -> str:
    """把文件状态的原始写法归一到三种取值。

    Args:
        raw: 从 PDF 抽到的状态原值，可能带「（征求意见稿）」这类后缀或空白。

    Returns:
        `现行有效` / `已废止` / `征求意见稿/从未生效` 之一。

    Raises:
        ValueError: 取值无法归一。这里宁可直接失败也不填默认值——一旦静默兜底，
        状态分布统计（L4/L5 断言）就失去意义。
    """
    if raw.startswith("现行有效"):
        return "现行有效"
    if raw.startswith("已废止"):
        return "已废止"
    if raw.startswith("征求意见稿") or raw.startswith("从未生效"):
        return "征求意见稿/从未生效"
    raise ValueError(f"`status` 出现无法归一的取值：{raw!r}")


def parse_metadata(page1: str, doc_id: str) -> dict[str, str]:
    """从首页前 1500 字里抽标题与 front matter 字段。

    只看首页头部：元数据表固定在封面，继续往下扫反而会撞上正文里的同名字样（比如
    条款正文里重述「生效日期」）。

    Args:
        page1: 首页清洗后的文本。
        doc_id: 文档编号，直接写进返回值——PDF 正文里不一定有可抽的独立编号行。

    Returns:
        字段字典：`doc_id`、`doc_title`、`FIELD_PATTERNS` 的命中项，以及 `status_raw`
        （归一前原值，供报告统计写法分布）与 `status`（归一后取值）。

    Raises:
        ValueError: `REQUIRED` 中的字段抽取失败，或 `status` 取值无法归一（由
            `normalize_status` 抛出）。不允许用默认值兜底，否则缺口会一路传到检索侧的
            状态过滤。
    """
    # 只扫前 1500 字：封面元数据表就在这个范围内，扫全页会把正文里的同名字段误抽进来。
    head = page1[:1500]
    meta: dict[str, str] = {"doc_id": doc_id}

    title = ""
    for line in head.splitlines():
        line = line.strip()
        if (
            len(line) >= TITLE_MIN_LEN
            and not line.startswith("制度编号")
            and not SECTION_RE.match(line)
            and not META_KEY_LINE_RE.match(line)
        ):
            title = line
            break
    meta["doc_title"] = title

    for key, pattern in FIELD_PATTERNS.items():
        m = pattern.search(head)
        if m:
            meta[key] = m.group(1)

    for key in REQUIRED:
        if not meta.get(key):
            raise ValueError(f"{doc_id}: 必填字段 `{key}` 抽取失败，请补正则（不允许填默认值）")

    raw_status = meta["status"]
    meta["status_raw"] = raw_status
    meta["status"] = normalize_status(raw_status)

    return meta


def render_markdown(meta: dict[str, str], body: str) -> str:
    """拼出 md：YAML front matter + 一级标题 + 正文。

    front matter 只写有值的字段，并按固定顺序输出：同一份 PDF 每次产出的字节要完全
    一致，指纹才稳定，索引才不会因为字段顺序抖而被误判过期。

    Args:
        meta: 元数据字典，键见函数内的 `order`，缺键即跳过。
        body: 已转换好的正文。

    Returns:
        完整 md 文本，以单个换行结尾。
    """
    order = (
        "doc_id",
        "doc_title",
        "status",
        "status_raw",
        "version",
        "effective_date",
        "expire_date",
        "family",
        "role",
        "dept",
        "account_type",
        "page_count",
        "char_len",
        "source",
    )
    lines = ["---"]
    for key in order:
        value = meta.get(key)
        if value in (None, ""):
            continue
        lines.append(f"{key}: '{value}'")
    lines.append("---")
    lines.append("")
    lines.append(f"# {meta['doc_title']}")
    lines.append("")
    return "\n".join(lines) + "\n" + body


def parse_front_matter(md_text: str) -> dict[str, str]:
    """从已生成的 md 里读回 front matter，用于断言复核。

    解析口径与 `chunking.read_md` 保持一致：按 `---` 切段、只处理 `key: value`，这样
    「加载」与「切块」两侧对同一份文件的字段理解不会出现分歧。

    Args:
        md_text: md 全文。

    Returns:
        键值字典；不足三段（无 front matter）时返回空字典，由调用方按缺字段处理。
    """
    parts = md_text.split("---")
    if len(parts) < 3:
        return {}
    fields: dict[str, str] = {}
    for line in parts[1].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip().strip("'")
    return fields


def title_is_valid(title: str) -> bool:
    """判断抽到的东西是否真像标题，而不是被误抓的元数据键或正文句。

    Args:
        title: 候选标题。

    Returns:
        长度在 `TITLE_MIN_LEN`–`TITLE_MAX_LEN` 之间、不是元数据键行、且不含句末标点
        时为 True。句末标点这一条最难替代：带句号的候选基本都是正文首句。
    """
    if not title or not (TITLE_MIN_LEN <= len(title) <= TITLE_MAX_LEN):
        return False
    if META_KEY_LINE_RE.match(title):
        return False
    return not any(ch in title for ch in "。；！？")


def write_clean_diff(doc_id: str, removed: list[tuple[str, str]], before: str, after: str) -> None:
    """把「删了什么、依据是什么」写成 md 对照文件，便于人工抽查清洗规则。

    删行明细最多列 40 条、其余折叠成计数：一份文档的噪声行可能上百，全列出来会让
    对照文件本身难以阅读。

    Args:
        doc_id: 文档编号，决定输出文件名 `clean_diff/<doc_id>.md`。
        removed: `strip_noise` 返回的 `(行内容, 删除依据)` 列表。
        before: 清洗前全文，只截前 600 字。
        after: 清洗后全文，只截前 600 字。
    """
    C.CLEAN_DIFF.mkdir(parents=True, exist_ok=True)
    parts = [
        f"# {doc_id} 清洗对照",
        "",
        f"删除 {len(removed)} 行。",
        "",
        "## 删除的行",
        "",
    ]
    if removed:
        parts += ["| 行内容 | 依据 |", "|---|---|"]
        for line, reason in removed[:40]:
            parts.append(f"| `{line}` | {reason} |")
        if len(removed) > 40:
            parts.append(f"| …（其余 {len(removed) - 40} 行同类） | — |")
    else:
        parts.append("（无）")

    parts += ["", "## 清洗前（前 600 字）", "", "```", before[:600], "```"]
    parts += ["", "## 清洗后（前 600 字）", "", "```", after[:600], "```", ""]

    write_text_lf(C.CLEAN_DIFF / f"{doc_id}.md", "\n".join(parts))


def load_case_doc_ids() -> set[str]:
    """从测试用例表里收集被引用到的文档编号，用于 L11 的覆盖率断言。

    编号散落在「出处」列的多行文本里，所以按正则全文扫描，而不是按列结构解析。

    Returns:
        文档编号集合（形如 `A01`）；用例集为空时返回空集合，L11 会随之失败。
    """
    wb = load_workbook(C.CASES_XLSX, data_only=True)
    ws = wb[wb.sheetnames[0]]
    ids: set[str] = set()
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if not row or not row[0]:
            continue
        # 第 6 列（下标 5）是出处列：一道题可能引用多份制度，需逐行扫。
        for line in str(row[5] or "").splitlines():
            ids.update(DOC_ID_IN_CASE_RE.findall(line))
    return ids


def main() -> int:
    """CLI 入口：遍历 PDF → 清洗 → 抽元数据 → 写 md 与对照 → 跑断言 → 写报告。

    运行前会先删掉 `documents/` 与 `clean_diff/` 里的旧 md，让目录内容与本次结果严格
    一致：残留的旧文件会被 chunking 当成有效语料读进去，产出与源 PDF 不符的块。

    失败按文档隔离：单份 PDF 出错只进 `failures` 清单，不影响其余文档产出；但只要有
    一份失败，整体退出码即为 1——半套语料比没有语料更难排查，因为它看起来是完整的。

    Returns:
        0 断言全过且无失败；1 有失败或断言未过；2 找不到 PDF 目录。
    """
    if not C.PDF_DIR.is_dir():
        print(f"[错误] 找不到 PDF 目录：{C.PDF_DIR}")
        return 2

    pdfs = sorted(C.PDF_DIR.glob("*.pdf"), key=doc_sort_key)
    print(f"发现 {len(pdfs)} 份 PDF")

    C.MD_DIR.mkdir(parents=True, exist_ok=True)
    C.CLEAN_DIFF.mkdir(parents=True, exist_ok=True)

    for stale in list(C.MD_DIR.glob("*.md")) + list(C.CLEAN_DIFF.glob("*.md")):
        stale.unlink()

    records: list[dict[str, Any]] = []
    failures: list[str] = []
    dedupe_total = 0

    for pdf in pdfs:
        m = DOC_FILE_RE.match(pdf.name)
        if not m:
            failures.append(f"命名不匹配：{pdf.name}")
            continue
        doc_id = m.group(1)
        try:
            pages = extract_pages(pdf)
            if not any(p.strip() for p in pages):
                raise ValueError("整册抽不出文字")
            raw_join = "\n".join(pages)
            cleaned, removed = strip_noise(pages)
            dedupe_total += sum(1 for _, reason in removed if reason == "连续重复行")
            meta = parse_metadata(cleaned[0], doc_id)
            body = to_markdown_body(cleaned, meta["doc_title"])
            meta["page_count"] = str(len(pages))
            meta["char_len"] = str(len(body))
            meta["source"] = pdf.name

            md = render_markdown(meta, body)
            md_path = C.MD_DIR / f"{doc_id}_{safe_name(meta['doc_title'])}.md"
            write_text_lf(md_path, md)
            write_clean_diff(doc_id, removed, raw_join, "\n".join(cleaned))

            records.append(
                {
                    "doc_id": doc_id,
                    "file_name": pdf.name,
                    "bytes": pdf.stat().st_size,
                    "sha256": sha256_of(pdf),
                    "page_count": len(pages),
                    "char_len": int(meta["char_len"]),
                    "md_file": md_path.name,
                }
            )
        except Exception as exc:
            failures.append(f"{pdf.name}: {type(exc).__name__}: {exc}")

    write_text_lf(
        C.MANIFEST,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
    )

    case_ids = load_case_doc_ids()
    got_ids = {r["doc_id"] for r in records}
    status_counter: Counter[str] = Counter()
    status_raw_counter: Counter[str] = Counter()
    version_missing: list[str] = []
    section_counts: dict[str, int] = {}
    leftovers_page = 0
    leftovers_banner = 0
    meta_leftover = 0
    bad_titles: list[str] = []
    marker_over: list[str] = []
    marker_short: list[str] = []
    footer_left = 0

    for r in records:
        md_text = (C.MD_DIR / r["md_file"]).read_text(encoding="utf-8")
        fields = parse_front_matter(md_text)
        body = md_text.split("---", 2)[2]
        page_count = int(r["page_count"] or 0)
        residual = residual_counts(body.splitlines())
        leftovers_banner += residual["banner"]
        leftovers_page += residual["page"]
        footer_left += residual["footer"]
        meta_leftover += residual["meta"]

        status_counter[fields.get("status", "")] += 1
        status_raw_counter[fields.get("status_raw", "")] += 1

        if not fields.get("version"):
            version_missing.append(r["doc_id"])
        title = fields.get("doc_title", "")
        if not title_is_valid(title):
            bad_titles.append(f"{r['doc_id']}:{title!r}")

        section_counts[r["doc_id"]] = sum(1 for ln in body.splitlines() if ln.startswith("## "))
        n_marker = sum(1 for ln in body.splitlines() if ln.startswith("<!-- page:"))
        if n_marker > page_count:
            marker_over.append(f"{r['doc_id']}:{n_marker}/{page_count}")
        elif n_marker < page_count:
            marker_short.append(f"{r['doc_id']}:{n_marker}/{page_count}")

    md_files = list(C.MD_DIR.glob("*.md"))
    checks = [
        ("L1 记录数 = 100", len(records) == EXPECTED_DOCS, f"{len(records)}"),
        (
            "L1b 目录文件数 = 记录数",
            len(md_files) == len(records),
            f"{len(md_files)} vs {len(records)}",
        ),
        (
            "L2 每份 char_len ≥ 500",
            all(r["char_len"] >= MIN_DOC_CHARS for r in records),
            f"min={min((r['char_len'] for r in records), default=0)}",
        ),
        ("L3 无元数据键/摘要行残留", meta_leftover == 0, str(meta_leftover)),
        (
            "L4 status 取值合规",
            set(status_counter) <= set(STATUS_VALUES),
            str(dict(status_counter)),
        ),
        ("L5 status 三态齐全", all(status_counter.get(v, 0) > 0 for v in STATUS_VALUES), ""),
        (
            "L6 version 全覆盖",
            not version_missing,
            f"缺 {','.join(version_missing)}" if version_missing else "ok",
        ),
        (
            "L7 doc_title 合法（6–40 字、非元数据键）",
            not bad_titles,
            "; ".join(bad_titles) if bad_titles else "ok",
        ),
        ("L8 无残留页眉横幅", leftovers_banner == 0, str(leftovers_banner)),
        ("L9 无残留页码", leftovers_page == 0, str(leftovers_page)),
        (
            "L10 每份 ## ≥ 2",
            all(v >= 2 for v in section_counts.values()),
            f"min={min(section_counts.values(), default=0)}",
        ),
        (
            "L11 案例 doc_id 全覆盖（含下界）",
            len(case_ids) >= 90 and case_ids <= got_ids,
            f"collect={len(case_ids)}，缺 {sorted(case_ids - got_ids)}"
            if case_ids - got_ids
            else f"collect={len(case_ids)}",
        ),
        (
            "L12 页码标记数不超过页数",
            not marker_over,
            "; ".join(marker_over) if marker_over else "ok",
        ),
        ("L13 无残留页脚占位", footer_left == 0, str(footer_left)),
        (
            "L14 连续重复删除 ≤ 上限",
            dedupe_total <= MAX_DEDUPE_REMOVED,
            f"{dedupe_total}/{MAX_DEDUPE_REMOVED}",
        ),
    ]

    ok = all(c[1] for c in checks) and not failures
    report = [
        "# 加载报告",
        "",
        f"- PDF：{len(pdfs)} 份",
        f"- 产出 Markdown：{len(records)} 个",
        f"- 失败：{len(failures)}",
        "",
        "## 断言",
        "",
        "| 断言 | 结果 | 实测 |",
        "|---|---|---|",
    ]
    report += [
        f"| {name} | {'✅' if passed else '❌'} | {detail} |" for name, passed, detail in checks
    ]
    report += ["", "## status 分布（归一后）", "", "| 取值 | 数量 |", "|---|---|"]
    report += [f"| {k} | {v} |" for k, v in status_counter.most_common()]
    report += ["", "## status 原始写法", "", "| 原值 | 数量 |", "|---|---|"]
    report += [f"| {k} | {v} |" for k, v in status_raw_counter.most_common()]
    report += ["", "## 字段缺失", "", f"- version 缺失：{len(version_missing)} 份", ""]
    report += [
        "## 清洗统计",
        "",
        f"- 连续重复行删除：{dedupe_total}（上限 {MAX_DEDUPE_REMOVED}）",
        "",
    ]
    report += [
        "## 页码标记少于页数（跨页段落/表格并入首页，非断言项）",
        "",
        "- " + ("; ".join(marker_short) if marker_short else "无"),
        "",
    ]
    if failures:
        report += ["## 失败清单", ""] + [f"- {f}" for f in failures] + [""]
    write_text_lf(C.LOAD_REPORT, "\n".join(report))

    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")
    if failures:
        print("\n失败：")
        for f in failures:
            print(" -", f)
    print(f"\n报告：{C.LOAD_REPORT}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
