"""PDF → Markdown：抽正文、去版面噪声、提取 front matter 元数据。

输出 `documents/*.md`、`clean_diff/<doc_id>.md` 清洗对照及 `load_report.md`（L1–L14
断言）。噪声清洗一律采用整行匹配的保守规则，宁可漏删也不误伤正文引用。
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

# 独占一行的页码（避免误伤正文里的页码引用）。
PAGE_NO_RE = re.compile(r"^第\s*\d+\s*页$")
# 中文章节编号「一、二、」，用于升格为 `## ` 节边界。
SECTION_RE = re.compile(r"^[一二三四五六七八九十]+、")
# 源文件名规范 `A01_xxx.pdf`，编号决定文档顺序与 chunk_id 前缀。
DOC_FILE_RE = re.compile(r"^(A\d{2,3})_(.+)\.pdf$")
# 从测试用例「出处」列提取文档编号。
DOC_ID_IN_CASE_RE = re.compile(r"(A\d{2,3})")
# Windows 文件名禁用字符，写 md 文件名前统一替换为 `-`。
UNSAFE_CHARS = re.compile(r'[\\/:*?"<>|]')


# 封面元数据字段正则，兼容竖线、全角/半角冒号三种分隔符。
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

# 缺失即视为抽取失败的必填元数据字段。
REQUIRED = ("status", "effective_date")

# 语料验收阈值：100 份文档、单份 ≥500 字、标题 6–40 字、连续重复行删除 ≤120。
EXPECTED_DOCS = 100
MIN_DOC_CHARS = 500
TITLE_MIN_LEN = 6
TITLE_MAX_LEN = 40
# 规范化后的状态三态；新增取值须同步更新 normalize_status。
STATUS_VALUES = ("现行有效", "已废止", "征求意见稿/从未生效")
MAX_DEDUPE_REMOVED = 120


def safe_name(text: str) -> str:
    """将标题中的文件系统禁用字符替换为 `-` 并去首尾空白。

    Args:
        text: 原始文档标题。

    Returns:
        可用于文件名的安全字符串。
    """
    return UNSAFE_CHARS.sub("-", text).strip()


def write_text_lf(path: Path, text: str) -> None:
    """以 UTF-8 + LF 换行写文件，确保跨平台 SHA-256 指纹一致。

    Args:
        path: 目标文件路径（父目录须已存在）。
        text: 全文内容。
    """
    path.write_text(text, encoding="utf-8", newline="\n")


def extract_pages(pdf: Path) -> list[str]:
    """逐页抽取 PDF 文本，纯图页统一折算为空串。

    Args:
        pdf: PDF 文件路径。

    Returns:
        与 PDF 页序一一对应的页文本列表；解析异常直接上抛由 `main` 按文档隔离记录。
    """
    reader = PdfReader(str(pdf))
    return [page.extract_text() or "" for page in reader.pages]


# 页眉固定横幅（整行匹配，避免命中正文引用）。
BANNER_RE = re.compile(
    r"^安澜银行\s*·\s*对公账户运营(制度|资料)$"
    r"|^内部操作资料\s*·\s*严禁以草稿或失效版本办理业务$"
)
# 页首独立编号行（仅在每页前 3 行判定）。
DOC_ID_LINE_RE = re.compile(r"^A\d{2,3}$")

# 页脚占位行，两侧破折号数量不固定。
FOOTER_RE = re.compile(r"^—{2,}\s*本页以下无正文\s*—{2,}$")


def strip_noise(pages: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """按行剔除页码、页眉横幅、页脚占位、页首独立编号及相邻重复行。

    页首编号仅在每页前 3 行判定，避免误删正文引用；连续重复只与上一行比较，
    跨页页眉由正则规则处理。

    Args:
        pages: 原始页文本列表。

    Returns:
        `(cleaned, removed)`：`cleaned` 逐页对应，`removed` 为 `(被删行, 删除依据)` 列表。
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
            # 仅在每页前 3 行判独立编号，防止误删正文引用。
            if idx < 3 and DOC_ID_LINE_RE.match(line):
                removed.append((line, "页首独立编号"))
                continue

            # 仅消除非空相邻重复行；连续空行交由下方折叠，跨页页眉由正则拦截。
            if line and out and out[-1] == line:
                removed.append((line, "连续重复行"))
                continue

            out.append(line)

        # 折叠连续空行，避免撑大字符统计和产生空段。
        packed = [ln for i, ln in enumerate(out) if ln or (i and out[i - 1])]
        cleaned.append("\n".join(packed).strip())

    return cleaned, removed


# 封面元数据键行（值常折至下一行，由 strip_metadata_block 状态机跳过）。
META_KEY_LINE_RE = re.compile(
    r"^(制度编号|文件状态|版本号|生效日期|失效日期|制定部门|账户类型|密级|文档家族|文档角色|适用账户/主题)$"
)
# 键值同行的元数据摘要行。
META_INLINE_RE = re.compile(r"^制度编号\s*A\d{2,3}\s*\|")
# 正文保留标记：命中时终止元数据值跳过状态。
KEEP_MARKERS = ("使用提示",)
# 列表/条目起始模式：单独成段，不参与折行合并。
BULLET_RE = re.compile(r"^(?:[•·・\-*]|[（(]?[一二三四五六七八九十]+[)）]|\d+[.、)]|[①-⑩])")
# 允许封段的句末标点。
SENT_TAIL = "。！？；"


# 清洗后残留检查用的宽松正则（宁严勿漏）。
RESIDUAL_BANNER_RE = re.compile(r"^(?:安澜银行.*(?:运营制度|运营资料)|内部操作资料.*办理业务)$")
RESIDUAL_PAGE_RE = re.compile(
    r"^(?:第\s*\d+\s*页(?:\s*[/／]?\s*共\s*\d+\s*页)?|共\s*\d+\s*页|page\s*\d+(?:\s*(?:of|/)\s*\d+)?)$",
    re.IGNORECASE,
)
RESIDUAL_FOOTER = "本页以下无正文"

# (页码, 行文本)；合并折行时沿用段首所在页码。
PageLine = tuple[int, str]


def residual_counts(lines: list[str]) -> dict[str, int]:
    """统计清洗后正文里残留的版面噪声行数（只数不改），供 L3/L8/L9/L13 断言使用。

    Args:
        lines: 正文行列表（不含 front matter）。

    Returns:
        `banner`、`page`、`footer`、`meta` 四类残留计数。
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
        # 限制行长 ≤40，排除正文带上下文的引用句。
        if RESIDUAL_FOOTER in line and len(line) <= 40:
            counts["footer"] += 1
        if META_KEY_LINE_RE.match(line) or META_INLINE_RE.match(line):
            counts["meta"] += 1
    return counts


def strip_metadata_block(lines: list[PageLine], title: str) -> list[PageLine]:
    """剔除正文开头的封面元数据块（含折到下一行的值）及重复标题行。

    命中元数据键行后跳过后续值行，直到遇到空行、章节标题、下一个键行或 `KEEP_MARKERS`。

    Args:
        lines: `(页码, 行文本)` 列表。
        title: 文档标题；非空时剔除完全相等的独立行。

    Returns:
        过滤后的 `(页码, 行文本)` 列表。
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
    """合并 PDF 硬换行，并将被拆散的表格单元格拼回单行。

    启发式规则：连续 ≥4 行且中位行长 <15 字视为表格单元格合并为一行；普通段落累计
    ≥120 字且以 `SENT_TAIL` 收尾时封段，页码沿用段首所在页。

    Args:
        lines: `(页码, 行文本)` 列表。

    Returns:
        合并后的 `(页码, 行文本)` 列表，空行与 `## ` 标题行原样保留。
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

        # 表格启发式：连续 ≥4 行且中位行长 <15 字，视为拆散的单元格合并成单行。
        if len(block) >= 4 and statistics.median(len(x[1]) for x in block) < 15:
            flush()
            cells = " ".join(x[1] for x in block)
            out.append((block[0][0], cells))
            i = j
            continue

        if not buf:
            buf_page = page
        buf.append(line)
        # 累计 ≥120 字且句末标点收尾才封段，跨页半句继续拼接。
        if sum(len(x) for x in buf) >= 120 and line[-1] in SENT_TAIL:
            flush()
        i += 1

    flush()
    return out


def to_markdown_body(pages: list[str], title: str = "") -> str:
    """将清洗后的页文本转为 Markdown 正文：章节编号升为 `## ` 并在换页处插 `<!-- page:N -->`。

    Args:
        pages: 清洗后的页文本列表。
        title: 文档标题，用于剔除正文中重复出现的标题行。

    Returns:
        折叠连续空行、以单个换行结尾的正文文本。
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
    """将原始文件状态字符串归一到 `STATUS_VALUES` 三态之一。

    Args:
        raw: 从 PDF 抽取的状态原值。

    Returns:
        归一后的标准状态值。

    Raises:
        ValueError: 无法匹配已知状态前缀（不允许静默兜底）。
    """
    if raw.startswith("现行有效"):
        return "现行有效"
    if raw.startswith("已废止"):
        return "已废止"
    if raw.startswith("征求意见稿") or raw.startswith("从未生效"):
        return "征求意见稿/从未生效"
    raise ValueError(f"`status` 出现无法归一的取值：{raw!r}")


def parse_metadata(page1: str, doc_id: str) -> dict[str, str]:
    """从首页前 1500 字提取标题与 front matter 字段（限定封面范围以免命中正文）。

    Args:
        page1: 清洗后的首页文本。
        doc_id: 文档编号。

    Returns:
        含 `doc_id`、`doc_title`、`status_raw`、`status` 及命中字段的字典。

    Raises:
        ValueError: `REQUIRED` 字段缺失或 `status` 无法归一。
    """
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
    """按固定字段顺序拼装 YAML front matter、一级标题与正文，确保产物字节稳定。

    Args:
        meta: 元数据字典，缺值字段跳过。
        body: 已格式化的正文。

    Returns:
        完整 Markdown 文本。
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


def _split_front_matter(md_text: str) -> tuple[dict[str, str], str]:
    """按行拆分 YAML front matter 与正文（与 `chunking.read_md` 边界口径一致）。"""
    lines = md_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, md_text
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), -1)
    if end < 0:
        return {}, md_text
    fields: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip().strip("'")
    body = "\n".join(lines[end + 1 :])
    return fields, body


def parse_front_matter(md_text: str) -> dict[str, str]:
    """从已生成的 Markdown 回读 front matter（与 `chunking.read_md` 解析口径一致）。

    Args:
        md_text: Markdown 全文。

    Returns:
        键值字典；无合法 front matter 时返回空字典。
    """
    return _split_front_matter(md_text)[0]


def title_is_valid(title: str) -> bool:
    """校验标题长度在 `TITLE_MIN_LEN`–`TITLE_MAX_LEN` 内、非元数据键行且不含句末标点。

    Args:
        title: 候选标题。

    Returns:
        合法返回 `True`。
    """
    if not title or not (TITLE_MIN_LEN <= len(title) <= TITLE_MAX_LEN):
        return False
    if META_KEY_LINE_RE.match(title):
        return False
    return not any(ch in title for ch in "。；！？")


def write_clean_diff(doc_id: str, removed: list[tuple[str, str]], before: str, after: str) -> None:
    """输出 `clean_diff/<doc_id>.md` 清洗对照（删行明细最多列 40 条，前后全文各截 600 字）。

    Args:
        doc_id: 文档编号。
        removed: `strip_noise` 返回的 `(被删行, 删除依据)` 列表。
        before: 清洗前全文。
        after: 清洗后全文。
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
            escaped = line.replace("|", "\\|").replace("`", "\\`")
            parts.append(f"| `{escaped}` | {reason} |")
        if len(removed) > 40:
            parts.append(f"| …（其余 {len(removed) - 40} 行同类） | — |")
    else:
        parts.append("（无）")

    parts += ["", "## 清洗前（前 600 字）", "", "```", before[:600], "```"]
    parts += ["", "## 清洗后（前 600 字）", "", "```", after[:600], "```", ""]

    write_text_lf(C.CLEAN_DIFF / f"{doc_id}.md", "\n".join(parts))


def load_case_doc_ids() -> set[str]:
    """从评测用例表的「出处」列收集被引用的文档编号，供 L11 覆盖率断言使用。

    Returns:
        文档编号集合（如 `{"A01", ...}`）。
    """
    wb = load_workbook(C.CASES_XLSX, data_only=True, read_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        ids: set[str] = set()
        rows = ws.iter_rows(values_only=True)
        next(rows, None)
        for row in rows:
            if not row or not row[0] or len(row) <= 5:
                continue
            # 第 6 列（下标 5）为多行出处文本，逐行扫描提取文档编号。
            for line in str(row[5] or "").splitlines():
                ids.update(DOC_ID_IN_CASE_RE.findall(line))
        return ids
    finally:
        wb.close()


def main() -> int:
    """CLI 入口：清空旧产物 → 遍历 PDF 清洗建 md → 写 manifest → 跑 L1–L14 断言与报告。

    单份 PDF 异常按文档隔离计入 `failures`，不中断其余文档；只要存在失败或断言未通过，
    进程即返回 1。

    Returns:
        0 表示全部通过；1 表示有失败或断言未过；2 表示找不到 PDF 目录。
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

    C.MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = (
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n" if records else ""
    )
    write_text_lf(C.MANIFEST, manifest_text)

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
        fields, body = _split_front_matter(md_text)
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
    has_records = bool(records)
    checks = [
        ("L1 记录数 = 100", len(records) == EXPECTED_DOCS, f"{len(records)}"),
        (
            "L1b 目录文件数 = 记录数",
            len(md_files) == len(records),
            f"{len(md_files)} vs {len(records)}",
        ),
        (
            "L2 每份 char_len ≥ 500",
            has_records and all(r["char_len"] >= MIN_DOC_CHARS for r in records),
            f"min={min((r['char_len'] for r in records), default=0)}",
        ),
        ("L3 无元数据键/摘要行残留", has_records and meta_leftover == 0, str(meta_leftover)),
        (
            "L4 status 取值合规",
            has_records and set(status_counter) <= set(STATUS_VALUES),
            str(dict(status_counter)),
        ),
        ("L5 status 三态齐全", all(status_counter.get(v, 0) > 0 for v in STATUS_VALUES), ""),
        (
            "L6 version 全覆盖",
            has_records and not version_missing,
            f"缺 {','.join(version_missing)}" if version_missing else "ok",
        ),
        (
            "L7 doc_title 合法（6–40 字、非元数据键）",
            has_records and not bad_titles,
            "; ".join(bad_titles) if bad_titles else "ok",
        ),
        ("L8 无残留页眉横幅", has_records and leftovers_banner == 0, str(leftovers_banner)),
        ("L9 无残留页码", has_records and leftovers_page == 0, str(leftovers_page)),
        (
            "L10 每份 ## ≥ 2",
            bool(section_counts) and all(v >= 2 for v in section_counts.values()),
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
            has_records and not marker_over,
            "; ".join(marker_over) if marker_over else "ok",
        ),
        ("L13 无残留页脚占位", has_records and footer_left == 0, str(footer_left)),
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
    C.LOAD_REPORT.parent.mkdir(parents=True, exist_ok=True)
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
