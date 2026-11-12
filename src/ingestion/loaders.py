"""把制度 PDF 转成 Markdown（front matter + `##` 节标题）。

用法：python -m src.ingestion.loaders

元数据抽取失败会直接抛错中止，不填默认值——调用方需按失败退出处理。
产出：documents/*.md、source_manifest.jsonl、load_report.md、tmp/clean_diff/。
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook
from pypdf import PdfReader

from src.infra import settings as C

PAGE_NO_RE = re.compile(r"^第\s*\d+\s*页$")
SECTION_RE = re.compile(r"^[一二三四五六七八九十]+、")
DOC_FILE_RE = re.compile(r"^(A\d{2,3})_(.+)\.pdf$")
DOC_ID_IN_CASE_RE = re.compile(r"(A\d{2,3})")
UNSAFE_CHARS = re.compile(r'[\\/:*?"<>|]')

# 元数据键值：兼容「键 值同行」与「键一行、值下一行」两种版式
FIELD_PATTERNS = {
    "status": re.compile(r"文件状态\s*[|：:]?\s*([^\s|]+)"),
    "version": re.compile(r"版本号?\s*[|：:]?\s*(V[\d.]+(?:-DRAFT)?)"),
    "effective_date": re.compile(r"生效日期\s*[|：:]?\s*([^\s|]+)"),
    "expire_date": re.compile(r"失效日期\s*[|：:]?\s*([^\s|]+)"),
    "family": re.compile(r"文档家族\s*[|：:]?\s*([^\s|]+)"),
    "role": re.compile(r"文档角色\s*[|：:]?\s*([^\s|]+)"),
    "dept": re.compile(r"制定部门\s*[|：:]?\s*([^\s|]+)"),
    "account_type": re.compile(r"账户类型\s*[|：:]?\s*([^\s|]+)"),
}

REQUIRED = ("status", "effective_date")

EXPECTED_DOCS = 100
MIN_DOC_CHARS = 500
STATUS_VALUES = ("现行有效", "已废止", "征求意见稿/从未生效")


# ------------------------------------------------------------------ 工具
def sha256_of(path: Path) -> str:
    """计算文件字节的 sha256，用于清单里的源 PDF 指纹。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_name(text: str) -> str:
    """把文件名中的非法字符替换为 -，供 md 文件名使用。"""
    return UNSAFE_CHARS.sub("-", text).strip()


def extract_pages(pdf: Path) -> list[str]:
    """逐页抽取 PDF 文本，抽不出文字的页记为空串。"""
    reader = PdfReader(str(pdf))
    return [page.extract_text() or "" for page in reader.pages]


# ------------------------------------------------------------------ 清洗
BANNER_MARKERS = ("安澜银行", "内部操作资料", "严禁以草稿或失效版本办理业务")
DOC_ID_LINE_RE = re.compile(r"^A\d{2,3}$")


def strip_noise(pages: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """删除页码、页眉横幅与独立 doc_id 行。

    返回（清洗后页面, [(被删的行, 判定依据)]）。只用固定模式匹配，不用跨页频率。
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
            if any(marker in line for marker in BANNER_MARKERS):
                removed.append((line, "页眉横幅"))
                continue
            if idx < 3 and DOC_ID_LINE_RE.match(line):
                removed.append((line, "页首独立编号"))
                continue
            # 连续同文行去重（页眉标题与正文标题常见重复）
            if out and out[-1] == line:
                removed.append((line, "连续重复行"))
                continue

            out.append(line)

        packed = [ln for i, ln in enumerate(out) if ln or (i and out[i - 1])]
        cleaned.append("\n".join(packed).strip())

    return cleaned, removed


META_KEY_LINE_RE = re.compile(
    r"^(制度编号|文件状态|版本号|生效日期|失效日期|制定部门|账户类型|密级|文档家族|文档角色|适用账户/主题)$"
)
META_INLINE_RE = re.compile(r"^制度编号\s*A\d{2,3}\s*\|")
KEEP_MARKERS = ("使用提示",)
BULLET_RE = re.compile(r"^(?:[•·・\-*]|[（(]?[一二三四五六七八九十]+[)）]|\d+[.、)]|[①-⑩])")
SENT_TAIL = "。！？；"

PageLine = tuple[int, str]


def strip_metadata_block(lines: list[PageLine], title: str) -> list[PageLine]:
    """删除正文里的元数据键值块（已进 front matter），保留「使用提示」等有语义的行。"""
    out: list[PageLine] = []
    skip_value = False

    for page, line in lines:
        stripped = line.strip()

        # 标题只作 `#` 渲染，正文里所有同名行都是跨页页眉，全部删除
        if title and stripped == title:
            continue

        if skip_value:
            is_boundary = (
                not stripped
                or stripped.startswith("## ")
                or SECTION_RE.match(stripped)
                or META_KEY_LINE_RE.match(stripped)
                or any(m in stripped for m in KEEP_MARKERS)
                or len(stripped) > 20
            )
            if not is_boundary:
                # 元数据的值可能折行（如「适用账户/主题」的值占两行），继续跳过
                continue
            skip_value = False

        if META_INLINE_RE.match(stripped):
            # 摘要行自成一行，不该把下一行当成它的值
            continue
        if META_KEY_LINE_RE.match(stripped):
            skip_value = True
            continue

        out.append((page, line))

    return out


def merge_wrapped_lines(lines: list[PageLine]) -> list[PageLine]:
    """合并 PDF 硬换行。

    普通行按句末标点成段，列表行另起，行长中位过短的连续块视为表格。
    段落允许跨页续接，页码记在段落起始处。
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

        if len(block) >= 4 and statistics.median(len(x[1]) for x in block) < 15:
            # 表格：逐行是单元格，单元格内部还可能折行。
            # 用空格连接成一段——保留并列关系，又不让句子被切断。
            flush()
            cells = " ".join(x[1] for x in block)
            out.append((block[0][0], cells))
            i = j
            continue

        if not buf:
            buf_page = page
        buf.append(line)
        if sum(len(x) for x in buf) >= 120 and line[-1] in SENT_TAIL:
            flush()
        i += 1

    flush()
    return out


def to_markdown_body(pages: list[str], title: str = "") -> str:
    """中文序号行转 `##`，删重复元数据头，合并硬换行，页码标在段落边界。"""
    tagged: list[PageLine] = []
    for idx, page in enumerate(pages, start=1):
        for line in page.splitlines():
            stripped = line.strip()
            tagged.append((idx, f"## {stripped}" if SECTION_RE.match(stripped) else line))

    lines = strip_metadata_block(tagged, title)
    lines = merge_wrapped_lines(lines)

    out: list[str] = []
    last_page = 0
    for page, text in lines:
        if page != last_page:
            out.append(f"<!-- page:{page} -->")
            last_page = page
        out.append(text)

    packed: list[str] = []
    for line in out:
        if not line.strip() and packed and not packed[-1].strip():
            continue
        packed.append(line)

    return "\n".join(packed).strip() + "\n"


# ------------------------------------------------------------------ 元数据
def normalize_status(raw: str) -> str:
    """把带限定语的写法归一到三态，例如「现行有效（历史替代说明）」→「现行有效」。

    原值保留在 status_raw 中，归一值用于过滤与统计。
    """
    if raw.startswith("现行有效"):
        return "现行有效"
    if raw.startswith("已废止"):
        return "已废止"
    if raw.startswith("征求意见稿") or raw.startswith("从未生效"):
        return "征求意见稿/从未生效"
    raise ValueError(f"`status` 出现无法归一的取值：{raw!r}")


def parse_metadata(page1: str, doc_id: str) -> dict[str, str]:
    """从清洗后的首页抽标题与元数据字段，status 归一；必填字段缺失即抛错。"""
    head = page1[:1500]
    meta: dict[str, str] = {"doc_id": doc_id}

    title = ""
    for line in head.splitlines():
        line = line.strip()
        if len(line) >= 4 and not line.startswith("制度编号") and not SECTION_RE.match(line):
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


# ------------------------------------------------------------------ 输出
def render_markdown(meta: dict[str, str], body: str) -> str:
    """按固定字段顺序拼 front matter，再接标题与正文。"""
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


def write_clean_diff(doc_id: str, removed: list[tuple[str, str]], before: str, after: str) -> None:
    """写单份文档的清洗对照报告。

    Args:
        doc_id: 文档编号，决定输出文件名。
        removed: 被删的行及其判定依据。
        before: 清洗前的全文。
        after: 清洗后的全文。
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

    (C.CLEAN_DIFF / f"{doc_id}.md").write_text("\n".join(parts), encoding="utf-8")


# ------------------------------------------------------------------ 校验
def load_case_doc_ids() -> set[str]:
    """从案例 xlsx 收集被引用的制度编号，用于覆盖率断言。"""
    wb = load_workbook(C.CASES_XLSX, data_only=True)
    ws = wb[wb.sheetnames[0]]
    ids: set[str] = set()
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if not row or not row[0]:
            continue
        for line in str(row[5] or "").splitlines():
            ids.update(DOC_ID_IN_CASE_RE.findall(line))
    return ids


# ------------------------------------------------------------------ 主流程
def main() -> int:
    """CLI 入口：全量重建 Markdown、清单与报告，返回退出码。"""
    if not C.PDF_DIR.is_dir():
        print(f"[错误] 找不到 PDF 目录：{C.PDF_DIR}")
        return 2

    pdfs = sorted(C.PDF_DIR.glob("*.pdf"), key=lambda p: int(p.name.split("_")[0][1:]))
    print(f"发现 {len(pdfs)} 份 PDF")

    C.MD_DIR.mkdir(parents=True, exist_ok=True)
    C.CLEAN_DIFF.mkdir(parents=True, exist_ok=True)

    # 全量重建：先清空输出目录，避免旧文件名残留造成"同一文档两份"
    for stale in list(C.MD_DIR.glob("*.md")) + list(C.CLEAN_DIFF.glob("*.md")):
        stale.unlink()

    # 全量重建：先清空输出目录，避免旧文件名残留造成"同一文档两份"
    for stale in list(C.MD_DIR.glob("*.md")) + list(C.CLEAN_DIFF.glob("*.md")):
        stale.unlink()

    records: list[dict] = []
    failures: list[str] = []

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
            meta = parse_metadata(cleaned[0], doc_id)
            body = to_markdown_body(cleaned, meta["doc_title"])
            meta["page_count"] = str(len(pages))
            meta["char_len"] = str(len(body))
            meta["source"] = pdf.name

            md = render_markdown(meta, body)
            md_path = C.MD_DIR / f"{doc_id}_{safe_name(meta['doc_title'])}.md"
            md_path.write_text(md, encoding="utf-8")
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
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{pdf.name}: {type(exc).__name__}: {exc}")

    # manifest
    C.MANIFEST.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )

    # ---------- 断言 ----------
    case_ids = load_case_doc_ids()
    got_ids = {r["doc_id"] for r in records}
    status_counter = Counter()
    status_raw_counter = Counter()
    version_missing = 0
    for r in records:
        md_text = (C.MD_DIR / r["md_file"]).read_text(encoding="utf-8")
        for line in md_text.split("---")[1].splitlines():
            if line.startswith("status_raw:"):
                status_raw_counter[line.split(":", 1)[1].strip().strip("'")] += 1
            elif line.startswith("status:"):
                status_counter[line.split(":", 1)[1].strip().strip("'")] += 1
            if line.startswith("version:"):
                version_missing += 0
        if "version:" not in md_text.split("---")[1]:
            version_missing += 1

    leftovers_page = 0
    leftovers_header = 0
    section_counts: dict[str, int] = {}
    for r in records:
        text = (C.MD_DIR / r["md_file"]).read_text(encoding="utf-8")
        body = text.split("---", 2)[2]
        leftovers_page += sum(1 for ln in body.splitlines() if PAGE_NO_RE.match(ln.strip()))
        leftovers_header += sum(
            1 for ln in body.splitlines() if "严禁以草稿或失效版本办理业务" in ln
        )
        section_counts[r["doc_id"]] = sum(1 for ln in body.splitlines() if ln.startswith("## "))

    checks = [
        ("L1 记录数 = 100", len(records) == EXPECTED_DOCS, f"{len(records)}"),
        (
            "L1b 目录文件数 = 记录数",
            len(list(C.MD_DIR.glob("*.md"))) == len(records),
            f"{len(list(C.MD_DIR.glob('*.md')))} vs {len(records)}",
        ),
        (
            "L2 每份 char_len ≥ 500",
            all(r["char_len"] >= MIN_DOC_CHARS for r in records),
            f"min={min((r['char_len'] for r in records), default=0)}",
        ),
        (
            "L4 status 取值合规",
            set(status_counter) <= set(STATUS_VALUES),
            str(dict(status_counter)),
        ),
        ("L5 status 三态齐全", all(status_counter.get(v, 0) > 0 for v in STATUS_VALUES), ""),
        ("L6 version 缺失 15–25", 15 <= version_missing <= 25, str(version_missing)),
        ("L8 无残留页眉", leftovers_header == 0, str(leftovers_header)),
        ("L9 无残留页码", leftovers_page == 0, str(leftovers_page)),
        (
            "L10 每份 ## ≥ 2",
            all(v >= 2 for v in section_counts.values()),
            f"min={min(section_counts.values(), default=0)}",
        ),
        (
            "L11 案例 doc_id 全覆盖",
            case_ids <= got_ids,
            f"缺 {sorted(case_ids - got_ids)}" if case_ids - got_ids else "ok",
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
    report += ["", "## 字段缺失", "", f"- version 缺失：{version_missing} 份", ""]
    if failures:
        report += ["## 失败清单", ""] + [f"- {f}" for f in failures] + [""]
    C.LOAD_REPORT.write_text("\n".join(report), encoding="utf-8")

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
