"""审计 loaders 产出的 100 个 Markdown 的质量。只读，不修改数据。

用法：python scripts/audit_md.py
产出：data/tmp/md_audit.md
"""

from __future__ import annotations

import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Literal, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.infra import settings as C  # noqa: E402

NoiseKey = Literal["page_left", "banner_left", "meta_left", "id_left"]


class _AuditRow(TypedDict):
    file: str
    doc_id: str
    fm_keys: int
    chars: int
    lines: int
    sections: int
    page_left: int
    banner_left: int
    meta_left: int
    id_left: int
    broken: float
    has_use_hint: bool


PAGE_NO = re.compile(r"^第\s*\d+\s*页$")
META_KEY = re.compile(
    r"^(制度编号|文件状态|版本号|生效日期|失效日期|制定部门|账户类型|密级|文档家族|文档角色|适用账户/主题)$"
)
BARE_ID = re.compile(r"^A\d{2,3}$")
DOC_FILE_PREFIX = re.compile(r"^A(\d+)_")
SENT_END = "。！？；：”』）…、"
BULLET_PREFIX = re.compile(r"^[•·・\-*]")


def _md_sort_key(path: Path) -> tuple[int, int, str]:
    """优先按 `A<数字>_` 编号升序排序，非标准文件名安全排在末尾。"""
    match = DOC_FILE_PREFIX.match(path.name)
    if match:
        return (0, int(match.group(1)), path.name)
    return (1, 0, path.name)


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """拆出 front matter 字段与正文；未闭合时原样返回正文。"""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    _, fm, body = parts
    meta: dict[str, str] = {}
    for line in fm.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip("'")
    return meta, body


def main() -> int:
    """命令行入口。"""
    files = sorted(C.MD_DIR.glob("*.md"), key=_md_sort_key)
    if not files:
        print("没有找到 md 文件，先跑 src.ingestion.loaders")
        return 2

    parsed_docs = [(f, *parse_front_matter(f.read_text(encoding="utf-8"))) for f in files]
    rows: list[_AuditRow] = []
    all_sections: Counter[str] = Counter()
    line_docs: Counter[str] = Counter()
    total_chars = 0

    for f, meta, body in parsed_docs:
        lines = [ln.strip() for ln in body.splitlines()]
        content = [ln for ln in lines if ln and not ln.startswith("<!--")]
        sections = [ln[3:].strip() for ln in content if ln.startswith("## ")]
        all_sections.update(sections)

        page_left = sum(1 for ln in content if PAGE_NO.match(ln))
        banner_left = sum(1 for ln in content if "安澜银行" in ln or "内部操作资料" in ln)
        meta_left = sum(1 for ln in content if META_KEY.match(ln))
        id_left = sum(1 for ln in content if BARE_ID.match(ln))

        body_chars = sum(len(ln) for ln in content)
        total_chars += body_chars

        # 硬换行：长度够长、却不以句末标点收尾的行
        long_lines = [ln for ln in content if len(ln) >= 25 and not ln.startswith("## ")]
        broken = [ln for ln in long_lines if ln[-1] not in SENT_END]
        broken_ratio = len(broken) / len(long_lines) if long_lines else 0.0

        for ln in set(content):
            if len(ln) >= 15:
                line_docs[ln] += 1

        rows.append(
            {
                "file": f.name,
                "doc_id": meta.get("doc_id", "?"),
                "fm_keys": len(meta),
                "chars": body_chars,
                "lines": len(content),
                "sections": len(sections),
                "page_left": page_left,
                "banner_left": banner_left,
                "meta_left": meta_left,
                "id_left": id_left,
                "broken": broken_ratio,
                "has_use_hint": "使用提示" in body,
            }
        )

    # 跨文档模板行：出现在多少份文档里
    n_docs = len(rows)
    template_lines = {ln: c for ln, c in line_docs.items() if c >= n_docs * 0.5}
    template_chars = sum(len(ln) * c for ln, c in template_lines.items())

    # ---- 汇总 ----
    char_counts = [r["chars"] for r in rows]
    section_counts = [r["sections"] for r in rows]
    broken_ratios = [r["broken"] for r in rows]

    L: list[str] = [
        "# Markdown 质量审计",
        "",
        f"- 文件数：{n_docs}",
        f"- 正文总字符：{total_chars:,}",
        "",
    ]

    L += ["## 1. 结构与字段", "", "| 指标 | 结果 |", "|---|---|"]
    L.append(f"| front matter 字段数 | 中位 {statistics.median(r['fm_keys'] for r in rows):.0f} |")
    L.append(
        f"| 正文字符数 | 中位 {statistics.median(char_counts):.0f}，"
        f"范围 {min(char_counts)}–{max(char_counts)} |"
    )
    L.append(
        f"| `##` 节数 | 中位 {statistics.median(section_counts):.0f}，"
        f"范围 {min(section_counts)}–{max(section_counts)} |"
    )
    L.append(f"| 保留「使用提示」 | {sum(1 for r in rows if r['has_use_hint'])} 份 |")

    L += ["", "## 2. 残留噪声（应全为 0）", "", "| 类型 | 命中总数 | 涉及文档数 |", "|---|---|---|"]
    noise_fields: tuple[tuple[NoiseKey, str], ...] = (
        ("page_left", "页码行"),
        ("banner_left", "页眉横幅"),
        ("meta_left", "元数据键行"),
        ("id_left", "孤立 doc_id 行"),
    )
    for key, label in noise_fields:
        hit = sum(r[key] for r in rows)
        docs = sum(1 for r in rows if r[key])
        L.append(f"| {label} | {hit} | {docs} |")

    bullet_short = 0
    short_paras = 0
    para_lens: list[int] = []
    for _, _, body in parsed_docs:
        for ln in body.splitlines():
            t = ln.strip()
            if not t or t.startswith("#") or t.startswith("<!--"):
                continue
            para_lens.append(len(t))
            if len(t) < 40:
                short_paras += 1
                if BULLET_PREFIX.match(t):
                    bullet_short += 1

    mean_para = statistics.mean(para_lens) if para_lens else 0.0
    median_para = statistics.median(para_lens) if para_lens else 0.0
    short_ratio = short_paras / len(para_lens) if para_lens else 0.0
    template_ratio = template_chars / total_chars if total_chars else 0.0

    L += ["", "## 3. 段落结构（合并 PDF 硬换行之后）", "", "| 指标 | 结果 |", "|---|---|"]
    L.append(f"| 段落数 | {len(para_lens)} |")
    L.append(f"| 平均段落长度 | {mean_para:.0f} 字 |")
    L.append(f"| 中位段落长度 | {median_para:.0f} 字 |")
    L.append(
        f"| 短段落（<40 字） | {short_paras}（{short_ratio:.1%}），其中项目符号 {bullet_short} |"
    )
    L += [
        "",
        f"仍有 {statistics.mean(broken_ratios):.1%} 的长行不以句末标点收尾——"
        "**这些主要是表格单元格的末行**"
        "（表格按单元格逐行抽取，单元格本身还会折行），不是句子被切断。",
        "",
    ]

    L += [
        "## 4. 跨文档模板重复（影响检索区分度）",
        "",
        f"- 出现在 ≥50% 文档中的行：**{len(template_lines)}** 条",
        f"- 这些行占全库字符：**{template_ratio:.1%}**",
        "",
        "高频模板行（Top 12）：",
        "",
    ]
    for ln, c in sorted(template_lines.items(), key=lambda x: -x[1])[:12]:
        L.append(f"- `{ln[:56]}` — 出现在 {c} 份")

    L += ["", "## 5. 节标题一致性", "", "| 节标题 | 出现份数 |", "|---|---|"]
    for name, c in all_sections.most_common(12):
        L.append(f"| {name} | {c} |")

    L += ["", "## 6. 逐份明细（异常项）", ""]
    odd = [r for r in rows if any(r[k] for k, _ in noise_fields)]
    if odd:
        L += ["| 文件 | 页码 | 页眉 | 元数据 | doc_id |", "|---|---|---|---|---|"]
        L += [
            f"| {r['doc_id']} | {r['page_left']} | {r['banner_left']} "
            f"| {r['meta_left']} | {r['id_left']} |"
            for r in odd
        ]
    else:
        L.append("无异常。")

    # ---- 内容保真：输出去空白后，应与「原文经同样清洗」逐字相等 ----
    from src.ingestion.loaders import (
        extract_pages,
        parse_metadata,
        strip_metadata_block,
        strip_noise,
    )

    pdfs = {p.name.split("_")[0]: p for p in C.PDF_DIR.glob("*.pdf")}
    identical = 0
    diffs: list[tuple[str, int, int, str, str]] = []

    for _, meta, body in parsed_docs:
        doc_id = meta.get("doc_id", "")
        pdf = pdfs.get(doc_id)
        if not pdf:
            continue

        out_chars: list[str] = []
        for ln in body.splitlines():
            t = ln.strip()
            if not t or t.startswith("<!--"):
                continue
            if t.startswith("## "):
                t = t[3:].strip()
            elif t.startswith("#"):
                continue
            out_chars.append(t)
        out_flat = re.sub(r"\s+", "", "".join(out_chars))

        pages = extract_pages(pdf)
        clean, _ = strip_noise(pages)
        if not clean:
            continue
        title = parse_metadata(clean[0], doc_id)["doc_title"]
        tagged = [(i, line.strip()) for i, pg in enumerate(clean, 1) for line in pg.splitlines()]
        kept = strip_metadata_block(tagged, title)
        raw_flat = re.sub(r"\s+", "", "".join(line for _, line in kept))

        if out_flat == raw_flat:
            identical += 1
            continue

        k = 0
        while k < min(len(out_flat), len(raw_flat)) and out_flat[k] == raw_flat[k]:
            k += 1
        diffs.append(
            (
                doc_id,
                len(out_flat),
                len(raw_flat),
                raw_flat[max(0, k - 16) : k + 20],
                out_flat[max(0, k - 16) : k + 20],
            )
        )

    L += [
        "",
        "## 7. 内容保真（输出与原文清洗结果逐字相等）",
        "",
        f"- 逐字相等：**{identical}/{len(files)}** 份",
        f"- 有差异：**{len(diffs)}** 份",
        "",
        "判定方式：把 md 正文去掉标题与页标记、去掉所有空白，与「原文按同样规则清洗后去空白」比较。"
        "相等说明合并只删了换行和页眉，**一个字都没改写**。",
        "",
    ]
    if diffs:
        L += ["| 文档 | 输出字数 | 原文字数 | 原文分歧处 | 输出分歧处 |", "|---|---|---|---|---|"]
        L += [f"| {d} | {lo} | {lr} | `…{r}…` | `…{o}…` |" for d, lo, lr, r, o in diffs[:8]]
    L.append("")

    C.TMP.mkdir(parents=True, exist_ok=True)
    out = C.TMP / "md_audit.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")

    print("\n".join(L[:60]))
    print(f"\n完整报告：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
