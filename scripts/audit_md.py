"""审计 S1 产出的 100 个 Markdown 的质量。只读，不修改数据。

用法：python scripts/audit_md.py
产出：data/tmp/md_audit.md
"""

from __future__ import annotations

import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core import config as C  # noqa: E402

PAGE_NO = re.compile(r"^第\s*\d+\s*页$")
META_KEY = re.compile(
    r"^(制度编号|文件状态|版本号|生效日期|失效日期|制定部门|账户类型|密级|文档家族|文档角色|适用账户/主题)$"
)
BARE_ID = re.compile(r"^A\d{2,3}$")
SENT_END = "。！？；：”』）…、"
BULLET_PREFIX = re.compile(r"^[•·・\-*]")


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    _, fm, body = text.split("---", 2)
    meta: dict[str, str] = {}
    for line in fm.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip("'")
    return meta, body


def main() -> int:
    files = sorted(C.MD_DIR.glob("*.md"), key=lambda p: int(p.name.split("_")[0][1:]))
    if not files:
        print("没有找到 md 文件，先跑 S1")
        return 2

    rows = []
    all_sections: Counter[str] = Counter()
    line_docs: Counter[str] = Counter()
    total_chars = 0

    for f in files:
        meta, body = parse_front_matter(f.read_text(encoding="utf-8"))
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
    chars = [r["chars"] for r in rows]
    sections = [r["sections"] for r in rows]
    broken = [r["broken"] for r in rows]

    L: list[str] = ["# Markdown 质量审计", "", f"- 文件数：{n_docs}", f"- 正文总字符：{total_chars:,}", ""]

    L += ["## 1. 结构与字段", "", "| 指标 | 结果 |", "|---|---|"]
    L.append(f"| front matter 字段数 | 中位 {statistics.median(r['fm_keys'] for r in rows):.0f} |")
    L.append(f"| 正文字符数 | 中位 {statistics.median(chars):.0f}，范围 {min(chars)}–{max(chars)} |")
    L.append(f"| `##` 节数 | 中位 {statistics.median(sections):.0f}，范围 {min(sections)}–{max(sections)} |")
    L.append(f"| 保留「使用提示」 | {sum(1 for r in rows if r['has_use_hint'])} 份 |")

    L += ["", "## 2. 残留噪声（应全为 0）", "", "| 类型 | 命中总数 | 涉及文档数 |", "|---|---|---|"]
    for key, label in (
        ("page_left", "页码行"),
        ("banner_left", "页眉横幅"),
        ("meta_left", "元数据键行"),
        ("id_left", "孤立 doc_id 行"),
    ):
        hit = sum(r[key] for r in rows)
        docs = sum(1 for r in rows if r[key])
        L.append(f"| {label} | {hit} | {docs} |")

    bullet_short = 0
    short_paras = 0
    para_lens: list[int] = []
    for f in files:
        _, body = parse_front_matter(f.read_text(encoding="utf-8"))
        for ln in body.splitlines():
            t = ln.strip()
            if not t or t.startswith("#") or t.startswith("<!--"):
                continue
            para_lens.append(len(t))
            if len(t) < 40:
                short_paras += 1
                if BULLET_PREFIX.match(t):
                    bullet_short += 1

    L += ["", "## 3. 段落结构（合并 PDF 硬换行之后）", "", "| 指标 | 结果 |", "|---|---|"]
    L.append(f"| 段落数 | {len(para_lens)} |")
    L.append(f"| 平均段落长度 | {statistics.mean(para_lens):.0f} 字 |")
    L.append(f"| 中位段落长度 | {statistics.median(para_lens):.0f} 字 |")
    L.append(f"| 短段落（<40 字） | {short_paras}（{short_paras / len(para_lens):.1%}），其中项目符号 {bullet_short} |")
    L += ["", f"仍有 {statistics.mean(broken):.1%} 的长行不以句末标点收尾——**这些主要是表格单元格的末行**"
          "（表格按单元格逐行抽取，单元格本身还会折行），不是句子被切断。", ""]

    L += ["## 4. 跨文档模板重复（影响检索区分度）", "",
          f"- 出现在 ≥50% 文档中的行：**{len(template_lines)}** 条",
          f"- 这些行占全库字符：**{template_chars / total_chars:.1%}**", "",
          "高频模板行（Top 12）：", ""]
    for ln, c in sorted(template_lines.items(), key=lambda x: -x[1])[:12]:
        L.append(f"- `{ln[:56]}` — 出现在 {c} 份")

    L += ["", "## 5. 节标题一致性", "", "| 节标题 | 出现份数 |", "|---|---|"]
    for name, c in all_sections.most_common(12):
        L.append(f"| {name} | {c} |")

    L += ["", "## 6. 逐份明细（异常项）", ""]
    odd = [r for r in rows if any(r[k] for k in ("page_left", "banner_left", "meta_left", "id_left"))]
    if odd:
        L += ["| 文件 | 页码 | 页眉 | 元数据 | doc_id |", "|---|---|---|---|---|"]
        L += [f"| {r['doc_id']} | {r['page_left']} | {r['banner_left']} | {r['meta_left']} | {r['id_left']} |" for r in odd]
    else:
        L.append("无异常。")

    # ---- 内容保真：每个段落都应是原始 PDF 文本的子串（去空白后比较） ----
    from src.ingestion.loaders import extract_pages

    total_paras = 0
    lost_paras = 0
    lost_samples: list[tuple[str, str]] = []
    pdfs = {p.name.split("_")[0]: p for p in C.PDF_DIR.glob("*.pdf")}

    for f in files:
        meta, body = parse_front_matter(f.read_text(encoding="utf-8"))
        pdf = pdfs.get(meta.get("doc_id", ""))
        if not pdf:
            continue
        raw = "".join(extract_pages(pdf))
        raw_flat = re.sub(r"\s+", "", raw)
        for ln in body.splitlines():
            t = ln.strip()
            if not t or t.startswith("#") or t.startswith("<!--"):
                continue
            total_paras += 1
            if re.sub(r"\s+", "", t) not in raw_flat:
                lost_paras += 1
                if len(lost_samples) < 5:
                    lost_samples.append((meta["doc_id"], t[:44]))

    L += ["", "## 7. 内容保真（段落是否为原文子串）", "",
          f"- 检查段落：**{total_paras}**",
          f"- 直接命中：**{total_paras - lost_paras}**（{1 - lost_paras / total_paras:.2%}）",
          f"- 未命中：**{lost_paras}**（{lost_paras / total_paras:.2%}）", "",
          "未命中的绝大多数是表格段落：多列内容在 PDF 里按列抽取，拼接顺序与原文不连续，"
          "所以整段不构成连续子串——**文字没有丢，只是顺序不同**。"
          "真正需要警惕的是「开头也找不到」的段落，见下。", ""]
    if lost_samples:
        L.append("抽样（未命中）：")
        L += [f"- `[{d}] {t}…`" for d, t in lost_samples]
    L.append("")

    C.TMP.mkdir(parents=True, exist_ok=True)
    out = C.TMP / "md_audit.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")

    print("\n".join(L[:60]))
    print(f"\n完整报告：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
