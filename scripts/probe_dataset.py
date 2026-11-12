"""一次性数据质量探查：PDF 可解析性 + 测试案例分布。不参与系统运行。"""

import statistics
import sys
from pathlib import Path

from openpyxl import load_workbook
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent / "data" / "external" / "bank-rag-benchmark"
DOCS = ROOT / "documents"
XLSX = ROOT / "bank-rag-benchmark-test-cases.xlsx"


def probe_pdfs() -> None:
    """探查 PDF 可解析性与正文规模。"""
    files = sorted(DOCS.glob("*.pdf"))
    print(f"PDF 总数：{len(files)}")
    rows = []
    for f in files:
        try:
            reader = PdfReader(str(f))
            text = "".join((p.extract_text() or "") for p in reader.pages)
        except Exception as exc:  # noqa: BLE001
            print(f"  [解析失败] {f.name}: {type(exc).__name__}")
            continue
        rows.append((f.name, len(reader.pages), len(text)))

    if not rows:
        print("全部解析失败")
        return

    pages = [r[1] for r in rows]
    chars = [r[2] for r in rows]
    per_page = [c / p if p else 0 for _, p, c in rows]

    print(f"总页数：{sum(pages)}")
    print(f"总字符：{sum(chars):,}")
    print(f"单份字符：中位 {statistics.median(chars):.0f}，最少 {min(chars)}，最多 {max(chars)}")
    print(f"每页字符：中位 {statistics.median(per_page):.0f}，最少 {min(per_page):.0f}")
    print(f"块数估算（500 字/块）：约 {round(sum(chars) / 500)} 块")

    weak = [r for r in rows if r[2] / r[1] < 100]
    print(f"疑似扫描件（每页<100 字）：{len(weak)} 份")
    for name, p, c in weak[:5]:
        print(f"    {name}  页数 {p}  字符 {c}")

    print("\n--- 抽样正文（前 300 字）---")
    for name in (rows[0][0], rows[len(rows) // 2][0], rows[-1][0]):
        path = DOCS / name
        text = "".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
        print(f"\n[{name}]")
        print(text[:300].replace("\n", " "))

    print("\n--- 版式抽样（保留换行，前 800 字）---")
    path = DOCS / rows[0][0]
    text = "".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    print(text[:800])


def probe_xlsx() -> None:
    """探查测试案例表的字段与分布。"""
    wb = load_workbook(XLSX, data_only=True)
    print(f"\n工作表：{wb.sheetnames}")
    ws = wb[wb.sheetnames[0]]
    print(f"尺寸：{ws.max_row} 行 × {ws.max_column} 列")

    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    data = [r for r in rows[1:] if r and r[0] is not None]
    print(f"表头：{header}")
    print(f"有效案例：{len(data)} 行")

    def tally(idx: int, label: str) -> None:
        counter: dict[str, int] = {}
        for r in data:
            counter[str(r[idx])] = counter.get(str(r[idx]), 0) + 1
        print(f"\n{label} 分布：")
        for k, v in sorted(counter.items(), key=lambda x: -x[1]):
            print(f"    {k}: {v}")

    tally(1, "问题类型")
    tally(3, "难度")

    print("\n--- 前 3 条完整案例 ---")
    for r in data[:3]:
        for name, value in zip(header, r):
            print(f"  {name}: {value}")
        print("  " + "-" * 40)

    print("\n--- 应命中文档格式（前 8 条）---")
    for r in data[:8]:
        print(f"    {r[0]} → {r[5]}")

    lens = [len(str(r[4] or "")) for r in data]
    print(
        f"\n预期答案长度：中位 {statistics.median(lens):.0f} 字，最少 {min(lens)}，最多 {max(lens)}"
    )
    qlens = [len(str(r[2] or "")) for r in data]
    print(f"问题长度：中位 {statistics.median(qlens):.0f} 字")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    probe_pdfs()
    probe_xlsx()
