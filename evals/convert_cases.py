"""把 xlsx 评测案例转成 data/eval/benches/bench_450.jsonl。

用法：python -m evals.convert_cases
前置：data/external/bank-rag-benchmark/ 下的 xlsx
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from openpyxl import load_workbook  # type: ignore[import-untyped]

from src.infra import settings as C

# 文档引用形如 "A01 全国工程款专用账户操作规程_V3.0.pdf"，取开头的 A + 数字。
# 注意不能写 `\b`：中文也算 \w，"A01全国…" 这种没有空格的写法下数字与汉字之间
# 不存在单词边界，正则会静默失配（实测 72 条相似文档题因此解析为空）。
DOC_REF_RE = re.compile(r"^(A\d{2,3})")
ANSWER_SPLIT_RE = re.compile(r"【(预期行为|标准答案)】")


def parse_expected(raw: str) -> tuple[str, str]:
    """把「【预期行为】…【标准答案】…」拆成两个字段。"""
    if not raw:
        return "", ""
    parts = ANSWER_SPLIT_RE.split(raw)
    # parts = ['', '预期行为', '内容', '标准答案', '内容']
    out: dict[str, str] = {}
    for i in range(1, len(parts) - 1, 2):
        out[parts[i]] = parts[i + 1].strip()
    return out.get("预期行为", ""), out.get("标准答案", raw.strip())


def parse_doc_ids(raw: str) -> list[str]:
    """多目标：每行一个文档引用，取 doc_id，保持原顺序、去重。"""
    ids: list[str] = []
    for line in (raw or "").splitlines():
        m = DOC_REF_RE.match(line.strip())
        if m and m.group(1) not in ids:
            ids.append(m.group(1))
    return ids


def main() -> int:
    """命令行入口。"""
    if not C.CASES_XLSX.exists():
        raise SystemExit(f"缺少 {C.CASES_XLSX}")

    wb = load_workbook(C.CASES_XLSX, data_only=True)
    try:
        ws = wb["测试案例"]
        rows = [r for r in ws.iter_rows(values_only=True)][1:]
    finally:
        wb.close()

    # 语料里实际存在的文档，用来交叉核对
    have_docs = {p.name.split("_")[0] for p in C.MD_DIR.glob("*.md")}

    cases: list[dict[str, Any]] = []
    missing_docs: list[tuple[str, str]] = []
    empty_ids: list[str] = []

    for r in rows:
        if not r or not r[0]:
            continue
        case_id, qtype, question, difficulty, expected, refs = r[:6]
        behavior, answer = parse_expected(str(expected or ""))
        doc_ids = parse_doc_ids(str(refs or ""))

        if not doc_ids:
            empty_ids.append(str(case_id))
        for d in doc_ids:
            if d not in have_docs:
                missing_docs.append((str(case_id), d))

        cases.append(
            {
                "case_id": str(case_id).strip(),
                "qtype": str(qtype or "").strip(),
                "question": str(question or "").strip(),
                "difficulty": str(difficulty or "").strip(),
                "expected_behavior": behavior,
                "expected_answer": answer,
                "expected_doc_ids": doc_ids,
            }
        )

    # ---- 断言 ----
    qtypes = Counter(c["qtype"] for c in cases)
    difficulties = Counter(c["difficulty"] for c in cases)
    multi = sum(1 for c in cases if len(c["expected_doc_ids"]) > 1)

    checks = [
        ("E1 案例数 = 450", len(cases) == 450, str(len(cases))),
        ("E2 每例都有应命中文档", not empty_ids, f"缺失 {empty_ids[:5]}"),
        ("E3 引用的文档都存在", not missing_docs, f"未找到 {missing_docs[:5]}"),
        ("E4 问题非空", all(c["question"] for c in cases), "ok"),
        ("E5 标准答案非空", all(c["expected_answer"] for c in cases), "ok"),
        ("E6 问题类型 5 类", len(qtypes) == 5, str(dict(qtypes))),
    ]

    C.BENCH_DIR.mkdir(parents=True, exist_ok=True)
    with C.BENCH.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # ---- 报告 ----
    passed = sum(1 for _, ok, _ in checks if ok)
    lines = [
        "# 评测集转换报告",
        "",
        f"- 来源：`{C.CASES_XLSX.name}`（L1，不进仓库）",
        f"- 产出：`{C.BENCH.relative_to(C.ROOT).as_posix()}`（进仓库，评测唯一真源）",
        f"- 案例数：**{len(cases)}**",
        "",
        f"## 断言（{passed}/{len(checks)} 通过）",
        "",
        "| 结果 | 检查 | 实测 |",
        "|---|---|---|",
    ]
    for name, ok, detail in checks:
        lines.append(f"| {'✅' if ok else '❌'} | {name} | {detail} |")

    lines += [
        "",
        "## 分布",
        "",
        "| 问题类型 | 数量 |",
        "|---|---|",
    ]
    for k, v in qtypes.most_common():
        lines.append(f"| {k} | {v} |")
    lines += ["", "| 难度 | 数量 |", "|---|---|"]
    for k, v in difficulties.most_common():
        lines.append(f"| {k} | {v} |")
    multi_ratio = multi / len(cases) if cases else 0.0
    lines += [
        "",
        f"**多目标案例**（应命中 ≥2 份文档）：{multi} 条（{multi_ratio:.0%}）",
        "",
        "> 多目标必须用 `doc_recall@k`（命中数 / 应命中数），单目标 `hit@k` 会把结论吃掉。",
        "",
    ]
    C.BENCH_DIR.joinpath("case_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"写入 {len(cases)} 条 → {C.BENCH}")
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print(f"多目标案例 {multi} 条")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
