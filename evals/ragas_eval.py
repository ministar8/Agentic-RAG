"""RAGAS 同口径中文语义评测：Faithfulness / Answer Correctness / Context Recall。

基于已有端到端报告（`e2e_probe` 产出 JSON）与题库参考答案（`bench_hard.jsonl` /
`bench_450.jsonl`），调用独立裁判模型对每题执行原子事实分解，在 Python 侧按 RAGAS
数学定义确定性计算三项核心指标：

1. Faithfulness（忠实度）= `supported_claims / total_claims`
2. Answer Correctness（答案正确性，F1）= `2 * tp / (2 * tp + fp + fn)`
   （同时报告 `answer_recall = tp / (tp + fn)` 与矛盾条数 `contradictions`）
3. Context Recall（上下文召回）= `attributed_ref_facts / total_ref_facts`

上下文来源自动适配并如实登记口径：
- 报告行自带 `evidence` 切块原文时，使用精确切块（`context_source="evidence"`）；
- 早期报告仅记录 `sources` 文档编号时，从本地 `chunks.jsonl` 按文档编号重建正文
  （`context_source="sources_reconstructed"`，属文档级近似口径，会在报告中明示）。

用法（**会产生 API 费用**）：
    python -m evals.ragas_eval \
        --report data/eval/reports/graph_eval_e2e_xiaomi_mimo-v2.6-flash.json \
        --judge-channel deepseek --judge-model deepseek-flash
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import re
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.infra import settings as C
from src.infra.llm import build_chat_model

DEFAULT_REPORT = C.REPORT_DIR / "generation" / "graph_eval_e2e_xiaomi_mimo-v2.6-flash.json"
DEFAULT_BENCHES: tuple[Path, ...] = (C.BENCH_HARD, C.BENCH)
DEFAULT_CHUNKS = C.CHUNKS
DEFAULT_CONCURRENCY = 4
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_CONTEXT_CHARS = 12000

_JUDGE_SYSTEM = inspect.cleandoc(
    """
    你是银行对公账户制度问答系统的严格评测裁判（遵循 RAGAS 原子事实分解口径）。
    你会收到：用户问题、参考标准答案（ground_truth）、检索上下文（contexts）与模型回答（answer）。

    请逐项执行原子事实核对，并**只输出一个合法 JSON 对象**（不要 Markdown 代码块、不要多余说明）：
    {
      "faithfulness_total_claims": <int, 回答中可核验制度事实断言总数；不含礼貌语或诚实拒答>,
      "faithfulness_supported_claims": <int, 被检索上下文明确支撑的断言条数，<= total>,
      "faithfulness_unsupported_examples": [<最多 3 条未支撑断言简述，无则 []>],
      "correctness_tp": <int, 标准答案关键事实中模型准确覆盖且语义一致的条数>,
      "correctness_fn": <int, 标准答案关键事实中模型遗漏或答错的条数>,
      "correctness_fp": <int, 与标准答案矛盾或错误/编造的结论条数；不矛盾的原文补充不计>,
      "correctness_contradictions": <int, 与标准答案明确冲突的条数，<= fp>,
      "correctness_note": "<不超过 60 字评价：覆盖了什么、漏了或错了什么>",
      "context_recall_total_facts": <int, 标准答案拆解出的关键事实总数，>= 1>,
      "context_recall_attributed_facts": <int, 可在检索上下文找到依据的条数，<= total>
    }

    裁决细则：
    1. 数字、时限、金额、审批节点、适用地域、现行/废止版本等硬参数严格核对，差一项不算一致；
    2. 对未覆盖部分诚实声明“证据不足”不计入 faithfulness 错误，但若属标准答案必答项计入 fn；
    3. 严禁虚构数字，所有计数必须为非负整数且满足子项 <= 总数。
    """
)


def load_benches(paths: Sequence[Path] = DEFAULT_BENCHES) -> dict[str, dict[str, Any]]:
    """加载题库（优先前者），返回 `case_id -> case` 映射。"""
    cases: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row: dict[str, Any] = json.loads(line)
                cid = str(row.get("case_id") or "").strip()
                if cid and cid not in cases:
                    cases[cid] = row
    return cases


def load_chunks_by_doc(path: Path = DEFAULT_CHUNKS) -> dict[str, list[dict[str, Any]]]:
    """按 `doc_id` 索引本地语料切块，用于早期未存 `evidence` 报告的文档级上下文重建。"""
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not path.exists():
        return dict(by_doc)
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row: dict[str, Any] = json.loads(line)
            if row.get("_type") == "meta":
                continue
            doc_id = str(row.get("doc_id") or "").strip()
            if doc_id:
                by_doc[doc_id].append(row)
    return dict(by_doc)


def _normalize_doc_id(source: str) -> str:
    """兼容 `'A15'` 与 `'A15《标题》'` 两种来源写法，提取前缀文档编号。"""
    m = re.match(r"([A-Za-z]\d+)", (source or "").strip())
    return m.group(1).upper() if m else (source or "").strip()


def build_contexts(
    row: Mapping[str, Any],
    chunks_by_doc: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> tuple[str, str, int]:
    """为单题构造裁判可见的检索上下文，返回 `(text, context_source, n_blocks)`。"""
    raw_ev = row.get("evidence")
    blocks: list[str] = []
    source_kind = "none"

    if isinstance(raw_ev, list) and raw_ev:
        source_kind = "evidence"
        for idx, ev in enumerate(raw_ev, start=1):
            if not isinstance(ev, Mapping):
                continue
            doc_id = str(ev.get("doc_id") or "")
            title = str(ev.get("doc_title") or "")
            ver = str(ev.get("version") or "")
            content = str(ev.get("content") or ev.get("text") or "").strip()
            if not content:
                continue
            header = f"[{idx}] {doc_id} {title} {ver}".strip()
            blocks.append(f"{header}\n{content}")
    else:
        raw_sources = row.get("sources")
        if isinstance(raw_sources, list) and raw_sources:
            seen_docs: list[str] = []
            for src in raw_sources:
                doc_id = _normalize_doc_id(str(src))
                if doc_id and doc_id not in seen_docs:
                    seen_docs.append(doc_id)
            for doc_id in seen_docs:
                for ch in chunks_by_doc.get(doc_id, ()):
                    text = str(ch.get("text") or "").strip()
                    if not text:
                        continue
                    cid = str(ch.get("chunk_id") or doc_id)
                    ver = str(ch.get("version") or "")
                    status = str(ch.get("status") or "")
                    blocks.append(f"[{cid} | {ver} | {status}]\n{text}")
            if blocks:
                source_kind = "sources_reconstructed"

    if not blocks:
        return "（无检索上下文）", source_kind, 0

    joined = "\n\n".join(blocks)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
    return joined, source_kind, len(blocks)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """从裁判输出中稳健提取第一个合法 JSON 对象（兼容包裹在代码块里的返回）。"""
    if not text:
        return None
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _non_neg_int(val: object, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return max(0, int(val))
    try:
        return max(0, int(str(val).strip()))
    except (TypeError, ValueError):
        return default


def parse_judge_payload(raw_text: str) -> dict[str, Any]:
    """解析裁判 JSON 并按 RAGAS 公式确定性计算三项得分。"""
    data = _extract_json_object(raw_text)
    if data is None:
        raise ValueError(f"裁判输出不含合法 JSON：{raw_text[:120]!r}")

    f_total = _non_neg_int(data.get("faithfulness_total_claims"))
    f_supp = min(f_total, _non_neg_int(data.get("faithfulness_supported_claims")))
    faithfulness = (f_supp / f_total) if f_total > 0 else 1.0

    tp = _non_neg_int(data.get("correctness_tp"))
    fn = _non_neg_int(data.get("correctness_fn"))
    fp = _non_neg_int(data.get("correctness_fp"))
    contradictions = min(fp, _non_neg_int(data.get("correctness_contradictions")))
    denom_f1 = 2 * tp + fp + fn
    answer_correctness = (2 * tp / denom_f1) if denom_f1 > 0 else 0.0
    answer_recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    answer_precision = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if tp == 0 and fp == 0 else 0.0)

    c_total = _non_neg_int(data.get("context_recall_total_facts"))
    c_attr = min(c_total, _non_neg_int(data.get("context_recall_attributed_facts")))
    context_recall = (c_attr / c_total) if c_total > 0 else 0.0

    raw_examples = data.get("faithfulness_unsupported_examples")
    unsupported_examples = (
        [str(x).strip() for x in raw_examples if str(x).strip()][:3]
        if isinstance(raw_examples, list)
        else []
    )
    note = " ".join(str(data.get("correctness_note") or "").split())[:160]

    return {
        "faithfulness": round(faithfulness, 4),
        "answer_correctness": round(answer_correctness, 4),
        "answer_recall": round(answer_recall, 4),
        "answer_precision": round(answer_precision, 4),
        "context_recall": round(context_recall, 4),
        "counts": {
            "faithfulness_supported": f_supp,
            "faithfulness_total": f_total,
            "correctness_tp": tp,
            "correctness_fn": fn,
            "correctness_fp": fp,
            "contradictions": contradictions,
            "context_recall_attributed": c_attr,
            "context_recall_total": c_total,
        },
        "unsupported_examples": unsupported_examples,
        "note": note,
    }


def _build_judge_prompt(
    *,
    question: str,
    expected_answer: str,
    expected_behavior: str,
    contexts: str,
    answer: str,
) -> list[SystemMessage | HumanMessage]:
    human = inspect.cleandoc(
        f"""
        【用户问题】
        {question}

        【期望行为】
        {expected_behavior or "直接回答"}

        【参考标准答案（ground_truth）】
        {expected_answer}

        【检索上下文（contexts）】
        {contexts}

        【待测模型回答（answer）】
        {answer}
        """
    )
    return [SystemMessage(content=_JUDGE_SYSTEM), HumanMessage(content=human)]


async def judge_row(
    row: Mapping[str, Any],
    case: Mapping[str, Any],
    chunks_by_doc: Mapping[str, Sequence[Mapping[str, Any]]],
    model: BaseChatModel,
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> dict[str, Any]:
    """对单条端到端结果执行一次 RAGAS 语义裁判。"""
    case_id = str(row.get("case_id") or case.get("case_id") or "")
    question = str(row.get("question") or case.get("question") or "")
    answer = str(row.get("answer") or "")
    expected_answer = str(case.get("expected_answer") or "")
    expected_behavior = str(case.get("expected_behavior") or "")
    perturbation = str(row.get("perturbation") or case.get("perturbation") or "未分类")
    qtype = str(case.get("qtype") or "")

    contexts, context_source, n_context_blocks = build_contexts(
        row, chunks_by_doc, max_chars=max_context_chars
    )

    base: dict[str, Any] = {
        "case_id": case_id,
        "perturbation": perturbation,
        "qtype": qtype,
        "question": question,
        "expected_doc_ids": list(case.get("expected_doc_ids") or []),
        "sources": list(row.get("sources") or []),
        "status": row.get("status"),
        "citation_valid": row.get("citation_valid"),
        "cited_ratio": row.get("cited_ratio"),
        "hedge": row.get("hedge"),
        "context_source": context_source,
        "n_context_blocks": n_context_blocks,
    }

    if not expected_answer:
        return {**base, "ok": False, "judge_error": "题库缺少 expected_answer"}
    if not answer.strip():
        return {**base, "ok": False, "judge_error": "待测回答为空"}

    messages = _build_judge_prompt(
        question=question,
        expected_answer=expected_answer,
        expected_behavior=expected_behavior,
        contexts=contexts,
        answer=answer,
    )
    t0 = time.perf_counter()
    try:
        resp = await model.ainvoke(messages)
        raw_text = resp.text if hasattr(resp, "text") else str(resp.content)
        parsed = parse_judge_payload(raw_text)
        return {
            **base,
            **parsed,
            "ok": True,
            "judge_elapsed_s": round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        return {
            **base,
            "ok": False,
            "judge_error": f"{type(exc).__name__}: {exc}",
            "judge_elapsed_s": round(time.perf_counter() - t0, 2),
        }


def _avg(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def aggregate_ragas(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """汇总全部与分扰动类型的 RAGAS 指标。"""
    ok_rows = [r for r in rows if r.get("ok")]

    def _agg(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(subset),
            "faithfulness": _avg([float(r["faithfulness"]) for r in subset]),
            "answer_correctness": _avg([float(r["answer_correctness"]) for r in subset]),
            "answer_recall": _avg([float(r["answer_recall"]) for r in subset]),
            "answer_precision": _avg([float(r["answer_precision"]) for r in subset]),
            "context_recall": _avg([float(r["context_recall"]) for r in subset]),
            "contradiction_cases": sum(
                1 for r in subset if (r.get("counts") or {}).get("contradictions", 0) > 0
            ),
            "perfect_faithfulness_rate": _avg(
                [1.0 if float(r["faithfulness"]) >= 0.999 else 0.0 for r in subset]
            ),
        }

    by_perturbation: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_context_source: dict[str, int] = defaultdict(int)
    for r in rows:
        by_context_source[str(r.get("context_source") or "none")] += 1
    for r in ok_rows:
        by_perturbation[str(r.get("perturbation") or "未分类")].append(r)

    return {
        "n_total": len(rows),
        "n_scored": len(ok_rows),
        "n_failed": len(rows) - len(ok_rows),
        "context_sources": dict(by_context_source),
        "overall": _agg(ok_rows),
        "by_perturbation": {k: _agg(v) for k, v in by_perturbation.items()},
    }


def render_markdown(payload: Mapping[str, Any]) -> str:
    """生成可直接纳入论文实验章节的 Markdown 评测报告。"""
    summary = payload["summary"]
    overall = summary["overall"]
    by_pert = summary["by_perturbation"]
    rows: list[dict[str, Any]] = list(payload["rows"])
    ok_rows = [r for r in rows if r.get("ok")]

    def _fmt(v: float | None) -> str:
        return "N/A" if v is None else f"{v:.4f}"

    lines = [
        "# RAGAS 同口径语义质量评测报告",
        "",
        f"- 日期：{payload['evaluated_at']}",
        f"- 被测报告：`{payload['source_report']}`"
        f"（被测模型：`{payload['tested_channel']}/{payload['tested_model']}`）",
        f"- 裁判模型：`{payload['judge_channel']}/{payload['judge_model']}`"
        "（独立厂商，避免同模型自判偏差）",
        f"- 样本规模：{summary['n_scored']}/{summary['n_total']} 题完成打分"
        f"（失败 {summary['n_failed']} 题，总耗时 {payload['elapsed_s']}s）",
        f"- 上下文口径：`{json.dumps(summary['context_sources'], ensure_ascii=False)}`",
        "",
    ]
    if summary["context_sources"].get("sources_reconstructed", 0) > 0:
        lines.extend(
            [
                "> **口径说明**：该 40 题早期报告未保存逐块 `evidence` 原文，仅记录命中文档"
                "编号 `sources`；本次从本地 `chunks.jsonl` 按 `sources` 重建完整命中文档正文"
                "作为上下文。因此 `Answer Correctness` 为**严格精确值**，"
                "`Faithfulness` 与 `Context Recall` 为**文档级近似口径**。",
                "",
            ]
        )

    lines.extend(
        [
            "## 1. 总体指标（RAGAS 原子事实分解口径）",
            "",
            "| 指标 | 均值 | 说明 |",
            "|---|---:|---|",
            f"| **Faithfulness（忠实度）** | **{_fmt(overall['faithfulness'])}** "
            f"| 上下文支撑比例（满分率 {_fmt(overall['perfect_faithfulness_rate'])}） |",
            f"| **Answer Correctness（正确性 F1）** | **{_fmt(overall['answer_correctness'])}** "
            f"| 原子事实 F1（Recall={_fmt(overall['answer_recall'])}，"
            f"Precision={_fmt(overall['answer_precision'])}） |",
            f"| **Context Recall（上下文召回）** | **{_fmt(overall['context_recall'])}** "
            "| `expected_answer` 关键事实在检索上下文中的可归因比例 |",
            f"| 存在事实矛盾题数 | {overall['contradiction_cases']}/{overall['n']} "
            "| 模型结论与标准答案存在明确数值/规则冲突的题数 |",
            "",
            "## 2. 按扰动类型分层表现",
            "",
            "| 扰动类型 | n | Faithfulness | Correctness | Recall | Context Recall | 矛盾题 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pert, stats in by_pert.items():
        lines.append(
            f"| {pert} | {stats['n']} | {_fmt(stats['faithfulness'])} | "
            f"{_fmt(stats['answer_correctness'])} | {_fmt(stats['answer_recall'])} | "
            f"{_fmt(stats['context_recall'])} | {stats['contradiction_cases']} |"
        )

    # 低分诊断：列出 Answer Correctness 最低的 8 题
    worst = sorted(ok_rows, key=lambda r: (r["answer_correctness"], r["faithfulness"]))[:8]
    if worst:
        lines.extend(
            [
                "",
                "## 3. 低分与失分案例诊断（按 Answer Correctness 升序 Top 8）",
                "",
                "| 题号 | 类型 | Correctness | Faithfulness | Ctx Recall | 命中 / 期望 | 评语 |",
                "|---|---|---:|---:|---:|---|---|",
            ]
        )
        for r in worst:
            srcs = ",".join(r.get("sources") or [])
            exps = ",".join(r.get("expected_doc_ids") or [])
            note = str(r.get("note") or "").replace("|", "｜")
            lines.append(
                f"| {r['case_id']} | {r['perturbation']} | {r['answer_correctness']:.3f} | "
                f"{r['faithfulness']:.3f} | {r['context_recall']:.3f} | "
                f"`{srcs}` / `{exps}` | {note} |"
            )

    lines.append("")
    return "\n".join(lines)


async def run_eval(
    *,
    report_path: Path,
    judge_channel: str,
    judge_model: str,
    limit: int | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    timeout: float = DEFAULT_TIMEOUT,
    out_prefix: Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """执行完整 RAGAS 语义打分并落盘 JSON + Markdown 报告。"""
    raw_report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    report_rows: list[dict[str, Any]] = list(raw_report.get("rows") or [])
    if limit is not None:
        report_rows = report_rows[:limit]

    benches = load_benches()
    chunks_by_doc = load_chunks_by_doc()
    model = build_chat_model(channel_id=judge_channel, model=judge_model)
    if hasattr(model, "timeout"):
        model = model.model_copy(update={"timeout": timeout})

    sem = asyncio.Semaphore(max(1, concurrency))
    t0 = time.perf_counter()

    async def _worker(idx: int, row: dict[str, Any]) -> dict[str, Any]:
        cid = str(row.get("case_id") or "")
        case = benches.get(cid, {})
        async with sem:
            res = await judge_row(row, case, chunks_by_doc, model)
        tag = (
            f"F={res['faithfulness']:.2f} C={res['answer_correctness']:.2f} "
            f"CR={res['context_recall']:.2f} ({res['judge_elapsed_s']}s)"
            if res.get("ok")
            else f"ERR={res.get('judge_error')}"
        )
        print(
            f"  [{idx:02d}/{len(report_rows):02d}] {cid} ({res['perturbation']}) -> {tag}",
            flush=True,
        )
        return res

    scored_rows = await asyncio.gather(*(_worker(i, r) for i, r in enumerate(report_rows, start=1)))
    elapsed_s = round(time.perf_counter() - t0, 1)
    summary = aggregate_ragas(scored_rows)

    payload: dict[str, Any] = {
        "eval": "ragas_semantic_v1",
        "evaluated_at": datetime.now(UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "source_report": report_path.name,
        "tested_channel": str(raw_report.get("channel") or ""),
        "tested_model": str(raw_report.get("model") or ""),
        "judge_channel": judge_channel,
        "judge_model": judge_model,
        "elapsed_s": elapsed_s,
        "summary": summary,
        "rows": scored_rows,
    }

    safe_judge = re.sub(r"[^A-Za-z0-9_.-]+", "_", judge_model)
    prefix = out_prefix or (
        C.REPORT_DIR / "generation" / f"ragas_eval_{report_path.stem}_by_{safe_judge}"
    )
    json_path = Path(f"{prefix}.json")
    md_path = Path(f"{prefix}.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    return json_path, md_path, payload


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：对指定端到端报告执行 RAGAS 语义打分并输出 JSON/Markdown。"""
    parser = argparse.ArgumentParser(description="RAGAS 同口径中文语义质量评测")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="端到端报告 JSON 路径")
    parser.add_argument("--judge-channel", default="deepseek", help="裁判模型渠道")
    parser.add_argument("--judge-model", default="deepseek-flash", help="裁判模型名称")
    parser.add_argument("--limit", type=int, default=None, help="仅评前 N 题（调试用）")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="并发数")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="单题裁判超时（秒）")
    parser.add_argument("--out-prefix", type=Path, default=None, help="输出路径前缀（不含后缀）")
    args = parser.parse_args(argv)

    print(
        f"开始 RAGAS 语义评测：{args.report.name} | 裁判={args.judge_channel}/{args.judge_model}"
        f" | 并发={args.concurrency}",
        flush=True,
    )
    json_path, md_path, payload = asyncio.run(
        run_eval(
            report_path=args.report,
            judge_channel=args.judge_channel,
            judge_model=args.judge_model,
            limit=args.limit,
            concurrency=args.concurrency,
            timeout=args.timeout,
            out_prefix=args.out_prefix,
        )
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"JSON → {json_path}")
    print(f"MD   → {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
