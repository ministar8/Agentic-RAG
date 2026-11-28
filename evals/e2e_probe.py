"""端到端真模型探针：经 FastAPI + SSE 走完整图，采集答案、时序与引用质量。

与 `evals/graph_eval.py` 的分工：那个脚本**不跑图**，直接调模型以隔离生成质量；
本脚本走 `POST /api/chat` 全链路，测的是**真实产品路径**，因此额外覆盖
LangGraph 节点装配、提示词 history、判据分支、SSE 帧序列与首字延迟（TTFT）。

前置：服务已启动（`python -m src.service.app`），Qdrant / TEI 在跑。

用法（**会产生 API 费用**）：
    python -m evals.e2e_probe --per-type 3            # 难集每类取 3 题
    python -m evals.e2e_probe --cases HM003,HC006     # 指定题号
产出：data/eval/reports/graph_eval_e2e_<channel>_<model>.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
import uuid

from evals.graph_eval import gen_signals
from src.infra import settings as C

BASE = "http://127.0.0.1:8000"
OUT_DIR = C.REPORT_DIR
_CITE = re.compile(r"\[(\d{1,3})\]")


def ask(question: str, thread_id: str, channel: str, model: str) -> dict:
    """发一次 SSE 请求，返回时序、全文与出口字段。"""
    body = json.dumps(
        {"question": question, "thread_id": thread_id, "channel_id": channel, "model": model}
    ).encode()
    req = urllib.request.Request(
        f"{BASE}/api/chat", data=body, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    deltas: list[str] = []
    done: dict = {}
    ttft: float | None = None
    n_frames = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        event = ""
        for raw in resp:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("event: "):
                event = line[7:]
                n_frames += 1
            elif line.startswith("data: "):
                payload = json.loads(line[6:])
                if event == "delta":
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    deltas.append(payload["text"])
                elif event == "done":
                    done = payload
    answer = "".join(deltas)
    cites = [int(x) for x in _CITE.findall(answer)]
    evidence = done.get("evidence") or []
    return {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "ttft_s": round(ttft or 0.0, 2),
        "n_frames": n_frames,
        "answer": answer,
        "n_evidence": len(evidence),
        "n_citations": len(cites),
        "max_citation": max(cites) if cites else 0,
        "citation_out_of_range": bool(cites) and max(cites) > len(evidence),
        "sources": done.get("sources"),
        "query": done.get("query"),
        "verdict": done.get("verdict"),
        "trace": done.get("trace"),
        "meta": done.get("meta"),
        "status": done.get("status"),
        "errors": done.get("errors"),
    }


def pick(per_type: int, offset: int, cases_arg: str) -> list[dict]:
    """按题号或按扰动类型分层抽样。难集按类型排序，连续切片会全落在同一类型上。"""
    all_cases = [
        json.loads(line)
        for line in C.BENCH_HARD.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if cases_arg:
        want = {c.strip() for c in cases_arg.split(",")}
        return [c for c in all_cases if c["case_id"] in want]
    by_type: dict[str, list[dict]] = {}
    for c in all_cases:
        by_type.setdefault(str(c.get("perturbation", "")), []).append(c)
    return [c for group in by_type.values() for c in group[offset : offset + per_type]]


def summarize(rows: list[dict]) -> dict:
    """聚合时延、引用合法性与生成质量。"""
    ok = [r for r in rows if not r["errors"]]
    n = len(ok)
    if not n:
        return {"n": 0}
    elapsed = sorted(r["elapsed_s"] for r in ok)
    ttft = sorted(r["ttft_s"] for r in ok)
    cites = [r["n_citations"] for r in ok]
    return {
        "n": n,
        "n_failed": len(rows) - n,
        "latency_s": {
            "mean": round(sum(elapsed) / n, 1),
            "median": elapsed[n // 2],
            "max": elapsed[-1],
        },
        "ttft_s": {
            "mean": round(sum(ttft) / n, 1),
            "median": ttft[n // 2],
            "max": ttft[-1],
        },
        "citation_valid_rate": sum(not r["citation_out_of_range"] for r in ok) / n,
        "mean_citations": round(sum(cites) / n, 1),
        "mean_cited_ratio": round(sum(r["cited_ratio"] for r in ok) / n, 3),
        "hedge_rate": round(sum(r["hedge"] for r in ok) / n, 3),
        "mean_answer_chars": round(sum(r["answer_chars"] for r in ok) / n, 1),
        "n_verdict_insufficient": sum(
            1 for r in ok if not (r["verdict"] or {}).get("sufficient", True)
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """跑抽样题目、聚合指标并落盘。"""
    ap = argparse.ArgumentParser(description="端到端真模型探针（会产生 API 费用）")
    ap.add_argument("--per-type", type=int, default=3, help="每种扰动取 N 题")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--cases", default="", help="逗号分隔的题号，优先于分层抽样")
    ap.add_argument("--channel", default="xiaomi")
    ap.add_argument("--model", default="mimo-v2.6-flash")
    args = ap.parse_args(argv)

    cases = pick(args.per_type, args.offset, args.cases)
    print(f"抽样 {len(cases)} 题，模型 {args.channel}/{args.model}", file=sys.stderr)
    rows = []
    t0 = time.perf_counter()
    for i, case in enumerate(cases, 1):
        tid = str(uuid.uuid4())
        rec = ask(case["question"], tid, args.channel, args.model)
        rec.update(
            {
                "case_id": case["case_id"],
                "perturbation": case.get("perturbation", ""),
                "question": case["question"],
                "thread_id": tid,
            }
        )
        rec.update(gen_signals(rec["answer"], rec["n_evidence"]))
        rows.append(rec)
        print(
            f"  {i}/{len(cases)} {rec['case_id']} {rec['elapsed_s']}s "
            f"ttft={rec['ttft_s']}s 字={rec['answer_chars']} "
            f"引用={rec['n_citations']}/{rec['n_evidence']} 覆盖={rec['cited_ratio']:.2f} "
            f"越界={rec['citation_out_of_range']} err={bool(rec['errors'])}",
            file=sys.stderr,
            flush=True,
        )

    report = {
        "probe": "e2e",
        "channel": args.channel,
        "model": args.model,
        "n_cases": len(rows),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "summary": summarize(rows),
        "rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"graph_eval_e2e_{args.channel}_{args.model}".replace("/", "_")
    path = OUT_DIR / f"{tag}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{json.dumps(report['summary'], ensure_ascii=False, indent=1)}", file=sys.stderr)
    print(f"→ {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
