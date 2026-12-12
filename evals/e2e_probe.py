"""端到端真模型探针：经 FastAPI + SSE 走完整图，采集答案、时序与引用质量。

与 `evals/graph_eval.py` 的分工：那个脚本**不跑图**，直接调模型以隔离生成质量；
本脚本走 `POST /api/sessions/{session_id}/messages` 全链路，测的是**真实产品路径**，因此额外覆盖
LangGraph 节点装配、提示词 history、判据分支、SSE 帧序列与首字延迟（TTFT）。

前置：服务已启动（`python -m src.main`），Qdrant / TEI 在跑。

用法（**会产生 API 费用**）：
    python -m evals.e2e_probe --per-type 3            # 难集每类取 3 题
    python -m evals.e2e_probe --cases HM003,HC006     # 指定题号
    python -m evals.e2e_probe --cases HM003,HC006 --session-id <uuid> --tag followup
    python -m evals.e2e_probe --reeval                    # 不调模型，重算已有报告汇总
产出：data/eval/reports/graph_eval_e2e_<channel>_<model>[_<tag>].json
每行完整保存 evidence/trace/meta/query/verdict、SSE event 计数与 error；默认单请求超时 600 秒。
单题请求异常会记为 PROBE_ERROR 并继续；报告区分 attempted/completed，
引用合法率以所有非空答案为分母；TTFT 仅在收到 delta 时记录，done-only 请求为 null。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from typing import Any

from evals.graph_eval import gen_signals
from src.agents.metrics import bad_citations
from src.infra import settings as C

BASE = "http://127.0.0.1:8000"
OUT_DIR = C.REPORT_DIR / "generation"
DEFAULT_TIMEOUT = 600
SUMMARY_VERSION = 3
_CITE = re.compile(r"\[(\d{1,3})\]")


def _auth_headers(token: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def login(username: str, password: str, timeout: int = 10) -> str:
    """向 `/api/auth/login` 换取 Access Token，供开启 JWT 鉴权的服务端探针使用。"""
    req = urllib.request.Request(
        f"{BASE}/api/auth/login",
        data=json.dumps({"username": username, "password": password}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    token = str(payload.get("access_token") or "")
    if not token:
        raise RuntimeError("登录响应缺少 access_token")
    return token


def register(session_id: str, *, token: str | None = None) -> None:
    """先登记会话：消息接口绑定在会话路径下，不存在的会话会 404。幂等，已存在（409）忽略。"""
    req = urllib.request.Request(
        f"{BASE}/api/sessions",
        data=json.dumps({"session_id": session_id}).encode(),
        headers=_auth_headers(token),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except urllib.error.HTTPError as e:
        if e.code != 409:
            raise


def ask(
    question: str,
    session_id: str,
    channel: str,
    model: str,
    timeout: int = DEFAULT_TIMEOUT,
    *,
    token: str | None = None,
) -> dict[str, Any]:
    """发一次 SSE 请求，返回时序、完整证据/trace 与出口字段。"""
    body = json.dumps({"question": question, "channel_id": channel, "model": model}).encode()
    req = urllib.request.Request(
        f"{BASE}/api/sessions/{session_id}/messages",
        data=body,
        headers=_auth_headers(token),
    )
    t0 = time.perf_counter()
    deltas: list[str] = []
    done: dict[str, Any] = {}
    sse_errors: list[dict[str, Any]] = []
    event_counts: dict[str, int] = {}
    ttft: float | None = None
    n_frames = 0
    probe_errors: list[dict[str, Any]] = []
    completed = False
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            event = ""
            for raw in resp:
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("event: "):
                    event = line[7:]
                    n_frames += 1
                    event_counts[event] = event_counts.get(event, 0) + 1
                elif line.startswith("data: "):
                    payload = json.loads(line[6:])
                    if event == "delta":
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        deltas.append(payload["text"])
                    elif event == "done":
                        done = payload
                    elif event == "error":
                        sse_errors.append(payload)
        completed = True
    except urllib.error.HTTPError as exc:
        # 占用、归属、参数这类失败现在发生在开流之前，拿到的是 JSON 信封而不是流
        raw = exc.read().decode("utf-8", "replace")
        code = ""
        try:
            code = str(json.loads(raw).get("code") or "")
        except ValueError:
            code = ""
        probe_errors.append(
            {"type": code or f"HTTP_{exc.code}", "message": f"HTTP {exc.code}: {raw[:200]}"}
        )
    except Exception as exc:
        probe_errors.append({"type": "PROBE_ERROR", "message": f"{type(exc).__name__}: 请求未完成"})
    streamed = "".join(deltas)
    answer = streamed or str(done.get("answer") or "")
    cites = [int(x) for x in _CITE.findall(answer)]
    evidence = done.get("evidence") or []
    chunk_ids = [item.get("chunk_id") for item in evidence]
    errors = list(done.get("errors") or []) + sse_errors + probe_errors
    return {
        "probe_completed": completed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "ttft_s": round(ttft, 2) if ttft is not None else None,
        "timeout_s": timeout,
        "n_frames": n_frames,
        "event_counts": event_counts,
        "done_keys": sorted(done),
        "n_delta_frames": len(deltas),
        "answer_from_done": not streamed and bool(done.get("answer")),
        "answer": answer,
        "n_evidence": len(evidence),
        "n_unique_evidence": len(set(chunk_ids)),
        "n_duplicate_evidence": len(chunk_ids) - len(set(chunk_ids)),
        "evidence_chars": sum(len(item.get("content") or "") for item in evidence),
        "evidence": evidence,
        "n_citations": len(cites),
        "max_citation": max(cites) if cites else 0,
        "citation_out_of_range": bool(bad_citations(answer, len(evidence))),
        "sources": done.get("sources"),
        "query": done.get("query"),
        "verdict": done.get("verdict"),
        "trace": done.get("trace"),
        "meta": done.get("meta"),
        "status": done.get("status"),
        "errors": errors,
        "sse_errors": sse_errors,
    }


def pick(per_type: int, offset: int, cases_arg: str) -> list[dict[str, Any]]:
    """按题号或按扰动类型分层抽样。难集按类型排序，连续切片会全落在同一类型上。"""
    all_cases: list[dict[str, Any]] = [
        json.loads(line)
        for line in C.BENCH_HARD.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if cases_arg:
        want = {c.strip() for c in cases_arg.split(",") if c.strip()}
        return [c for c in all_cases if c["case_id"] in want]
    by_type: dict[str, list[dict[str, Any]]] = {}
    for c in all_cases:
        by_type.setdefault(str(c.get("perturbation", "")), []).append(c)
    return [c for group in by_type.values() for c in group[offset : offset + per_type]]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """聚合时延、引用合法性与生成质量。"""
    ok = [r for r in rows if not r["errors"]]
    answered = [r for r in rows if r.get("answer")]
    status_counts: dict[str, int] = {}
    for row in rows:
        status = row.get("status")
        if status is None:
            status = "error" if row.get("errors") else "unknown"
        key = str(status)
        status_counts[key] = status_counts.get(key, 0) + 1
    ttft = sorted(
        r["ttft_s"]
        for r in rows
        if (r.get("n_delta_frames") or 0) > 0 and r.get("ttft_s") is not None
    )
    summary = {
        "summary_version": SUMMARY_VERSION,
        "n_total": len(rows),
        "n_attempted": len(rows),
        "n_completed": sum(bool(r.get("probe_completed", True)) for r in rows),
        "n": len(ok),
        "n_failed": len(rows) - len(ok),
        "n_answered": len(answered),
        "n_done_only": sum(bool(r.get("answer_from_done")) for r in rows),
        "n_streamed": sum((r.get("n_delta_frames") or 0) > 0 for r in rows),
        "n_ttft_measured": len(ttft),
        "ttft_s": (
            {
                "mean": round(sum(ttft) / len(ttft), 1),
                "median": ttft[len(ttft) // 2],
                "max": ttft[-1],
            }
            if ttft
            else None
        ),
        "citation_valid_rate": (
            round(sum(not r["citation_out_of_range"] for r in answered) / len(answered), 3)
            if answered
            else 0.0
        ),
        "n_citation_invalid": sum(bool(r["citation_out_of_range"]) for r in answered),
        "status_counts": status_counts,
        "n_insufficient_evidence": status_counts.get("insufficient_evidence", 0),
    }
    if not ok:
        return summary

    n = len(ok)
    elapsed = sorted(r["elapsed_s"] for r in ok)
    cites = [r["n_citations"] for r in ok]
    summary.update(
        {
            "latency_s": {
                "mean": round(sum(elapsed) / n, 1),
                "median": elapsed[n // 2],
                "max": elapsed[-1],
            },
            "mean_citations": round(sum(cites) / n, 1),
            "mean_cited_ratio": round(sum(r["cited_ratio"] for r in ok) / n, 3),
            "hedge_rate": round(sum(r["hedge"] for r in ok) / n, 3),
            "mean_answer_chars": round(sum(r["answer_chars"] for r in ok) / n, 1),
            "total_duplicate_evidence": sum(r.get("n_duplicate_evidence", 0) for r in ok),
            "mean_evidence_chars": round(sum(r.get("evidence_chars", 0) for r in ok) / n, 1),
        }
    )
    return summary


def reeval_reports() -> int:
    """不调模型，按当前口径重算已有 e2e 报告并保留旧汇总供审计。"""
    paths = sorted(OUT_DIR.glob("graph_eval_e2e_*.json"))
    if not paths:
        print("没有找到 graph_eval_e2e_*.json", file=sys.stderr)
        return 1
    changed = 0
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        rows = report.get("rows")
        if not isinstance(rows, list) or not rows:
            continue
        for row in rows:
            if isinstance(row, dict) and not row.get("n_delta_frames"):
                row["ttft_s"] = None
        old = report.get("summary")
        if isinstance(old, dict) and old.get("summary_version") == SUMMARY_VERSION:
            continue
        summary = summarize(rows)
        if isinstance(old, dict) and old != summary and "summary_outdated" not in report:
            report["summary_outdated"] = old
        report["summary"] = summary
        report["summary_recomputed_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        report["n_attempted"] = len(rows)
        report["n_completed"] = sum(bool(row.get("probe_completed", True)) for row in rows)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        changed += 1
        old_rate = old.get("citation_valid_rate") if isinstance(old, dict) else None
        print(
            f"{path.name}: citation_valid_rate {old_rate} → {summary['citation_valid_rate']}",
            file=sys.stderr,
        )
    print(f"已重算 {changed}/{len(paths)} 份报告", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    """跑抽样题目、聚合指标并落盘。"""
    ap = argparse.ArgumentParser(description="端到端真模型探针（会产生 API 费用）")
    ap.add_argument("--per-type", type=int, default=3, help="每种扰动取 N 题")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--cases", default="", help="逗号分隔的题号，优先于分层抽样")
    ap.add_argument("--channel", default="xiaomi")
    ap.add_argument("--model", default="mimo-v2.6-flash")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="单请求 SSE 超时秒数")
    ap.add_argument("--tag", default="", help="报告文件名后缀；用于区分不同回归跑次")
    ap.add_argument("--session-id", default=None, help="复用同一会话跑多轮；缺省每题独立 thread")
    ap.add_argument(
        "--token",
        default=None,
        help="Bearer JWT（缺省读 PROBE_TOKEN；未传时可配 --username/--password 自动登录）",
    )
    ap.add_argument("--username", default="", help="自动登录用户名（配合 --password 使用）")
    ap.add_argument("--password", default="", help="自动登录密码（配合 --username 使用）")
    ap.add_argument("--reeval", action="store_true", help="不调模型，按当前口径重算已有报告")
    args = ap.parse_args(argv)
    if args.reeval:
        return reeval_reports()
    if args.timeout < 1:
        ap.error("--timeout 必须大于 0")
    if bool(args.username) ^ bool(args.password):
        ap.error("--username 与 --password 必须同时提供")

    token: str | None = (args.token or os.environ.get("PROBE_TOKEN") or "").strip() or None
    if not token and args.username and args.password:
        token = login(args.username, args.password)

    cases = pick(args.per_type, args.offset, args.cases)
    print(f"抽样 {len(cases)} 题，模型 {args.channel}/{args.model}", file=sys.stderr)
    rows = []
    t0 = time.perf_counter()
    for i, case in enumerate(cases, 1):
        tid = args.session_id or str(uuid.uuid4())
        if i == 1 or not args.session_id:
            if token is not None:
                register(tid, token=token)
            else:
                register(tid)
        if token is not None:
            rec = ask(
                case["question"],
                tid,
                args.channel,
                args.model,
                timeout=args.timeout,
                token=token,
            )
        else:
            rec = ask(case["question"], tid, args.channel, args.model, timeout=args.timeout)
        rec.update(
            {
                "case_id": case["case_id"],
                "perturbation": case.get("perturbation", ""),
                "question": case["question"],
                "session_id": tid,
            }
        )
        rec.update(gen_signals(rec["answer"], rec["n_evidence"]))
        rows.append(rec)
        ttft_label = f"{rec['ttft_s']}s" if rec["ttft_s"] is not None else "N/A"
        print(
            f"  {i}/{len(cases)} {rec['case_id']} {rec['elapsed_s']}s "
            f"ttft={ttft_label} 字={rec['answer_chars']} "
            f"引用={rec['n_citations']}/{rec['n_evidence']} 覆盖={rec['cited_ratio']:.2f} "
            f"越界={rec['citation_out_of_range']} err={bool(rec['errors'])}",
            file=sys.stderr,
            flush=True,
        )

    report = {
        "probe": "e2e",
        "channel": args.channel,
        "model": args.model,
        "n_attempted": len(rows),
        "n_completed": sum(bool(row["probe_completed"]) for row in rows),
        "n_cases": len(rows),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "timeout_s": args.timeout,
        "summary": summarize(rows),
        "rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"graph_eval_e2e_{args.channel}_{args.model}".replace("/", "_")
    if args.tag:
        suffix = re.sub(r"[^A-Za-z0-9_-]+", "_", args.tag).strip("_")
        if suffix:
            tag += f"_{suffix}"
    path = OUT_DIR / f"{tag}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{json.dumps(report['summary'], ensure_ascii=False, indent=1)}", file=sys.stderr)
    print(f"→ {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
