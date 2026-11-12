"""按节边界切分 Markdown，产出 chunks.jsonl 与切分报告。

用法：python -m src.ingestion.chunking
前置：data/corpus/bank/documents/*.md（loaders 的产物）
块大小参数见本文件顶部常量。
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

from src.infra import settings as C
from src.ingestion.chunks import md_manifest_digest, sha256_text

TARGET_CHARS = 400
MAX_CHARS = 600
HARD_MAX = 630  # 单节自身超过 MAX 时的容忍上限，超过才硬切
MIN_CHARS = 150
SECTION_PREFIX = "## "
PAGE_RE = re.compile(r"^<!-- page:(\d+) -->$")


def read_md(path: Path) -> tuple[dict[str, str], list[str], list[int], list[int]]:
    """返回（front matter, 剔除页标记后的正文行, 每行所属页码, 每行绝对行号）。

    绝对行号必须逐行记录，不能用「首行行号 + 下标」推算：页标记行被剔除了，
    下标与绝对行号之间会差出被剔行数（实测 491 块中 391 块偏 1–3 行）。
    """
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path.name}: 缺少 front matter")

    end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    meta: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip("'")

    body: list[str] = []
    pages: list[int] = []
    line_nums: list[int] = []
    current = 1
    for abs_no, line in enumerate(lines[end + 1 :], start=end + 2):
        m = PAGE_RE.match(line.strip())
        if m:
            current = int(m.group(1))
            continue
        body.append(line)
        pages.append(current)
        line_nums.append(abs_no)
    return meta, body, pages, line_nums


def split_sections(body: list[str]) -> list[tuple[str, int, int]]:
    """按 `## ` 切成（节名, 起始行, 结束行），行号为正文内 0-based 下标。"""
    marks: list[tuple[int, str]] = []
    for i, line in enumerate(body):
        s = line.strip()
        if s.startswith(SECTION_PREFIX):
            marks.append((i, s[len(SECTION_PREFIX) :].strip()))

    if not marks:
        return [("", 0, len(body))]

    sections: list[tuple[str, int, int]] = []
    if marks[0][0] > 0:
        sections.append(("", 0, marks[0][0]))
    for k, (i, name) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(body)
        sections.append((name, i, end))

    if len(sections) > 1 and sections[0][0] == "":
        first_name, _, first_end = sections[1]
        sections = [(first_name, 0, first_end)] + sections[2:]
    return sections


def span_chars(body: list[str], start: int, end: int) -> int:
    """区间内的行以换行拼接后的字符数。"""
    return len("\n".join(body[start:end]))


def trim(body: list[str], start: int, end: int) -> tuple[int, int]:
    """去掉区间首尾的空行，返回收紧后的行区间。"""
    while start < end and not body[start].strip():
        start += 1
    while end > start and not body[end - 1].strip():
        end -= 1
    return start, end


def build(body: list[str]) -> list[tuple[int, int]]:
    """块的行区间：边界优先落在节边界，凑到 400 字或再加会超 600 就切。"""
    blocks: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    n = 0

    for _, s, e in split_sections(body):
        s, e = trim(body, s, e)
        if s >= e:
            continue
        size = span_chars(body, s, e)

        if cur and (n + size > MAX_CHARS or n >= TARGET_CHARS):
            blocks.append(cur)
            cur, n = None, 0

        if cur is None:
            cur, n = (s, e), size
        else:
            cur, n = (cur[0], e), n + size

    if cur:
        blocks.append(cur)

    # 兜底：单节自身超过容忍上限时按行边界硬切
    out: list[tuple[int, int]] = []
    for s, e in blocks:
        if span_chars(body, s, e) <= HARD_MAX:
            out.append((s, e))
            continue
        a = s
        while a < e:
            b = a + 1
            while b < e and span_chars(body, a, b + 1) <= MAX_CHARS:
                b += 1
            out.append((a, b))
            a = b
    return out


def merge_short(body: list[str], blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """不足 150 字的块并入前一块（合并后不超过上限）。"""
    out: list[tuple[int, int]] = []
    for s, e in blocks:
        if out and span_chars(body, s, e) < MIN_CHARS:
            ps, _ = out[-1]
            if span_chars(body, ps, e) <= MAX_CHARS:
                out[-1] = (ps, e)
                continue
        out.append((s, e))
    return out


def sections_in(body: list[str], start: int, end: int) -> list[str]:
    """块内出现的节名；块内无节标题时回溯到前面最近的节。"""
    names = [
        body[i].strip()[len(SECTION_PREFIX) :].strip()
        for i in range(start, end)
        if body[i].strip().startswith(SECTION_PREFIX)
    ]
    if names:
        return names
    for i in range(start - 1, -1, -1):  # 兜底切分的中段：回溯到前面最近的节
        s = body[i].strip()
        if s.startswith(SECTION_PREFIX):
            return [s[len(SECTION_PREFIX) :].strip()]
    return [""]


def make_chunks(
    doc_id: str,
    meta: dict[str, str],
    body: list[str],
    pages: list[int],
    line_nums: list[int],
    md_sha: str,
) -> list[dict]:
    """把一份文档的正文切成块记录。

    Args:
        doc_id: 文档编号，作为 chunk_id 前缀。
        meta: front matter 键值。
        body: 剔除页标记后的正文行。
        pages: 每行所属页码，与 body 一一对应。
        line_nums: 每行在 md 中的绝对行号（1-based），与 body 一一对应。
        md_sha: 源 md 文本的 sha256。

    Returns:
        块记录列表，首个节名进 section，其余进 section_span。
    """
    chunks: list[dict] = []
    for idx, (s, e) in enumerate(merge_short(body, build(body)), 1):
        names = sections_in(body, s, e)
        text = "\n".join(body[s:e])
        chunks.append(
            {
                "chunk_id": f"{doc_id}#{idx:03d}",
                "doc_id": doc_id,
                "doc_title": meta.get("doc_title", ""),
                "status": meta.get("status", ""),
                "version": meta.get("version", ""),
                "effective_date": meta.get("effective_date", ""),
                "expire_date": meta.get("expire_date", ""),
                "family": meta.get("family", ""),
                "role": meta.get("role", ""),
                "section": names[0],
                "section_span": names[1:],
                "text": text,
                "char_len": len(text),
                "page_start": pages[s] if s < len(pages) else 1,
                "line_start": line_nums[s],
                "line_end": line_nums[e - 1],
                "source_md_sha256": md_sha,
            }
        )
    return chunks


DUP_OVERLAP = 0.90  # 8-gram 重叠率 ≥ 此值判为近重复
TEMPLATE_DOCS = 5  # 同组跨越 ≥ 此数量的文档，判为模板段

# 参与配对的 8-gram 频次上限：出现在超过此数量块里的 gram 不计入共享分子。
# **这是经 450 题标定的检索参数，不是性能优化，不要当 bug 删掉。**
# 去掉它会让近重复判据回到「语义正确」的真实 ≥90% 相似，但降权效果反而变差：
# 只共享高频模板 gram 的块被纳入降权后，其中一些正是正确答案（模板化语料里
# 正确块本身就长得像模板），被压出 top-5。实测扫描（λ=0.7，同一批候选表）：
#   上限 40 → 降权 87 块 / recall 0.8260
#   上限 60 → 降权 310 块 / recall 0.8328  ← 最优
#   上限 80/100/150/250/无 → 降权 320 块 / recall 0.8298（≥80 即饱和）
# 即「语义正确的近重复判据」与「最优降权判据」不重合。详见
# data/eval/reports/dup_cap_scan.md（可用 python -m evals.dup_cap_scan 重跑）。
DUP_GRAM_FREQ_CAP = 60


def mark_duplicates(chunks: list[dict], cap: int | None = DUP_GRAM_FREQ_CAP) -> dict:
    """跨文档近重复检测，给块打 dup_group 与 is_template。

    注意判据是**标定过的**：共享 gram 计数受 `cap` 限制，因此这里的「近重复」
    不等于真实 ≥90% 相似，而是为降权效果调过的口径。`cap=None` 表示不限频次
    （即语义正确的判据），仅供对照实验，**不要用于生产**。

    Args:
        chunks: 块列表，原地写入 dup_group 与 is_template。
        cap: 参与配对的 gram 频次上限；默认用标定值。

    Returns:
        分组统计 {pairs, groups, blocks, templates}。
    """
    texts = [re.sub(r"\s+", "", c["text"]) for c in chunks]
    index: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        for g in {t[j : j + 8] for j in range(len(t) - 7)}:
            index.setdefault(g, []).append(i)

    pair: dict[tuple[int, int], int] = {}
    for ids in index.values():
        if len(ids) <= 1:
            continue
        if cap is not None and len(ids) > cap:
            continue
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                key = (ids[a], ids[b])
                pair[key] = pair.get(key, 0) + 1

    parent = list(range(len(chunks)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for (a, b), n in pair.items():
        denom = max(1, min(len(texts[a]), len(texts[b])) - 7)
        if n / denom >= DUP_OVERLAP:
            union(a, b)

    groups: dict[int, list[int]] = {}
    for i in range(len(chunks)):
        groups.setdefault(find(i), []).append(i)

    stats = {"pairs": 0, "groups": 0, "blocks": 0, "templates": 0}
    gid = 0
    for members in groups.values():
        if len(members) < 2:
            chunks[members[0]]["dup_group"] = ""
            chunks[members[0]]["is_template"] = False
            continue
        gid += 1
        name = f"D{gid:02d}"
        docs = {chunks[i]["doc_id"] for i in members}
        is_tpl = len(docs) >= TEMPLATE_DOCS
        for i in members:
            chunks[i]["dup_group"] = name
            chunks[i]["is_template"] = is_tpl
        stats["groups"] += 1
        stats["blocks"] += len(members)
        stats["templates"] += len(members) if is_tpl else 0
    stats["pairs"] = sum(
        1
        for (a, b), n in pair.items()
        if n / max(1, min(len(texts[a]), len(texts[b])) - 7) >= DUP_OVERLAP
    )
    return stats


def main() -> int:
    """CLI 入口：切分全部 md，写 chunks.jsonl 与报告，返回退出码。"""
    files = sorted(C.MD_DIR.glob("*.md"), key=lambda p: int(p.name.split("_")[0][1:]))
    if not files:
        print("没有 md 文件，先跑 src.ingestion.loaders")
        return 2

    all_chunks: list[dict] = []
    baselines: dict[str, str] = {}
    per_doc: dict[str, int] = {}

    for f in files:
        raw = f.read_text(encoding="utf-8")
        meta, body, pages, line_nums = read_md(f)
        doc_id = meta.get("doc_id", f.stem[:4])
        md_sha = sha256_text(raw)
        baselines[doc_id] = "\n".join(body)

        chunks = make_chunks(doc_id, meta, body, pages, line_nums, md_sha)
        per_doc[doc_id] = len(chunks)
        all_chunks.extend(chunks)

    dup_stats = mark_duplicates(all_chunks)

    header = {
        "_type": "meta",
        # 刻意不写 built_at：时间戳会让每次重跑产生不同字节，chunks.jsonl 的
        # sha256 随之改变，索引就会误判需要重建，而内容其实一字未变。
        # 构建时间放到 chunks_report.md——报告是给人看的，不需要确定性。
        "n_docs": len(files),
        "n_chunks": len(all_chunks),
        "md_manifest_sha256": md_manifest_digest(),
        "params": {
            "target": TARGET_CHARS,
            "max": MAX_CHARS,
            "hard_max": HARD_MAX,
            "min": MIN_CHARS,
            "boundary": "section",
        },
        "chunker_version": "v1",
    }
    built_at = datetime.now().isoformat(timespec="seconds")

    C.CHUNKS.parent.mkdir(parents=True, exist_ok=True)
    with C.CHUNKS.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(header, ensure_ascii=False) + "\n")
        for ch in all_chunks:
            fh.write(json.dumps(ch, ensure_ascii=False) + "\n")

    # ---------------- 断言 ----------------
    sizes = [c["char_len"] for c in all_chunks]
    substr_ok = sum(1 for c in all_chunks if c["text"] in baselines[c["doc_id"]])
    first_of_doc: dict[str, str] = {}
    for c in all_chunks:
        first_of_doc.setdefault(c["doc_id"], c["chunk_id"])
    non_heading = [c for c in all_chunks if not c["text"].startswith(SECTION_PREFIX)]
    first_blocks = [c for c in non_heading if first_of_doc[c["doc_id"]] == c["chunk_id"]]
    continuation = [c for c in non_heading if first_of_doc[c["doc_id"]] != c["chunk_id"]]
    ids = [c["chunk_id"] for c in all_chunks]

    checks = [
        ("C1 块数 450–550", 450 <= len(all_chunks) <= 550, str(len(all_chunks))),
        ("C2 块文本为 md 子串", substr_ok == len(all_chunks), f"{substr_ok}/{len(all_chunks)}"),
        (
            "C3 中位 400–600",
            400 <= statistics.median(sizes) <= 600,
            f"{statistics.median(sizes):.0f}",
        ),
        ("C3b 最大 ≤630", max(sizes) <= HARD_MAX, str(max(sizes))),
        (
            "C3c <150 的块 ≤5",
            sum(1 for s in sizes if s < MIN_CHARS) <= 5,
            str(sum(1 for s in sizes if s < MIN_CHARS)),
        ),
        (
            "C4 非 ## 开头者仅首块或硬切续块",
            len(continuation) <= 3,
            f"{len(all_chunks) - len(non_heading)} 以 ## 开头，{len(first_blocks)} 为首块(含前言)，"
            f"{len(continuation)} 为硬切续块",
        ),
        ("C5 chunk_id 唯一", len(set(ids)) == len(ids), str(len(set(ids)))),
        ("C6 每块都有 section", all(c["section"] for c in all_chunks), "ok"),
        ("C7 均带 source_md_sha256", all(c.get("source_md_sha256") for c in all_chunks), "ok"),
        (
            "C8 每份 md 至少 1 块",
            all(v > 0 for v in per_doc.values()),
            f"最少 {min(per_doc.values())}",
        ),
        ("C9 无跨文档块", all(c["doc_id"] in baselines for c in all_chunks), "ok"),
        (
            "C10 近重复已标注",
            all("dup_group" in c for c in all_chunks),
            f"{dup_stats['groups']} 组 / {dup_stats['blocks']} 块 / "
            f"其中模板段 {dup_stats['templates']} 块",
        ),
    ]

    ok = all(x[1] for x in checks)
    L = [
        "# 切分报告",
        "",
        f"- 构建时间：{built_at}（仅记录，不写入 chunks.jsonl）",
        f"- 输入 md：{len(files)} 个",
        f"- 产出块：{len(all_chunks)}",
        f"- 参数：目标 {TARGET_CHARS} / 上限 {MAX_CHARS} / 短块 {MIN_CHARS} / 边界对齐节",
        "",
        "## 断言",
        "",
        "| 断言 | 结果 | 实测 |",
        "|---|---|---|",
    ]
    L += [f"| {n} | {'✅' if p else '❌'} | {d} |" for n, p, d in checks]
    L += [
        "",
        "## 块大小",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 中位 | {statistics.median(sizes):.0f} |",
        f"| 平均 | {statistics.mean(sizes):.0f} |",
        f"| 最小 / 最大 | {min(sizes)} / {max(sizes)} |",
        f"| p90 | {sorted(sizes)[int(len(sizes) * 0.9)]} |",
        "",
        "## 单块节数",
        "",
    ]
    one = sum(1 for c in all_chunks if not c["section_span"])
    L += [
        f"- 单节块：{one}（{one / len(all_chunks):.0%}）",
        f"- 跨节块：{len(all_chunks) - one}（{(len(all_chunks) - one) / len(all_chunks):.0%}）",
        "",
        "## 近重复与模板段（跨文档）",
        "",
        f"- ≥{DUP_OVERLAP:.0%} 重叠的块对：**{dup_stats['pairs']}**",
        f"- 重复组：**{dup_stats['groups']}**，涉及块 **{dup_stats['blocks']}**"
        f"（{dup_stats['blocks'] / len(all_chunks):.0%}）",
        f"- 其中判定为模板段（跨 ≥{TEMPLATE_DOCS} 份文档）：**{dup_stats['templates']}** 块",
        "",
        "> 这些块在检索时会造成 top-k 被同一模板占满，需在排序层降权或去重。",
        "",
    ]
    C.CHUNKS_REPORT.write_text("\n".join(L), encoding="utf-8")

    C.TMP.mkdir(parents=True, exist_ok=True)
    P = ["# 前 20 块预览", ""]
    for c in all_chunks[:20]:
        P += [
            f"## {c['chunk_id']} · {c['doc_title']}",
            "",
            f"{c['char_len']} 字 · 第 {c['page_start']} 页起 · 节："
            f"{' / '.join([c['section'], *c['section_span']])}",
            "",
            "```",
            c["text"],
            "```",
            "",
        ]
    C.CHUNKS_PREVIEW.write_text("\n".join(P), encoding="utf-8")

    for n, p, d in checks:
        print(f"{'PASS' if p else 'FAIL'}  {n}  {d}")
    print(f"\n报告：{C.CHUNKS_REPORT}\n预览：{C.CHUNKS_PREVIEW}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
