"""按节切块：`documents/*.md` → `chunks.jsonl`，并做跨文档近重复标注。

切分流水线：
1. 以 `## ` 二级标题为基本单元顺序装箱，允许短节合并跨节（其余节名记入 `section_span`）；
2. 累计超 `MAX_CHARS` 或已达 `TARGET_CHARS` 时封块；
3. 仍超 `HARD_MAX` 的块按行硬切（单行自身超限直接报错，不静默截断）；
4. 短于 `MIN_CHARS` 的碎块在不超 `MAX_CHARS` 时向前合并。

切分后以 8-gram 倒排 + 并查集标注 `dup_group` / `is_template`，供排序层降权或限量。
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

from src.infra import settings as C
from src.ingestion.contract import (
    ChunkRecord,
    doc_sort_key,
    md_manifest_digest,
    sha256_text,
    validate_chunks,
)

# 块长阈值：TARGET 为封块目标，MAX 为装箱上限，HARD_MAX（留 30 字缓冲避免单节微超即拆）
# 为硬切天花板，低于 MIN 视为碎块向前合并。
TARGET_CHARS = 400
MAX_CHARS = 600
HARD_MAX = 630
MIN_CHARS = 150
# 仅认 `## ` 为节边界：一级为文档名，三级以下为条目细分。
SECTION_PREFIX = "## "
# loaders 写入的页码标记，用于回溯块起始页码。
PAGE_RE = re.compile(r"^<!-- page:(\d+) -->$")


def read_md(path: Path) -> tuple[dict[str, str], list[str], list[int], list[int]]:
    """解析 Markdown 的 front matter 与正文，并记录每行对应的页码和原始行号。

    `<!-- page:N -->` 标记行不进入正文，仅更新当前页码供后续行继承。

    Args:
        path: 已清洗的 Markdown 路径（首行须为 `---`）。

    Returns:
        `(meta, body, pages, line_nums)`：`pages` 与 `line_nums` 与 `body` 等长。

    Raises:
        ValueError: 缺少或未闭合 front matter。
    """
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path.name}: 缺少 front matter")

    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), -1)
    if end < 0:
        raise ValueError(f"{path.name}: front matter 未闭合")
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
    """将正文划分为 `(节名, 起始行, 结束行)` 左闭右开区间。

    首个 `## ` 前的前言并入第一节；全文无 `## ` 时返回覆盖全文的空名区间。

    Args:
        body: 正文行列表。

    Returns:
        节区间列表（节名不含 `## ` 前缀）。
    """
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
    r"""返回 `body[start:end]` 用换行拼接后的字符数，与 `char_len` 计算口径一致。

    Args:
        body: 正文行列表。
        start: 起始行下标（含）。
        end: 结束行下标（不含）。

    Returns:
        区间字符数。
    """
    return len("\n".join(body[start:end]))


def trim(body: list[str], start: int, end: int) -> tuple[int, int]:
    """裁剪区间首尾的空白行；全为空白时返回 `start >= end`。

    Args:
        body: 正文行列表。
        start: 起始行下标（含）。
        end: 结束行下标（不含）。

    Returns:
        裁剪后的 `(start, end)`。
    """
    while start < end and not body[start].strip():
        start += 1
    while end > start and not body[end - 1].strip():
        end -= 1
    return start, end


def build(body: list[str]) -> list[tuple[int, int]]:
    """按节贪心装箱生成块行区间，超 `HARD_MAX` 时按行硬切。

    Args:
        body: 正文行列表。

    Returns:
        有序的左闭右开行区间列表。

    Raises:
        ValueError: 单行自身超过 `HARD_MAX`（拒绝静默截断以保正文完整）。
    """
    blocks: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    n = 0

    for _, s, e in split_sections(body):
        s, e = trim(body, s, e)
        if s >= e:
            continue
        size = span_chars(body, s, e)

        # 达到 TARGET_CHARS 即封块，兼顾上下文完整度与语义聚焦。
        if cur and (n + size > MAX_CHARS or n >= TARGET_CHARS):
            blocks.append(cur)
            cur, n = None, 0

        if cur is None:
            cur, n = (s, e), size
        else:
            cur, n = (cur[0], e), n + size

    if cur:
        blocks.append(cur)

    out: list[tuple[int, int]] = []
    for s, e in blocks:
        if span_chars(body, s, e) <= HARD_MAX:
            out.append((s, e))
            continue
        a = s
        while a < e:
            if span_chars(body, a, a + 1) > HARD_MAX:
                raise ValueError(f"正文第 {a} 行超过 {HARD_MAX} 字，无法按行硬切")
            b = a + 1
            # 硬切续块按 MAX_CHARS 收口，保持与普通块一致的块长分布。
            while b < e and span_chars(body, a, b + 1) <= MAX_CHARS:
                b += 1
            out.append((a, b))
            a = b
    return out


def merge_short(body: list[str], blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """将短于 `MIN_CHARS` 的块向前并入前一块（仅当合并后 ≤ `MAX_CHARS`）。

    Args:
        body: 正文行列表。
        blocks: `build` 产出的行区间列表。

    Returns:
        合并后的行区间列表；合并会越界的碎块原样保留（由 C3c 断言监控）。
    """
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
    """提取区间覆盖的节名列表；块内无标题（硬切续块）时向上继承最近的 `## ` 节名。

    Args:
        body: 正文行列表。
        start: 起始行下标（含）。
        end: 结束行下标（不含）。

    Returns:
        至少含一个元素的节名列表；全文无节时返回 `[""]`。
    """
    names = [
        body[i].strip()[len(SECTION_PREFIX) :].strip()
        for i in range(start, end)
        if body[i].strip().startswith(SECTION_PREFIX)
    ]
    if names:
        return names
    for i in range(start - 1, -1, -1):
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
) -> list[ChunkRecord]:
    """将单份 Markdown 切分并组装为符合 `ChunkRecord` 契约的块列表。

    Args:
        doc_id: 文档编号，用作 `chunk_id` 前缀（形如 `A01#001`）。
        meta: front matter 元数据字典。
        body: 去除 front matter 与页码标记后的正文行。
        pages: 与 `body` 等长的页码列表。
        line_nums: 与 `body` 等长的原始文件行号。
        md_sha: 源 Markdown 全文 SHA-256。

    Returns:
        按正文顺序排列的 `ChunkRecord` 列表。
    """
    chunks: list[ChunkRecord] = []
    for idx, (s, e) in enumerate(merge_short(body, build(body)), 1):
        # 主节与跨节分存，确保 section 可用于精确等值过滤。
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
                # 兜底第 1 页而非 0，保持下游页码一律 1-based。
                "page_start": pages[s] if s < len(pages) else 1,
                "line_start": line_nums[s],
                "line_end": line_nums[e - 1],
                "source_md_sha256": md_sha,
                "dup_group": "",
                "is_template": False,
            }
        )
    return chunks


# 8-gram 重叠率阈值（0.90 吸收少量改号/错别字差异）。
DUP_OVERLAP = 0.90
# 同一重复组至少横跨 5 份文档才标为模板段（区分于少数版本迭代）。
TEMPLATE_DOCS = 5
# 单 gram 命中块数上限，过滤高频通用短语并防止配对退化为 O(n²)。
DUP_GRAM_FREQ_CAP = 60


def mark_duplicates(
    chunks: list[ChunkRecord], cap: int | None = DUP_GRAM_FREQ_CAP
) -> dict[str, int]:
    """以 8-gram 倒排 + 并查集做跨文档近重复聚类，原地写入 `dup_group` 与 `is_template`。

    Args:
        chunks: 块记录列表（原地修改）。
        cap: 单 gram 频次上限；传 `None` 关闭频次过滤。

    Returns:
        含 `pairs`、`groups`、`blocks`、`templates` 的统计字典。
    """
    # 去空白后再切 8-gram，消除 PDF 折行与空格差异。
    texts = [re.sub(r"\s+", "", c["text"]) for c in chunks]
    index: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        # 块内 gram 去重，防止长块自我重复抬高重叠率。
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

    pairs = 0
    for (a, b), n in pair.items():
        # 以较短块的总 gram 数为分母（单向覆盖率），可识别包含型重复。
        denom = max(1, min(len(texts[a]), len(texts[b])) - 7)
        if n / denom >= DUP_OVERLAP:
            pairs += 1
            union(a, b)

    groups: dict[int, list[int]] = {}
    for i in range(len(chunks)):
        groups.setdefault(find(i), []).append(i)

    stats = {"pairs": pairs, "groups": 0, "blocks": 0, "templates": 0}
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
    return stats


def main() -> int:
    """CLI 入口：切块 → 近重复标注 → C1–C10 断言（全过才写 `chunks.jsonl` 与报告）。

    Returns:
        0 表示全部通过并已落盘；1 表示断言失败（未落盘）；2 表示找不到输入 md。
    """
    files = sorted(C.MD_DIR.glob("*.md"), key=doc_sort_key)
    if not files:
        print("没有 md 文件，先跑 src.ingestion.loaders")
        return 2

    all_chunks: list[ChunkRecord] = []
    baselines: dict[str, str] = {}
    per_doc: dict[str, int] = {}

    for f in files:
        raw = f.read_text(encoding="utf-8")
        meta, body, pages, line_nums = read_md(f)
        doc_id = meta.get("doc_id") or f.stem.split("_", 1)[0]
        md_sha = sha256_text(raw)
        baselines[doc_id] = "\n".join(body)

        chunks = make_chunks(doc_id, meta, body, pages, line_nums, md_sha)
        per_doc[doc_id] = len(chunks)
        all_chunks.extend(chunks)

    dup_stats = mark_duplicates(all_chunks)

    header = {
        "_type": "meta",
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
    # 构建时间仅记入报告而不写入 chunks.jsonl，避免指纹因时间戳漂移。
    built_at = datetime.now().isoformat(timespec="seconds")

    sizes = [c["char_len"] for c in all_chunks]
    median_size = statistics.median(sizes) if sizes else 0
    max_size = max(sizes, default=0)
    substr_ok = sum(1 for c in all_chunks if c["text"] in baselines[c["doc_id"]])
    first_of_doc: dict[str, str] = {}
    for c in all_chunks:
        first_of_doc.setdefault(c["doc_id"], c["chunk_id"])
    non_heading = [c for c in all_chunks if not c["text"].startswith(SECTION_PREFIX)]
    first_blocks = [c for c in non_heading if first_of_doc[c["doc_id"]] == c["chunk_id"]]
    continuation = [c for c in non_heading if first_of_doc[c["doc_id"]] != c["chunk_id"]]
    ids = [c["chunk_id"] for c in all_chunks]

    # 断言区间按当前 100 份语料标定；语料规模变动时须同步重设。
    checks = [
        ("C1 块数 450–550", 450 <= len(all_chunks) <= 550, str(len(all_chunks))),
        ("C2 块文本为 md 子串", substr_ok == len(all_chunks), f"{substr_ok}/{len(all_chunks)}"),
        (
            "C3 中位 400–600",
            bool(sizes) and 400 <= median_size <= 600,
            f"{median_size:.0f}",
        ),
        ("C3b 最大 ≤630", bool(sizes) and max_size <= HARD_MAX, str(max_size)),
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
        ("C9 块 doc_id 均来自输入文档", all(c["doc_id"] in baselines for c in all_chunks), "ok"),
        (
            "C10 近重复统计一致",
            dup_stats["blocks"] == sum(1 for c in all_chunks if c["dup_group"])
            and dup_stats["templates"] == sum(1 for c in all_chunks if c["is_template"]),
            f"{dup_stats['groups']} 组 / {dup_stats['blocks']} 块 / "
            f"其中模板段 {dup_stats['templates']} 块",
        ),
    ]

    ok = all(x[1] for x in checks)
    if not ok:
        for n, p, d in checks:
            print(f"{'PASS' if p else 'FAIL'}  {n}  {d}")
        print("\n断言失败，未写入 chunks.jsonl")
        return 1

    validate_chunks(header, all_chunks)

    C.CHUNKS.parent.mkdir(parents=True, exist_ok=True)
    with C.CHUNKS.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(header, ensure_ascii=False) + "\n")
        for ch in all_chunks:
            fh.write(json.dumps(ch, ensure_ascii=False) + "\n")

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
        f"- 近重复块对（8-gram 重叠 ≥{DUP_OVERLAP:.0%}，已受频次上限 "
        f"{DUP_GRAM_FREQ_CAP} 约束）：**{dup_stats['pairs']}**",
        f"- 重复组：**{dup_stats['groups']}**，涉及块 **{dup_stats['blocks']}**"
        f"（{dup_stats['blocks'] / len(all_chunks):.0%}）",
        f"- 其中判定为模板段（跨 ≥{TEMPLATE_DOCS} 份文档）：**{dup_stats['templates']}** 块",
        "",
        "> 这些块在检索时会造成 top-k 被同一模板占满，需在排序层降权或去重。",
        "",
    ]
    C.CHUNKS_REPORT.parent.mkdir(parents=True, exist_ok=True)
    C.CHUNKS_REPORT.write_text("\n".join(L), encoding="utf-8", newline="\n")

    C.CHUNKS_PREVIEW.parent.mkdir(parents=True, exist_ok=True)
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
    C.CHUNKS_PREVIEW.write_text("\n".join(P), encoding="utf-8", newline="\n")

    for n, p, d in checks:
        print(f"{'PASS' if p else 'FAIL'}  {n}  {d}")
    print(f"\n报告：{C.CHUNKS_REPORT}\n预览：{C.CHUNKS_PREVIEW}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
