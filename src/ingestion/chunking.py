"""按节切块：`documents/*.md` → `chunks.jsonl`，并做跨文档近重复标注。

切分顺序即优先级：

1. 以 `## ` 二级标题为最小边界，按节顺序装箱：节是不可再分的最小单位，但短节会与相邻
   节合成一块，因此块可以跨节，跨到的其余节名记在 `section_span`；
2. 装满即切：累计超过 `MAX_CHARS`、或已达 `TARGET_CHARS` 就另起一块；
3. 仍超 `HARD_MAX` 的块按行硬切，单行自身超限则直接报错，不做静默截断；
4. 短于 `MIN_CHARS` 的碎块向前合并（受 `MAX_CHARS` 约束），减少无信息量的残块。

切完再检测近重复，把模板段打上 `dup_group`/`is_template`，供排序层降权或组内限量。
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

from src.infra import settings as C
from src.ingestion.contract import ChunkRecord, doc_sort_key, md_manifest_digest, sha256_text

# 块长三档：TARGET 是理想值，MAX 是装载边界（超过就另起块），HARD_MAX 是绝对天花板
# （超过才按行硬切），MIN 以下视为碎块、向前合并。
TARGET_CHARS = 400
MAX_CHARS = 600
# HARD_MAX 只比 MAX_CHARS 高 30：单节自身略超 600 时（601–630 这一段），硬切会把一个
# 完整节拆成两块更碎的，得不偿失；超过 630 才值得切。
HARD_MAX = 630
MIN_CHARS = 150
# 只认 `## ` 二级标题为节边界：一级标题是文档名，三级以下常是条目内部细分，
# 切到那一层会把一条制度拆成互不相关的小块。
SECTION_PREFIX = "## "
# 页码标记由 loaders 写在正文里，形如 `<!-- page:3 -->`，切块后用于回溯起始页码。
PAGE_RE = re.compile(r"^<!-- page:(\d+) -->$")


def read_md(path: Path) -> tuple[dict[str, str], list[str], list[int], list[int]]:
    """拆开 front matter 与正文，并给每行记上所属页码与原始行号。

    页码标记行本身不进正文，只更新「当前页码」；因此正文行永远携带它之前最近的
    `page:N`，切块时据此回填 `page_start`，不必回头再读 PDF。

    Args:
        path: 已清洗过的 md 路径，首行必须是 `---`。

    Returns:
        `(meta, body, pages, line_nums)`：`meta` 是 front matter 键值对（值已去掉外层
        引号），`body` 是剔除 front matter 与页码标记后的正文行，`pages`/`line_nums`
        与 `body` 等长，分别是对应页码与原始文件行号。

    Raises:
        ValueError: 缺少 front matter，或 front matter 未闭合。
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
    """把正文切成 `(节名, 起始行, 结束行)` 区间，行号左闭右开。

    首个 `## ` 之前的正文（通常是文档标题区或前言）不单独成块：它会被并入第一个有名字
    的节，避免开头冒出一个无名小块、`section` 字段为空。整篇没有节时返回一个覆盖全文
    的空名区间，让后续装箱仍有边界可用。

    Args:
        body: 正文行列表，行号即列表下标。

    Returns:
        节区间列表；节名不含 `## ` 前缀，首节的起始行可能为 0（含前言）。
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
    r"""返回区间内正文的字符数（含行间换行符）。

    与 `make_chunks` 里 `len("\n".join(...))` 的口径一致：换行符计入长度，否则装载
    判断与 `char_len` 会各算各的，块大小断言永远差几个字对不上。

    Args:
        body: 正文行列表。
        start: 起始行下标（含）。
        end: 结束行下标（不含）；`end <= start` 时结果按空区间处理。

    Returns:
        该区间的字符数，不会为负。
    """
    return len("\n".join(body[start:end]))


def trim(body: list[str], start: int, end: int) -> tuple[int, int]:
    """削掉区间首尾的空白行，只挪边界、不动内容。

    Args:
        body: 正文行列表。
        start: 起始行下标（含）。
        end: 结束行下标（不含）。

    Returns:
        `(start, end)`：首尾空白行被剔除后的区间；全为空白时返回 `start >= end`，
        由调用方按空块跳过。
    """
    while start < end and not body[start].strip():
        start += 1
    while end > start and not body[end - 1].strip():
        end -= 1
    return start, end


def build(body: list[str]) -> list[tuple[int, int]]:
    """按节装箱得到块的行区间，必要时按行硬切。

    两遍处理：先按节贪心累加，超 `MAX_CHARS` 或已达 `TARGET_CHARS` 就封块；再把仍超过
    `HARD_MAX` 的块按行重切。

    Args:
        body: 正文行列表。

    Returns:
        行区间列表，顺序即块的顺序，区间左闭右开。

    Raises:
        ValueError: 单行正文自身超过 `HARD_MAX`——硬切无法把一行再拆，这里选择报错而非
            截断，否则会静默丢字，C2 的「块文本是 md 子串」断言也就失去意义。
    """
    blocks: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    n = 0

    for _, s, e in split_sections(body):
        s, e = trim(body, s, e)
        if s >= e:
            continue
        size = span_chars(body, s, e)

        # 已达目标值就封块，不等装到上限：块越贴近上限，命中后能提供的上下文越杂，
        # 400 字左右的块在「够回答」与「够聚焦」之间更平衡。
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
            # 续块按 MAX_CHARS 收口而不是贴着 HARD_MAX：这样续块与普通块共用一套容量
            # 口径，块长分布不会被少数硬切块拉出第二峰。
            while b < e and span_chars(body, a, b + 1) <= MAX_CHARS:
                b += 1
            out.append((a, b))
            a = b
    return out


def merge_short(body: list[str], blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """把短于 `MIN_CHARS` 的块并入前一块，合并后不得超过 `MAX_CHARS`。

    只向前合并不向后：向后合并会把下一节的引言拖进本节，跨节之后 `section` 字段
    只能记第一节，溯源反而更含糊。

    Args:
        body: 正文行列表。
        blocks: `build` 产出的行区间。

    Returns:
        合并后的行区间列表。合并会越界的碎块原样保留，交给 main 的 C3c 断言统计
        （容忍 ≤5 块），不在这里为了凑数强行联合。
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
    """返回区块覆盖到的节名，首个为主节，其余为跨节部分。

    块内没有标题行时（硬切产生的续块），向上找最近的 `## ` 标题充数，保证 `section`
    既不为空、也不会随切分位置漂移。

    Args:
        body: 正文行列表。
        start: 块起始行下标（含）。
        end: 块结束行下标（不含）。

    Returns:
        至少一个元素的节名列表；全文无节的文档返回 `[""]`。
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
    """把一份 md 组装成块字典列表，字段口径与 `chunks.jsonl` 契约一致。

    Args:
        doc_id: 文档编号（如 `A01`），用作 `chunk_id` 前缀。
        meta: front matter 键值对；缺键时对应字段落空串而不是报错，因为业务字段的
            完整性由 loaders 的断言负责，这里只做搬运。
        body: 正文行列表，已去掉 front matter 与页码标记。
        pages: 与 `body` 等长的页码列表，供 `page_start` 取值。
        line_nums: 与 `body` 等长的原始文件行号，供 `line_start`/`line_end` 溯源。
        md_sha: 该 md 全文的 SHA-256，写进每块，用于判断块是否来自当前版本。

    Returns:
        块字典列表，顺序与正文顺序一致，`chunk_id` 形如 `A01#001`。
    """
    chunks: list[ChunkRecord] = []
    for idx, (s, e) in enumerate(merge_short(body, build(body)), 1):
        # 主节与跨节分开存：`section` 保持单值、可精确匹配，跨节名放 `section_span` 供
        # 展示时拼回路径；合成「甲 / 乙」这种复合值会让等值匹配与分组统计一起失配。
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
                # 整篇只剩 front matter 时 pages 为空，兜底第 1 页而非 0：页码在下游
                # 一律按 1 起算，出现 0 会让溯源逻辑多一个特例。
                "page_start": pages[s] if s < len(pages) else 1,
                "line_start": line_nums[s],
                "line_end": line_nums[e - 1],
                "source_md_sha256": md_sha,
                "dup_group": "",
                "is_template": False,
            }
        )
    return chunks


# 8-gram 重叠率达到 90% 才判为同一重复组：留一成余量吸收页码改号、错别字级差异；
# 低于这个比例的多是同主题的不同条款，归并会让排序层误伤有效召回。
DUP_OVERLAP = 0.90
# 模板段要求同一重复组横跨 >=5 份文档：只跨少数几份的多是同一制度的版本迭代，
# 那是语料本身的沿革，不应当作「模板」整体降权。
TEMPLATE_DOCS = 5


# 单个 8-gram 允许命中的块数上限：超过它的多是「本行制度」这类通用短语，
# 若参与配对，pair 计数会退化成 O(n²)，且算出来的重叠率全是噪声。
DUP_GRAM_FREQ_CAP = 60


def mark_duplicates(
    chunks: list[ChunkRecord], cap: int | None = DUP_GRAM_FREQ_CAP
) -> dict[str, int]:
    """跨文档近重复检测：8-gram 倒排 + 并查集，给块打 `dup_group`/`is_template`。

    先用倒排表找出共享 gram 的块对，重叠率达标就用并查集合并。合并是传递闭包：
    A 与 B 相似、B 与 C 相似时三块同组——模板段的常态正是这样逐级扩散，逐对判定会
    把它们拆成一堆两两重复的小组。

    Args:
        chunks: 块字典列表，原地写入 `dup_group`（空串表示不属于任何重复组）与
            `is_template`（是否模板段）。
        cap: 单个 gram 允许命中的块数上限，默认 `DUP_GRAM_FREQ_CAP`；传 `None` 关闭该
            过滤，全量配对在语料放大后会退化成平方复杂度。

    Returns:
        统计字典：`pairs`（达标块对数）、`groups`（重复组数）、`blocks`（涉及块数）、
        `templates`（判为模板段的块数），供 main 的 C10 断言核对。
    """
    # 先去空白再切 gram：PDF 转出的换行与空格位置不稳定，保留空白会让同一段模板文字
    # 算出不同 gram，重复也就检不出来。
    texts = [re.sub(r"\s+", "", c["text"]) for c in chunks]
    index: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        # 按块去重：同一块内反复出现的 gram 只记一次，否则长块靠自我重复就能刷高重叠率。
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
        # 分母是较短块的总 gram 数，重叠率即「较短块有多大比例被对方覆盖」：
        # 这样单向包含也能识别，不必要求两块双向对称。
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
    """CLI 入口：切块 → 近重复标注 → 断言 → 落盘 `chunks.jsonl` 与两份报告。

    断言全过才写盘：半份或超限的产物一旦落盘，下游只会看到「有个能读的文件」，
    错配就从显式失败变成静默问题。断言失败时只在终端打印明细后退出，产物与报告都不写。

    Returns:
        进程退出码：0 断言全过并已写盘；1 有断言失败（未写盘）；2 找不到输入 md。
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
        doc_id = meta.get("doc_id", f.stem[:4])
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
    # 构建时间只进报告、不进 jsonl：时间戳会让每次产物都不同，指纹就失去可比性。
    built_at = datetime.now().isoformat(timespec="seconds")

    sizes = [c["char_len"] for c in all_chunks]
    substr_ok = sum(1 for c in all_chunks if c["text"] in baselines[c["doc_id"]])
    first_of_doc: dict[str, str] = {}
    for c in all_chunks:
        first_of_doc.setdefault(c["doc_id"], c["chunk_id"])
    non_heading = [c for c in all_chunks if not c["text"].startswith(SECTION_PREFIX)]
    first_blocks = [c for c in non_heading if first_of_doc[c["doc_id"]] == c["chunk_id"]]
    continuation = [c for c in non_heading if first_of_doc[c["doc_id"]] != c["chunk_id"]]
    ids = [c["chunk_id"] for c in all_chunks]

    # 断言的数值区间按当前语料（100 份制度、约 500 块）标定，语料规模一变就要重设；
    # 否则断言会从「防线」退化成「过期的期望值」，通过了也不代表没问题。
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
    C.CHUNKS_REPORT.write_text("\n".join(L), encoding="utf-8", newline="\n")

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
    C.CHUNKS_PREVIEW.write_text("\n".join(P), encoding="utf-8", newline="\n")

    for n, p, d in checks:
        print(f"{'PASS' if p else 'FAIL'}  {n}  {d}")
    print(f"\n报告：{C.CHUNKS_REPORT}\n预览：{C.CHUNKS_PREVIEW}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
