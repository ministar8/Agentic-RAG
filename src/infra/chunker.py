"""在线与离线共用的纯 Markdown 按节切块核心（零外部依赖）。

供离线入库（`src.ingestion.chunking`）与在线知识库热更新（`src.services.knowledge`）
共用同一套节边界、块长阈值与硬切逻辑，避免双份实现口径漂移：
- 离线入库：`build_blocks(body, merge_sections=True)` + `merge_short(body, blocks)`，
  单行超 `HARD_MAX` 直接报错，保证 PDF 清洗溯源严格一致；
- 在线上传：`wrap_long_lines(body)` + `build_blocks(body, merge_sections=False)`，
  超长无换行段落自动按固定窗口折行，短节保持独立以便即时检索。
"""

from __future__ import annotations

# 块长阈值：TARGET 为封块目标，MAX 为装箱上限，HARD_MAX（留 30 字缓冲避免单节微超即拆）
# 为硬切天花板，低于 MIN 视为碎块向前合并。
TARGET_CHARS = 400
MAX_CHARS = 600
HARD_MAX = 630
MIN_CHARS = 150

# 仅认 `## ` 为节边界：一级为文档名，三级以下为条目细分。
SECTION_PREFIX = "## "


def split_sections(body: list[str]) -> list[tuple[str, int, int]]:
    """将正文划分为 `(节名, 起始行, 结束行)` 左闭右开区间。

    首个 `## ` 前的前言并入第一节；全文无 `## ` 时返回覆盖全文的空名区间。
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
    r"""返回 `body[start:end]` 用换行拼接后的字符数，与 `char_len` 计算口径一致。"""
    return len("\n".join(body[start:end]))


def trim(body: list[str], start: int, end: int) -> tuple[int, int]:
    """裁剪区间首尾的空白行；全为空白时返回 `start >= end`。"""
    while start < end and not body[start].strip():
        start += 1
    while end > start and not body[end - 1].strip():
        end -= 1
    return start, end


def wrap_long_lines(body: list[str], *, max_chars: int = MAX_CHARS) -> list[str]:
    """将超过 `max_chars` 的无换行单行按固定窗口折行，供在线文本上传安全切块。"""
    step = max(200, max_chars)
    wrapped: list[str] = []
    for line in body:
        if len(line) <= max_chars:
            wrapped.append(line)
            continue
        for start in range(0, len(line), step):
            wrapped.append(line[start : start + step])
    return wrapped


def build_blocks(body: list[str], *, merge_sections: bool = True) -> list[tuple[int, int]]:
    """按 `## ` 节切分并生成块行区间，超 `HARD_MAX` 时按行硬切。

    Args:
        body: 正文行列表。
        merge_sections: 为 True 时按 `TARGET_CHARS`/`MAX_CHARS` 贪心跨节装箱（离线默认）；
            为 False 时保留每个非空节独立成块，仅对超 `HARD_MAX` 的长节按行切分。

    Returns:
        有序的左闭右开行区间列表。

    Raises:
        ValueError: 单行自身超过 `HARD_MAX`（拒绝静默截断以保正文完整）。
    """
    blocks: list[tuple[int, int]] = []
    if merge_sections:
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
    else:
        for _, s, e in split_sections(body):
            s, e = trim(body, s, e)
            if s < e:
                blocks.append((s, e))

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
            while b < e and span_chars(body, a, b + 1) <= MAX_CHARS:
                b += 1
            out.append((a, b))
            a = b
    return out


def merge_short(body: list[str], blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """将短于 `MIN_CHARS` 的块向前并入前一块（仅当合并后 ≤ `MAX_CHARS`）。"""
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
    """提取区间覆盖的节名列表；块内无标题（硬切续块）时向上继承最近的 `## ` 节名。"""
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
