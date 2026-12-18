r"""`AnswerDraft` 增量 JSON 流式解析器（纯 Python 状态机，零外部依赖）。

用于在不破坏 `render_answer()` 终态强校验的前提下，从模型流式吐出的
`AnswerDraft` JSON 片段（兼容工具调用与原生结构化正文）中增量提取每条 `claim.text` 与合法
`evidence_ranks`，将首字延迟（TTFT）从「等待完整 JSON 结束」压缩至
「首条结论的首个字符到达」。

核心保证：
1. 完整支持 JSON 转义（含跨分片截断的 `\\n` / `\\uXXXX`）；
2. 兼容 `text` 与 `evidence_ranks` 任意字段顺序；
3. 严格过滤布尔值与越界 rank（仅放行 `1 <= rank <= n_evidence`），
   绝不向前端提前输出越界引用编号；
4. 遇到非预期结构时静默停止流式发射，交由终态 `render_answer()` 兜底。
"""

from __future__ import annotations

import json
import re
from typing import Any

from langgraph.config import get_stream_writer

from .answer import _MODEL_CITE_RE, format_claim_prefix


def emit_stream_event(event: dict[str, Any]) -> None:
    """向 LangGraph `custom` 流通道推送进度或增量文本；非流式环境静默跳过。"""
    try:
        writer = get_stream_writer()
        writer(event)
    except Exception:
        return


_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}

_BRACKET_OPEN = frozenset({"[", "【"})
_BRACKET_CLOSE = frozenset({"]", "】"})
_CITE_CHAR_RE = re.compile(r"^[\d\s,，、\-~～]*$")
# 覆盖 _NOTE_PREFIX_RE 中最长前缀（如「**风险提示**：」共 9 字符）
_NOTE_PROBE_LIMIT = 10


class DraftStreamParser:
    """消费 `AnswerDraft` JSON 字符串片段，增量产出可安全展示的文本片段。"""

    def __init__(self, n_evidence: int) -> None:
        """初始化解析器，传入本轮有效证据总数以实时过滤越界引用编号。"""
        self._n_evidence = max(0, n_evidence)
        self._buf = ""
        self._pos = 0
        self._aborted = False

        # 外层定位状态：寻找 "claims" -> '[' -> 逐个 claim 对象 '{...}'
        self._state = "FIND_CLAIMS"
        self._claim_index = 0
        self._emitted_any = False

        # 当前 claim 内部状态
        self._claim_kind = "point"
        self._claim_heading = ""
        self._claim_started_output = False
        self._claim_text_done = False
        self._claim_ranks: list[int] | None = None
        self._claim_ranks_emitted = False
        self._claim_leading_ws = True
        self._note_probe_buf = ""

        # JSON 字符串增量解码缓冲（用于跨分片转义与方括号引用拦截）
        self._pending_cite = ""
        self._cur_key = ""
        self._str_acc: list[str] = []
        self._ranks_buf: list[str] = []
        self._skip_depth = 0
        self._skip_in_str = False
        self._skip_escape = False

    def feed(self, chunk: str) -> str:
        """喂入一段 JSON 增量片段，返回此刻可安全推送给用户的文本（可能为空）。"""
        if self._aborted or not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []
        self._step(out)
        # 压缩已消费的前缀，避免长回答下缓冲区线性膨胀
        if self._pos > 4096:
            self._buf = self._buf[self._pos :]
            self._pos = 0
        return "".join(out)

    def _skip_ws(self) -> None:
        n = len(self._buf)
        while self._pos < n and self._buf[self._pos] in " \t\r\n":
            self._pos += 1

    def _read_json_string_incremental(self, *, on_piece: list[str] | None) -> bool:
        """从当前位置（已跳过开引号）增量读取 JSON 字符串。

        Returns:
            True 表示遇到闭合引号 `"`（并已消费）；False 表示需等待更多输入。
        """
        n = len(self._buf)
        while self._pos < n:
            ch = self._buf[self._pos]
            if ch == '"':
                self._pos += 1
                return True
            if ch == "\\":
                if self._pos + 1 >= n:
                    return False  # 转义序列跨分片，等待后续字节
                nxt = self._buf[self._pos + 1]
                if nxt in _SIMPLE_ESCAPES:
                    decoded = _SIMPLE_ESCAPES[nxt]
                    self._pos += 2
                elif nxt == "u":
                    if self._pos + 6 > n:
                        return False  # \uXXXX 跨分片
                    hex_part = self._buf[self._pos + 2 : self._pos + 6]
                    try:
                        code = int(hex_part, 16)
                    except ValueError:
                        self._aborted = True
                        return False
                    if 0xD800 <= code <= 0xDBFF:
                        # UTF-16 高代理：尝试与紧随的低代理 \uXXXX 合并为单个 Unicode 字符
                        if self._pos + 7 > n:
                            return False
                        if self._buf[self._pos + 6] == "\\":
                            if self._pos + 8 > n:
                                return False
                            if self._buf[self._pos + 7] == "u":
                                if self._pos + 12 > n:
                                    return False
                                low_hex = self._buf[self._pos + 8 : self._pos + 12]
                                try:
                                    low = int(low_hex, 16)
                                except ValueError:
                                    self._aborted = True
                                    return False
                                if 0xDC00 <= low <= 0xDFFF:
                                    decoded = chr(
                                        0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                                    )
                                    self._pos += 12
                                else:
                                    decoded = "\ufffd"
                                    self._pos += 6
                            else:
                                decoded = "\ufffd"
                                self._pos += 6
                        else:
                            decoded = "\ufffd"
                            self._pos += 6
                    elif 0xDC00 <= code <= 0xDFFF:
                        decoded = "\ufffd"
                        self._pos += 6
                    else:
                        decoded = chr(code)
                        self._pos += 6
                else:
                    decoded = nxt
                    self._pos += 2
            else:
                decoded = ch
                self._pos += 1

            if on_piece is not None:
                on_piece.append(decoded)
            else:
                self._str_acc.append(decoded)
        return False

    def _start_claim_output(self, preview: str, out: list[str]) -> None:
        if self._emitted_any and not self._claim_started_output:
            out.append("\n\n")
        self._claim_started_output = True
        self._emitted_any = True
        prefix = format_claim_prefix(self._claim_kind, self._claim_heading, preview)
        if prefix:
            out.append(prefix)

    def _emit_body_chars(self, text: str, out: list[str]) -> None:
        is_note = self._claim_kind == "note"
        for ch in text:
            if self._pending_cite:
                self._pending_cite += ch
                if ch in _BRACKET_CLOSE:
                    # 命中模型自写引用标记 [1] / 【1,2】 时静默拦截，交由终态校验修复
                    if not _MODEL_CITE_RE.fullmatch(self._pending_cite):
                        out.append(self._pending_cite)
                    self._pending_cite = ""
                elif not _CITE_CHAR_RE.match(self._pending_cite[1:]):
                    # 普通方括号文本（如「[注]」），立刻放行
                    out.append(self._pending_cite)
                    self._pending_cite = ""
            elif ch in _BRACKET_OPEN:
                self._pending_cite = ch
            elif is_note and ch == "\n":
                out.append("\n> ")
            else:
                out.append(ch)

    def _emit_claim_text_piece(self, piece: str, out: list[str]) -> None:
        """将解码出的 claim.text 增量过滤并推入输出缓冲。"""
        if not piece:
            return
        if self._claim_leading_ws:
            piece = piece.lstrip()
            if not piece:
                return
            self._claim_leading_ws = False
            if self._claim_kind == "note" and not self._claim_heading:
                self._note_probe_buf = piece
                if len(self._note_probe_buf) >= _NOTE_PROBE_LIMIT or any(
                    c in "：:\n" for c in self._note_probe_buf
                ):
                    self._flush_note_probe(out)
                return
            self._start_claim_output(piece, out)

        if self._note_probe_buf:
            self._note_probe_buf += piece
            if len(self._note_probe_buf) >= _NOTE_PROBE_LIMIT or any(
                c in "：:\n" for c in self._note_probe_buf
            ):
                self._flush_note_probe(out)
            return

        self._emit_body_chars(piece, out)

    def _flush_note_probe(self, out: list[str]) -> None:
        if not self._note_probe_buf:
            return
        buffered = self._note_probe_buf
        self._note_probe_buf = ""
        self._start_claim_output(buffered, out)
        self._emit_body_chars(buffered, out)

    def _flush_pending_cite(self, out: list[str]) -> None:
        self._flush_note_probe(out)
        if self._pending_cite:
            if not _MODEL_CITE_RE.fullmatch(self._pending_cite):
                out.append(self._pending_cite)
            self._pending_cite = ""

    def _maybe_emit_ranks(self, out: list[str]) -> None:
        if (
            self._claim_text_done
            and self._claim_ranks is not None
            and not self._claim_ranks_emitted
        ):
            self._claim_ranks_emitted = True
            if self._claim_started_output and self._claim_ranks:
                out.append("".join(f"[{r}]" for r in self._claim_ranks))

    def _reset_claim(self) -> None:
        self._claim_kind = "point"
        self._claim_heading = ""
        self._claim_started_output = False
        self._claim_text_done = False
        self._claim_ranks = None
        self._claim_ranks_emitted = False
        self._claim_leading_ws = True
        self._note_probe_buf = ""
        self._pending_cite = ""

    def _parse_ranks_array(self, raw: str) -> list[int]:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if not isinstance(parsed, list):
            return []
        valid: list[int] = []
        for item in parsed:
            if isinstance(item, bool) or not isinstance(item, int):
                continue
            if 1 <= item <= self._n_evidence and item not in valid:
                valid.append(item)
        return valid

    def _step(self, out: list[str]) -> None:  # noqa: C901
        while not self._aborted and self._pos < len(self._buf):
            if self._state == "FIND_CLAIMS":
                idx = self._buf.find('"claims"', self._pos)
                if idx == -1:
                    # 保留末尾 8 字符防 '"claims"' 跨分片
                    self._pos = max(self._pos, len(self._buf) - 8)
                    return
                self._pos = idx + len('"claims"')
                self._state = "FIND_ARRAY_START"

            elif self._state == "FIND_ARRAY_START":
                self._skip_ws()
                if self._pos >= len(self._buf):
                    return
                ch = self._buf[self._pos]
                if ch == ":":
                    self._pos += 1
                    continue
                if ch == "[":
                    self._pos += 1
                    self._state = "IN_CLAIMS_ARRAY"
                else:
                    self._aborted = True
                    return

            elif self._state == "IN_CLAIMS_ARRAY":
                self._skip_ws()
                if self._pos >= len(self._buf):
                    return
                ch = self._buf[self._pos]
                if ch == ",":
                    self._pos += 1
                    continue
                if ch == "{":
                    self._pos += 1
                    self._reset_claim()
                    self._state = "IN_CLAIM_OBJ"
                elif ch == "]":
                    self._pos += 1
                    self._state = "DONE"
                else:
                    self._aborted = True
                    return

            elif self._state == "IN_CLAIM_OBJ":
                self._skip_ws()
                if self._pos >= len(self._buf):
                    return
                ch = self._buf[self._pos]
                if ch == ",":
                    self._pos += 1
                    continue
                if ch == "}":
                    self._pos += 1
                    self._claim_index += 1
                    self._state = "IN_CLAIMS_ARRAY"
                elif ch == '"':
                    self._pos += 1
                    self._str_acc = []
                    self._state = "READ_KEY"
                else:
                    self._aborted = True
                    return

            elif self._state == "READ_KEY":
                if not self._read_json_string_incremental(on_piece=None):
                    return
                self._cur_key = "".join(self._str_acc)
                self._state = "EXPECT_COLON"

            elif self._state == "EXPECT_COLON":
                self._skip_ws()
                if self._pos >= len(self._buf):
                    return
                if self._buf[self._pos] != ":":
                    self._aborted = True
                    return
                self._pos += 1
                self._state = "EXPECT_VALUE"

            elif self._state == "EXPECT_VALUE":
                self._skip_ws()
                if self._pos >= len(self._buf):
                    return
                ch = self._buf[self._pos]
                if self._cur_key == "text" and ch == '"':
                    self._pos += 1
                    self._state = "READ_TEXT_VAL"
                elif self._cur_key == "kind" and ch == '"':
                    self._pos += 1
                    self._str_acc = []
                    self._state = "READ_KIND_VAL"
                elif self._cur_key == "heading" and ch == '"':
                    self._pos += 1
                    self._str_acc = []
                    self._state = "READ_HEADING_VAL"
                elif self._cur_key == "evidence_ranks" and ch == "[":
                    self._pos += 1
                    self._ranks_buf = ["["]
                    self._state = "READ_RANKS_VAL"
                else:
                    self._skip_depth = 0
                    self._skip_in_str = False
                    self._skip_escape = False
                    self._state = "SKIP_VALUE"

            elif self._state == "READ_KIND_VAL":
                if not self._read_json_string_incremental(on_piece=None):
                    return
                raw_kind = "".join(self._str_acc).strip().lower()
                self._claim_kind = raw_kind if raw_kind in ("summary", "point", "note") else "point"
                self._state = "IN_CLAIM_OBJ"

            elif self._state == "READ_HEADING_VAL":
                if not self._read_json_string_incremental(on_piece=None):
                    return
                self._claim_heading = "".join(self._str_acc).strip().lstrip("#").strip()
                self._state = "IN_CLAIM_OBJ"

            elif self._state == "READ_TEXT_VAL":
                pieces: list[str] = []
                done = self._read_json_string_incremental(on_piece=pieces)
                if pieces:
                    self._emit_claim_text_piece("".join(pieces), out)
                if not done:
                    return
                self._flush_pending_cite(out)
                self._claim_text_done = True
                self._maybe_emit_ranks(out)
                self._state = "IN_CLAIM_OBJ"

            elif self._state == "READ_RANKS_VAL":
                n = len(self._buf)
                closed = False
                while self._pos < n:
                    ch = self._buf[self._pos]
                    self._pos += 1
                    self._ranks_buf.append(ch)
                    if ch == "]":
                        closed = True
                        break
                if not closed:
                    return
                self._claim_ranks = self._parse_ranks_array("".join(self._ranks_buf))
                self._maybe_emit_ranks(out)
                self._state = "IN_CLAIM_OBJ"

            elif self._state == "SKIP_VALUE":
                n = len(self._buf)
                while self._pos < n:
                    ch = self._buf[self._pos]
                    if self._skip_in_str:
                        self._pos += 1
                        if self._skip_escape:
                            self._skip_escape = False
                        elif ch == "\\":
                            self._skip_escape = True
                        elif ch == '"':
                            self._skip_in_str = False
                        continue
                    if ch == '"':
                        self._skip_in_str = True
                        self._pos += 1
                    elif ch in "{[":
                        self._skip_depth += 1
                        self._pos += 1
                    elif ch in "}]":
                        if self._skip_depth == 0:
                            self._state = "IN_CLAIM_OBJ"
                            break
                        self._skip_depth -= 1
                        self._pos += 1
                    elif ch == "," and self._skip_depth == 0:
                        self._state = "IN_CLAIM_OBJ"
                        break
                    else:
                        self._pos += 1
                if self._state == "SKIP_VALUE":
                    return

            else:  # DONE
                self._pos = len(self._buf)
                return
