"""AnswerDraft 增量 JSON 流式解析器单元测试。"""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any, cast
from unittest.mock import patch

from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage

from src.agents.answer import AnswerClaim, AnswerDraft
from src.agents.policy_node import PolicyAgentGraph, make_policy_node
from src.agents.stream_draft import DraftStreamParser
from src.api.sse import stream_frames
from src.services.chat import ChatCommand, ChatStart


class DraftStreamParserTests(unittest.TestCase):
    def _stream_chunks(self, raw: str, n_evidence: int, step: int = 3) -> tuple[list[str], str]:
        parser = DraftStreamParser(n_evidence=n_evidence)
        pieces: list[str] = []
        for i in range(0, len(raw), step):
            out = parser.feed(raw[i : i + step])
            if out:
                pieces.append(out)
        return pieces, "".join(pieces)

    def test_streams_char_by_char_and_appends_valid_ranks(self):
        payload = json.dumps(
            {
                "claims": [
                    {"text": "基本户需营业执照正本。", "evidence_ranks": [1, 2, 1]},
                    {"text": "开户后应及时备案。", "evidence_ranks": [3]},
                ]
            },
            ensure_ascii=False,
        )
        pieces, joined = self._stream_chunks(payload, n_evidence=3, step=1)
        self.assertGreater(len(pieces), 10)
        self.assertEqual(joined, "基本户需营业执照正本。[1][2]\n\n开户后应及时备案。[3]")

    def test_handles_unicode_and_newline_escapes_across_boundaries(self):
        raw = r'{"claims":[{"text":"第一行\n\u4e2d\u6587\"引号\"","evidence_ranks":[1]}]}'
        _, joined = self._stream_chunks(raw, n_evidence=2, step=2)
        self.assertEqual(joined, '第一行\n中文"引号"[1]')

    def test_supports_evidence_ranks_before_text(self):
        raw = json.dumps(
            {"claims": [{"evidence_ranks": [2, 1], "text": "先给编号后给结论。"}]},
            ensure_ascii=False,
        )
        _, joined = self._stream_chunks(raw, n_evidence=3, step=4)
        self.assertEqual(joined, "先给编号后给结论。[2][1]")

    def test_filters_out_of_range_and_bool_ranks_and_model_inline_cites(self):
        raw = '{"claims":[{"text":"条款[9]内容[注]结束。","evidence_ranks":[true,0,2,99]}]}'
        _, joined = self._stream_chunks(raw, n_evidence=3, step=3)
        self.assertEqual(joined, "条款内容[注]结束。[2]")

    def test_malformed_json_stops_gracefully_without_raising(self):
        parser = DraftStreamParser(n_evidence=2)
        self.assertEqual(parser.feed('{"claims": not_an_array'), "")
        self.assertEqual(parser.feed("more garbage"), "")


class PolicyAndSseStreamingTests(unittest.TestCase):
    def test_policy_node_emits_retrieved_status_and_incremental_tokens(self):
        evidence_pack = {
            "query_status": "ok",
            "sources": ["A01", "A02"],
            "evidence": [
                {"chunk_id": "A01#001", "doc_id": "A01", "rank": 1, "content": "条款1"},
                {"chunk_id": "A02#001", "doc_id": "A02", "rank": 2, "content": "条款2"},
            ],
        }
        tool_msg = ToolMessage(
            content="evidence",
            name="rag_search",
            tool_call_id="tc-1",
            artifact=evidence_pack,
        )
        draft = AnswerDraft(claims=[AnswerClaim(text="需提供营业执照。", evidence_ranks=[1, 2])])
        raw_json = json.dumps(
            {"claims": [{"text": "需提供营业执照。", "evidence_ranks": [1, 2]}]},
            ensure_ascii=False,
        )

        class StreamingPolicyStub:
            async def astream(self, policy_input: Any, config: Any, stream_mode: Any = None):
                yield ("messages", (tool_msg, {}))
                for i in range(0, len(raw_json), 6):
                    tc = {
                        "name": "AnswerDraft" if i == 0 else None,
                        "args": raw_json[i : i + 6],
                        "id": "call-draft" if i == 0 else None,
                        "index": 0,
                    }
                    yield ("messages", (AIMessageChunk(content="", tool_call_chunks=[tc]), {}))
                yield (
                    "values",
                    {
                        "messages": [*policy_input["messages"], tool_msg],
                        "structured_response": draft,
                    },
                )

        emitted: list[dict[str, Any]] = []

        async def _run() -> dict[str, Any]:
            node = make_policy_node(cast(PolicyAgentGraph, StreamingPolicyStub()), cast(Any, None))
            with patch("src.agents.policy_node.emit_stream_event", side_effect=emitted.append):
                return await node({"messages": [HumanMessage(content="基本户材料？")]}, {})

        out = asyncio.run(_run())
        self.assertEqual(out["messages"][-1].content, "需提供营业执照。[1][2]")
        statuses = [e for e in emitted if e.get("type") == "status"]
        tokens = [e["text"] for e in emitted if e.get("type") == "token"]
        self.assertTrue(
            any(s.get("stage") == "retrieved" and s.get("n_docs") == 2 for s in statuses)
        )
        self.assertGreater(len(tokens), 2)
        self.assertEqual("".join(tokens), "需提供营业执照。[1][2]")

    def test_sse_stream_frames_maps_status_events(self):
        class FakeChatService:
            async def stream(self, command: Any, owner: str = "", claim: bool = True):
                yield (
                    "start",
                    ChatStart(
                        session_id="s1",
                        run_id="r1",
                        user_message_id="u1",
                        assistant_message_id="a1",
                        model="m1",
                    ),
                )
                yield (
                    "status",
                    {"stage": "retrieved", "label": "已命中 2 份制度", "n_docs": 2},
                )
                yield ("token", "结论[1]")
                yield ("done", {"answer": "结论[1]", "status": "ok"})

        async def _collect():
            return [
                frame
                async for frame in stream_frames(
                    ChatCommand(question="q", session_id="s1"),
                    cast(Any, FakeChatService()),
                )
            ]

        frames = asyncio.run(_collect())
        self.assertEqual([f.event for f in frames], ["start", "status", "delta", "done"])
        self.assertEqual(
            frames[1].data, {"stage": "retrieved", "label": "已命中 2 份制度", "n_docs": 2}
        )


if __name__ == "__main__":
    unittest.main()
