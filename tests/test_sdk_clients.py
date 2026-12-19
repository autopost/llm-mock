"""End-to-end tests through the real anthropic and openai SDK clients.

Newer SDKs (anthropic>=1.0, openai>=3.0) send requests through httpx2 rather
than httpx, so these tests check that interception works whichever HTTP
library the installed SDK uses. Clients use a fake key and no retries: a
request that escaped llm-mock would fail with an authentication error.
"""
import json
from unittest.mock import patch

import anthropic
import httpx
import openai
import pytest

from llm_mock import llm_mock
from llm_mock.fixture_store import Interaction, save
from llm_mock.matcher import make_hash

ANTHROPIC_REQUEST = {
    "model": "claude-haiku-4-5-20251001",
    "max_tokens": 16,
    "messages": [{"role": "user", "content": "Say hi"}],
}

ANTHROPIC_RESPONSE = {
    "id": "msg_01",
    "type": "message",
    "role": "assistant",
    "content": [{"type": "text", "text": "Hi there!"}],
    "model": "claude-haiku-4-5-20251001",
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 5, "output_tokens": 3},
}

ANTHROPIC_STREAM_EVENTS = [
    {"event": "message_start", "data": {"type": "message_start", "message": {
        "id": "msg_01", "type": "message", "role": "assistant", "content": [],
        "model": "claude-haiku-4-5-20251001", "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 1}}}},
    {"event": "content_block_start", "data": {"type": "content_block_start", "index": 0,
                                              "content_block": {"type": "text", "text": ""}}},
    {"event": "content_block_delta", "data": {"type": "content_block_delta", "index": 0,
                                              "delta": {"type": "text_delta", "text": "Hi there!"}}},
    {"event": "content_block_stop", "data": {"type": "content_block_stop", "index": 0}},
    {"event": "message_delta", "data": {"type": "message_delta",
                                        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                        "usage": {"output_tokens": 3}}},
    {"event": "message_stop", "data": {"type": "message_stop"}},
]

OPENAI_REQUEST = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Say hi"}],
}

OPENAI_RESPONSE = {
    "id": "chatcmpl-01",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-4o",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "Hi!"}}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
}


def _anthropic():
    return anthropic.Anthropic(api_key="fake-key", max_retries=0)


def _openai():
    return openai.OpenAI(api_key="fake-key", max_retries=0)


def _save(fixture, provider, request, **kwargs):
    save(str(fixture), provider, Interaction(
        hash=make_hash(request), request=request,
        recorded_at="2026-12-19T00:00:00+00:00", **kwargs,
    ))


def test_anthropic_sdk_replay(tmp_path):
    fixture = tmp_path / "a.json"
    _save(fixture, "anthropic", ANTHROPIC_REQUEST, response=ANTHROPIC_RESPONSE)

    with llm_mock(mode="replay", fixture=str(fixture)):
        message = _anthropic().messages.create(**ANTHROPIC_REQUEST)

    assert message.content[0].text == "Hi there!"


def test_anthropic_sdk_async_replay(tmp_path):
    import asyncio

    fixture = tmp_path / "a.json"
    _save(fixture, "anthropic", ANTHROPIC_REQUEST, response=ANTHROPIC_RESPONSE)

    async def run():
        client = anthropic.AsyncAnthropic(api_key="fake-key", max_retries=0)
        return await client.messages.create(**ANTHROPIC_REQUEST)

    with llm_mock(mode="replay", fixture=str(fixture)):
        message = asyncio.run(run())

    assert message.content[0].text == "Hi there!"


def test_anthropic_sdk_streaming_replay(tmp_path):
    fixture = tmp_path / "a.json"
    request = {**ANTHROPIC_REQUEST, "stream": True}
    _save(fixture, "anthropic", request, streaming=True, stream_events=ANTHROPIC_STREAM_EVENTS)

    with llm_mock(mode="replay", fixture=str(fixture)):
        with _anthropic().messages.stream(**ANTHROPIC_REQUEST) as stream:
            text = stream.get_final_text()

    assert text == "Hi there!"


def test_anthropic_sdk_record_saves_fixture(tmp_path):
    fixture = tmp_path / "a.json"

    def fake_forward(request, body):
        return httpx.Response(200, json=ANTHROPIC_RESPONSE)

    with patch("llm_mock.providers.anthropic._forward_request", side_effect=fake_forward):
        with llm_mock(mode="record", fixture=str(fixture)):
            message = _anthropic().messages.create(**ANTHROPIC_REQUEST)

    assert message.content[0].text == "Hi there!"
    data = json.loads(fixture.read_text())
    assert data["interactions"][0]["response"]["id"] == "msg_01"


def test_anthropic_sdk_missing_fixture_does_not_reach_api(tmp_path):
    fixture = tmp_path / "missing.json"

    with patch("llm_mock.providers.anthropic._forward_request") as mock_fwd:
        with llm_mock(mode="replay", fixture=str(fixture)):
            with pytest.raises(Exception) as excinfo:
                _anthropic().messages.create(**ANTHROPIC_REQUEST)
        mock_fwd.assert_not_called()

    assert not isinstance(excinfo.value, anthropic.AuthenticationError)


def test_openai_sdk_replay(tmp_path):
    fixture = tmp_path / "o.json"
    _save(fixture, "openai", OPENAI_REQUEST, response=OPENAI_RESPONSE)

    with llm_mock(mode="replay", fixture=str(fixture)):
        completion = _openai().chat.completions.create(**OPENAI_REQUEST)

    assert completion.choices[0].message.content == "Hi!"


def test_openai_sdk_streaming_replay(tmp_path):
    fixture = tmp_path / "o.json"
    request = {**OPENAI_REQUEST, "stream": True}
    events = [
        {"data": {"id": "chatcmpl-01", "object": "chat.completion.chunk", "created": 1700000000,
                  "model": "gpt-4o",
                  "choices": [{"index": 0, "delta": {"content": "Hi!"}, "finish_reason": None}]}},
        {"data": "[DONE]"},
    ]
    _save(fixture, "openai", request, streaming=True, stream_events=events)

    with llm_mock(mode="replay", fixture=str(fixture)):
        chunks = list(_openai().chat.completions.create(**OPENAI_REQUEST, stream=True))

    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Hi!"


def test_unmocked_host_is_not_intercepted(tmp_path):
    # Requests to hosts llm-mock does not handle must reach the original transport.
    fixture = tmp_path / "a.json"
    client = anthropic.Anthropic(api_key="fake-key", max_retries=0, base_url="http://127.0.0.1:9")

    with llm_mock(mode="replay", fixture=str(fixture)):
        with pytest.raises(anthropic.APIConnectionError):
            client.messages.create(**ANTHROPIC_REQUEST)
