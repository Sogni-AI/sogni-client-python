"""Regression tests for LoRA count forwarding and surcharge metadata on estimates."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from sogni_client.projects import ProjectsApi


class _FakeSocket:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.next_model_quote: dict[str, Any] = {}

    def on(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    async def get(self, path: str, query: dict[str, Any] | None = None) -> dict[str, Any]:
        cleaned = {k: v for k, v in (query or {}).items() if v is not None}
        self.calls.append((path, cleaned))
        model_quote = self.next_model_quote
        self.next_model_quote = {}
        return {
            "quote": {
                "model": {
                    "weight": "1",
                    "secPerStep": "0.5",
                    "secPerPreview": "0.2",
                    "secForCN": "0",
                    **model_quote,
                },
                "job": {
                    "costInToken": "11",
                    "costInUSD": "0.011",
                    "costInSpark": "2.2",
                    "costInSogni": "11",
                },
                "project": {
                    "costInToken": "11",
                    "costInUSD": "0.011",
                    "costInSpark": "2.2",
                    "costInSogni": "11",
                },
            }
        }


class _FakeClient:
    def __init__(self) -> None:
        self.socket = _FakeSocket()
        self.rest = AsyncMock()
        self.account = None

    def on(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _make_api() -> tuple[ProjectsApi, _FakeClient]:
    client = _FakeClient()
    api = ProjectsApi(client)  # type: ignore[arg-type]
    api.get_model_options = AsyncMock(return_value={"type": "image"})  # type: ignore[method-assign]
    return api, client


@pytest.mark.asyncio
async def test_image_estimate_omits_lora_count_by_default() -> None:
    api, client = _make_api()
    quote = await api.estimate_cost(
        network="fast",
        token_type="spark",
        model="flux1-schnell-fp8",
        image_count=1,
        step_count=4,
        preview_count=0,
        width=1024,
        height=1024,
    )
    path, query = client.socket.calls[-1]
    assert path == "/api/v2/job/estimate/spark/fast/flux1-schnell-fp8/1/4/0/0/0/1024/1024"
    assert "loraCount" not in query
    assert "loraCount" not in quote
    assert "loraCostMultiplier" not in quote
    assert "loraSurchargePct" not in quote


@pytest.mark.asyncio
async def test_image_estimate_forwards_lora_count_and_metadata() -> None:
    api, client = _make_api()
    client.socket.next_model_quote = {
        "loraCount": 2,
        "loraCostMultiplier": "1.12",
        "loraSurchargePct": 12,
    }
    quote = await api.estimate_cost(
        network="fast",
        token_type="spark",
        model="flux1-schnell-fp8",
        image_count=1,
        step_count=4,
        preview_count=0,
        width=1024,
        height=1024,
        lora_count=2,
    )
    _, query = client.socket.calls[-1]
    assert query["loraCount"] == "2"
    assert quote["loraCount"] == 2
    assert quote["loraCostMultiplier"] == "1.12"
    assert quote["loraSurchargePct"] == 12


@pytest.mark.asyncio
async def test_image_estimate_derives_active_lora_count_excluding_zero_strength() -> None:
    api, client = _make_api()
    await api.estimate_cost(
        network="fast",
        token_type="spark",
        model="flux1-schnell-fp8",
        image_count=1,
        step_count=4,
        preview_count=0,
        width=1024,
        height=1024,
        loras=["style-a", "off-b", "style-c"],
        lora_strengths=[0.8, 0, 1.0],
    )
    _, query = client.socket.calls[-1]
    assert query["loraCount"] == "2"

    await api.estimate_cost(
        network="fast",
        token_type="spark",
        model="flux1-schnell-fp8",
        image_count=1,
        step_count=4,
        preview_count=0,
        width=1024,
        height=1024,
        loras=["off-only"],
        lora_strengths=[0],
    )
    _, query_zero = client.socket.calls[-1]
    assert "loraCount" not in query_zero


@pytest.mark.asyncio
async def test_video_estimate_forwards_lora_count_and_metadata() -> None:
    api, client = _make_api()
    client.socket.next_model_quote = {
        "loraCount": 3,
        "loraCostMultiplier": "1.28",
        "loraSurchargePct": 28,
    }
    quote = await api.estimate_video_cost(
        token_type="spark",
        model="minimax-h3-fastvideo-int8_t2v_turbo",
        width=1344,
        height=768,
        duration=6,
        fps=24,
        steps=4,
        number_of_media=1,
        loras=["motion-a", "off-b", "style-c", "personal-d"],
        lora_strengths=[1.0, 0, 0.7, 0.8],
    )
    _, query = client.socket.calls[-1]
    assert query["loraCount"] == 3
    assert quote["loraCount"] == 3
    assert quote["loraCostMultiplier"] == "1.28"
    assert quote["loraSurchargePct"] == 28

    await api.estimate_video_cost(
        token_type="spark",
        model="minimax-h3-fastvideo-int8_t2v_turbo",
        width=1344,
        height=768,
        duration=6,
        fps=24,
        steps=4,
        number_of_media=1,
        lora_count=0,
    )
    _, query_zero = client.socket.calls[-1]
    assert "loraCount" not in query_zero
