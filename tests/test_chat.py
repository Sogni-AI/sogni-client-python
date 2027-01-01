from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from urllib.parse import quote

import pytest

from sogni_client.auth import ApiKeyAuthManager
from sogni_client.chat import (
    HOSTED_TOOL_NAMES,
    ChatApi,
    ChatStream,
    ChatToolsApi,
    SogniTools,
    assert_chat_run_external_media,
    is_sogni_tool_call,
    normalize_vision_messages,
    parse_tool_call_arguments,
)
from sogni_client.errors import (
    RETRYABLE_CHAT_ERROR_TYPES,
    ApiError,
    ChatJobError,
    is_retryable_chat_error,
)
from sogni_client.events import EventEmitter


class FakeRest:
    def __init__(
        self,
        responses: list[Any] | None = None,
        *,
        stream_lines: list[str] | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.lines = list(stream_lines or [])
        self.calls: list[dict[str, Any]] = []

    def _response(self) -> Any:
        if not self.responses:
            raise AssertionError("Unexpected REST call")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    async def post(
        self,
        path: str,
        body: Any = None,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        self.calls.append(
            {
                "method": "POST",
                "path": path,
                "body": body,
                "headers": headers,
                "timeout": timeout,
            }
        )
        return self._response()

    async def request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        self.calls.append(
            {
                "method": method,
                "path": path,
                "body": json_body,
                "headers": headers,
            }
        )
        return self._response()

    async def stream_lines(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ):
        self.calls.append(
            {
                "method": "STREAM",
                "path": path,
                "params": params,
                "headers": headers,
                "timeout": timeout,
            }
        )
        for line in self.lines:
            yield line


class FakeSocket(EventEmitter):
    def __init__(self, responses: list[Any] | None = None) -> None:
        super().__init__()
        self.responses = list(responses or [])
        self.sent: list[dict[str, Any]] = []
        self.gets: list[dict[str, Any]] = []

    async def send(self, message_type: str, data: Any) -> None:
        self.sent.append({"type": message_type, "data": data})

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        self.gets.append({"path": path, "params": params})
        if not self.responses:
            raise AssertionError("Unexpected socket GET")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient(EventEmitter):
    def __init__(
        self,
        *,
        rest: FakeRest | None = None,
        socket: FakeSocket | None = None,
        app_source: str | None = "pytest-chat",
    ) -> None:
        super().__init__()
        self.rest = rest or FakeRest()
        self.socket = socket or FakeSocket()
        self.auth = ApiKeyAuthManager()
        self.app_source = app_source


class FakeProjects:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.project = FakeToolProject()

    async def wait_for_models(self, _timeout: float) -> list[dict[str, Any]]:
        return [
            {"id": "image-slow", "media": "image", "workerCount": 1},
            {"id": "image-fast", "media": "image", "workerCount": 8},
        ]

    async def create(self, params: dict[str, Any]) -> FakeToolProject:
        self.created.append(params)
        return self.project


class FakeToolProject(EventEmitter):
    id = "project-1"

    def __init__(self) -> None:
        super().__init__()
        self.jobs: list[Any] = []

    async def wait_for_completion(self, _timeout: float | None = None) -> list[str]:
        self.emit("progress", 75)
        return ["https://cdn.example/result.png"]


def tool_call(
    name: str = "generate_image",
    arguments: str = '{"prompt":"a moonlit library"}',
) -> dict[str, Any]:
    return {
        "id": "call-1",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def test_sogni_tools_expose_all_canonical_names_and_helpers() -> None:
    definitions = SogniTools.all

    assert len(definitions) == 30
    assert {item["function"]["name"] for item in definitions} == set(HOSTED_TOOL_NAMES) - {
        "decompose_image"
    }
    assert SogniTools.generateImage["function"]["name"] == "generate_image"
    assert SogniTools.upscaleImage["function"]["name"] == "upscale_image"
    assert SogniTools.upscaleVideo["function"]["name"] == "upscale_video"
    assert SogniTools.generateSpeech["function"]["name"] == "generate_speech"
    assert SogniTools.imageTo3d["function"]["name"] == "image_to_3d"
    assert SogniTools.removeBackground["function"]["name"] == "remove_background"
    assert SogniTools.segmentImage["function"]["name"] == "segment_image"
    assert SogniTools.compose_workflow["function"]["name"] == "compose_workflow"
    video_to_video = next(
        item for item in definitions if item["function"]["name"] == "video_to_video"
    )
    assert (
        "wan3.0-video"
        not in video_to_video["function"]["parameters"]["properties"]["videoModel"]["enum"]
    )
    assert is_sogni_tool_call(tool_call()) is True
    assert is_sogni_tool_call(tool_call("not_sogni")) is False
    assert parse_tool_call_arguments(tool_call(arguments='{"count":2}')) == {"count": 2}
    assert parse_tool_call_arguments(tool_call(arguments="not-json")) == {}
    assert parse_tool_call_arguments(tool_call(arguments="[]")) == {}
    with pytest.raises(AttributeError):
        _ = SogniTools.not_a_tool


@pytest.mark.parametrize(
    ("tool_name", "selector"),
    [
        ("generate_video", " HappyHorse "),
        ("generate_video", "happyhorse1.1"),
        ("animate_photo", "happyhorse-1.1-i2v"),
        ("sound_to_video", "happyhorse-1.1-t2v"),
        ("video_to_video", "HappyHorse-1.1-r2v"),
    ],
)
def test_video_tools_reject_retired_happyhorse_selectors(tool_name, selector) -> None:
    with pytest.raises(ValueError) as caught:
        ChatToolsApi._resolve_model(tool_name, {"videoModel": selector})
    assert str(caught.value) == "HappyHorse has been retired. Select an available video model."


async def test_generate_video_refuses_happyhorse_and_prefers_minimax_h3_for_r2v_fallback() -> None:
    projects = FakeProjects()
    projects.wait_for_models = AsyncMock(
        return_value=[
            {"id": "happyhorse-1.1-r2v", "media": "video", "workerCount": 10},
            {"id": "minimax-h3-ref2va-fp8_r2v", "media": "video", "workerCount": 1},
        ]
    )
    api = ChatToolsApi(projects)
    call = tool_call(
        "generate_video",
        '{"prompt":"Harbor","videoModel":"happyhorse-1.1-r2v","referenceImageIndices":[0]}',
    )
    refusal = await api.execute(call)
    assert refusal["success"] is False
    assert refusal["error"] == "HappyHorse has been retired. Select an available video model."
    assert projects.created == []

    call = tool_call(
        "generate_video",
        '{"prompt":"Harbor","videoModel":"minimax-h3-r2v-balanced","referenceImageIndices":[0]}',
    )
    assert (await api.execute(call))["success"] is True
    assert projects.created[0]["modelId"] == "minimax-h3-ref2va-fp8_r2v"


def _pixverse_projects(*, available=True):
    projects = FakeProjects()
    models = [{"id": "ltx25-22b-int8_t2v_distilled", "media": "video", "workerCount": 10}]
    if available:
        models.append({"id": "pixverse-v7", "media": "video", "workerCount": 1})
    projects.wait_for_models = AsyncMock(return_value=models)
    return projects


@pytest.mark.parametrize(
    ("args", "size"),
    [
        ({"targetResolution": 480}, (854, 480)),
        ({"targetResolution": 1080}, (1920, 1080)),
        ({"targetResolution": 1440}, (2560, 1440)),
        ({"width": 1000, "height": 1000, "targetResolution": 480}, (1000, 1000)),
        ({}, (1280, 720)),
    ],
)
async def test_pixverse_chat_resolution(args, size):
    projects = _pixverse_projects()
    call = tool_call(
        "generate_video",
        json.dumps({"videoModel": "pixverse", "prompt": "Pan", "duration": 5, **args}),
    )
    assert (await ChatToolsApi(projects).execute(call))["success"]
    params = projects.created[0]
    assert (params["width"], params["height"]) == size
    assert "generateAudio" not in params


@pytest.mark.parametrize("alias", ["pixversev7", "pixverse"])
async def test_pixverse_chat_alias_and_silent_fusion(alias):
    projects = _pixverse_projects()
    args = {
        "videoModel": alias,
        "prompt": "Follow @Video1",
        "generateAudio": False,
        "referenceImageIndices": [-1, 0],
        "referenceVideoIndices": [0, -2],
        "referenceAudioIndices": [-1],
    }
    context = {
        "images": ["https://cdn.example/result.jpg"],
        "uploadedImages": ["https://cdn.example/upload.jpg"],
        "videos": ["https://cdn.example/result.mp4"],
        "uploadedVideos": ["https://cdn.example/a.mp4", "https://cdn.example/b.mp4"],
        "uploadedAudio": ["https://cdn.example/beat.mp3"],
    }
    call = tool_call("generate_video", json.dumps(args))
    result = await ChatToolsApi(projects).execute(call, media_context=context)
    assert result["success"]
    params = projects.created[0]
    assert params["modelId"] == "pixverse-v7"
    assert params["referenceImageUrls"] == context["uploadedImages"] + context["images"]
    assert params["referenceVideoUrls"] == context["videos"] + context["uploadedVideos"][1:]
    assert params["referenceAudioUrls"] == context["uploadedAudio"]
    assert params["generateAudio"] is False


async def test_pixverse_chat_audio_only():
    projects = _pixverse_projects()
    call = tool_call(
        "generate_video",
        '{"videoModel":"pixverse","prompt":"","generateAudio":false,"referenceAudioIndices":[0]}',
    )
    audio = ["https://cdn.example/result.mp3"]
    result = await ChatToolsApi(projects).execute(call, {"mediaContext": {"audio": audio}})
    assert result["success"]
    assert projects.created[0]["generateAudio"] is False
    assert projects.created[0]["referenceAudioUrls"] == audio


@pytest.mark.parametrize("indices", [[-1, 0], [0, -1]])
async def test_pixverse_chat_inline_reference_order(indices):
    projects = _pixverse_projects()
    args = {"videoModel": "pixverse", "prompt": "Pan", "referenceVideoIndices": indices}
    context = {
        "uploadedVideos": ["data:video/mp4;base64,Y2xpcA=="],
        "videos": ["https://cdn.example/result.mp4"],
    }
    result = await ChatToolsApi(projects).execute(
        tool_call("generate_video", json.dumps(args)), media_context=context
    )
    if indices[0] == -1:
        assert result["success"]
        assert projects.created[0]["referenceVideo"] == b"clip"
        assert projects.created[0]["referenceVideoUrls"] == context["videos"]
    else:
        assert not result["success"]
        assert "order" in result["error"]
        assert not projects.created


async def test_pixverse_chat_single_uploaded_image_is_the_opening_frame():
    args = {"videoModel": "pixverse", "prompt": "Pan", "referenceImageIndices": [-1]}
    context = {"uploadedImages": ["data:image/png;base64,Y2xpcA=="]}
    projects = _pixverse_projects()
    result = await ChatToolsApi(projects).execute(
        tool_call("generate_video", json.dumps(args)), media_context=context
    )
    assert result["success"]
    assert projects.created[0]["referenceImage"] == b"clip"
    assert "referenceImageUrls" not in projects.created[0]


@pytest.mark.parametrize("available", [False, True])
async def test_pixverse_chat_unavailable_model_or_upload(available):
    projects = _pixverse_projects(available=available)
    call = tool_call(
        "generate_video",
        '{"videoModel":"pixverse-v7","prompt":"Pan","referenceImageIndices":[-1]}',
    )
    result = await ChatToolsApi(projects).execute(
        call, media_context={"images": ["https://cdn.example/result.jpg"]}
    )
    assert not result["success"]
    assert ("-1" if available else "PixVerse V7") in result["error"]
    assert "unavailable" in result["error"]
    assert not projects.created


def test_hosted_pixverse_video_tools():
    definitions = {item["function"]["name"]: item["function"] for item in SogniTools.all}
    for name in ("generate_video", "animate_photo"):
        props = definitions[name]["parameters"]["properties"]
        assert props["duration"]["maximum"] == 60
        assert "pixverse-v7" in props["videoModel"]["enum"]
        assert {"2:3", "3:2"} <= set(props["ratio"]["enum"])
        assert "PixVerse V7" in props["targetResolution"]["description"]
    for name in ("video_to_video", "extend_video", "replace_video_segment"):
        props = definitions[name]["parameters"]["properties"]
        assert "pixverse-v7" not in props["videoModel"]["enum"]


def test_direct_video_to_video_does_not_route_wan3_as_an_edit_model() -> None:
    assert ChatToolsApi._resolve_model("video_to_video", {"videoModel": "wan3"}) is None
    assert ChatToolsApi._resolve_model("video_to_video", {"videoModel": "wan3.0-video"}) is None
    # Wan 3.0 Enhanced is the same family and is equally not a v2v edit model.
    assert (
        ChatToolsApi._resolve_model("video_to_video", {"videoModel": "wan3.0-spicy-video"}) is None
    )


def test_seedance25_uncensored_selector_keeps_its_own_model_id() -> None:
    for tool_name, args in (
        ("generate_video", {}),
        ("generate_video", {"referenceImageIndices": [-1]}),
        ("video_to_video", {}),
        ("sound_to_video", {}),
    ):
        for selector in ("seedance2-5-uncensored", "seedance-2-5-uncensored"):
            resolved = ChatToolsApi._resolve_model(tool_name, {**args, "videoModel": selector})
            assert resolved == "seedance-2-5-uncensored", (tool_name, selector)

    definitions = {item["function"]["name"]: item for item in SogniTools.all}
    for tool_name in (
        "generate_video",
        "sound_to_video",
        "video_to_video",
        "extend_video",
        "replace_video_segment",
    ):
        enum = definitions[tool_name]["function"]["parameters"]["properties"]["videoModel"]["enum"]
        assert enum[enum.index("seedance2-5") + 1 : enum.index("seedance2-5") + 4] == [
            "seedance2-5-flash",
            "seedance2-5-flash-uncensored",
            "seedance2-5-uncensored",
        ], tool_name
    animate_photo = definitions["animate_photo"]["function"]["parameters"]["properties"]
    assert "seedance2-5-uncensored" not in animate_photo["videoModel"]["enum"]


def test_seedance26_selectors_keep_their_own_model_ids() -> None:
    family = {
        "seedance2-6": "seedance-2-6",
        "seedance2-6-flash": "seedance-2-6-flash",
        "seedance2-6-flash-uncensored": "seedance-2-6-flash-uncensored",
        # Uncensored ids never route to their moderated siblings.
        "seedance2-6-uncensored": "seedance-2-6-uncensored",
    }
    for tool_name, args in (
        ("generate_video", {}),
        ("generate_video", {"referenceImageIndices": [-1]}),
        ("video_to_video", {}),
        ("sound_to_video", {}),
    ):
        for selector, canonical in family.items():
            for requested in (selector, canonical):
                resolved = ChatToolsApi._resolve_model(tool_name, {**args, "videoModel": requested})
                assert resolved == canonical, (tool_name, requested)

    definitions = {item["function"]["name"]: item for item in SogniTools.all}
    for tool_name in (
        "generate_video",
        "sound_to_video",
        "video_to_video",
        "extend_video",
        "replace_video_segment",
    ):
        enum = definitions[tool_name]["function"]["parameters"]["properties"]["videoModel"]["enum"]
        start = enum.index("seedance2-5-uncensored") + 1
        assert enum[start : start + 4] == list(family), tool_name
    animate_photo = definitions["animate_photo"]["function"]["parameters"]["properties"]
    assert not any(selector in animate_photo["videoModel"]["enum"] for selector in family)


def test_hosted_tool_text_gives_seedance26_the_25_exports_and_durations() -> None:
    # Mirrors sogni-protocol's tool text: 2.6 has 2.5's MOV, last-frame export and 4-30 s.
    definitions = {item["function"]["name"]: item["function"] for item in SogniTools.all}
    for tool_name in (
        "generate_video",
        "animate_photo",
        "video_to_video",
        "sound_to_video",
        "extend_video",
    ):
        properties = definitions[tool_name]["parameters"]["properties"]
        for key in ("outputFormat", "returnLastFrame"):
            assert "Seedance 2.6" in properties[key]["description"], (tool_name, key)
    for tool_name, text in (
        ("animate_photo", "seedance2-5-uncensored, or any Seedance 2.6 selector."),
        ("generate_video", "4-30s on seedance2-5, seedance2-5-uncensored and Seedance 2.6"),
        ("sound_to_video", "Seedance 2.5/2.6 render up to 30s in one call"),
        ("extend_video", "Seedance 2.5/2.6 4-30s"),
    ):
        assert text in definitions[tool_name]["description"], tool_name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "size"),
    [
        ("seedance-2-6", (1280, 720)),
        ("seedance-2-6-uncensored", (1280, 720)),
        ("seedance-2-6-flash", (1280, 720)),
        ("seedance-2-6-flash-uncensored", (1280, 720)),
        # Existing defaults are unchanged.
        ("seedance-2-5", (768, 512)),
    ],
)
async def test_chat_tools_default_seedance26_to_720p(model_id: str, size: tuple[int, int]) -> None:
    class VideoProjects(FakeProjects):
        async def wait_for_models(self, _timeout: float) -> list[dict[str, Any]]:
            return [{"id": model_id, "media": "video", "workerCount": 4}]

    projects = VideoProjects()
    api = ChatToolsApi(projects)  # type: ignore[arg-type]
    call = tool_call("generate_video", json.dumps({"prompt": "Harbor", "videoModel": model_id}))

    assert (await api.execute(call))["success"] is True
    created = projects.created[0]
    assert created["modelId"] == model_id
    assert (created["width"], created["height"]) == size
    assert (created["fps"], created["duration"]) == (24, 5)


def test_seedance_mini_uncensored_selector_keeps_its_own_model_id() -> None:
    # Never seedance-2-0-mini or seedance-2-0, including on the sound and v2v
    # paths where the plain seedance2-mini selector does not stay on Mini.
    for tool_name, args in (
        ("generate_video", {}),
        ("generate_video", {"referenceImageIndices": [-1]}),
        ("video_to_video", {}),
        ("sound_to_video", {}),
    ):
        for selector in ("seedance2-mini-uncensored", "seedance-2-0-mini-uncensored"):
            resolved = ChatToolsApi._resolve_model(tool_name, {**args, "videoModel": selector})
            assert resolved == "seedance-2-0-mini-uncensored", (tool_name, selector)

    definitions = {item["function"]["name"]: item for item in SogniTools.all}
    for tool_name in (
        "generate_video",
        "sound_to_video",
        "video_to_video",
        "extend_video",
        "replace_video_segment",
    ):
        enum = definitions[tool_name]["function"]["parameters"]["properties"]["videoModel"]["enum"]
        assert enum[enum.index("seedance2-mini") + 1] == "seedance2-mini-uncensored", tool_name
    animate_photo = definitions["animate_photo"]["function"]["parameters"]["properties"]
    assert "seedance2-mini-uncensored" not in animate_photo["videoModel"]["enum"]


def test_minimax_h3_selectors_route_fasth3_and_balanced_without_moving_turbo() -> None:
    def t2v(selector: str) -> str | None:
        return ChatToolsApi._resolve_model("generate_video", {"videoModel": selector})

    def i2v(selector: str) -> str | None:
        return ChatToolsApi._resolve_model(
            "generate_video", {"videoModel": selector, "referenceImageIndices": [0]}
        )

    # Existing Turbo aliases must stay on LightX2V for compatibility.
    assert t2v("minimax-h3-turbo") == "minimax-h3-fl2va-fp8_t2v_turbo"
    assert i2v("minimax-h3-turbo") == "minimax-h3-fl2va-fp8_i2v_turbo"
    assert i2v("minimax-h3-flf2v-turbo") == "minimax-h3-fl2va-fp8_flf2v_turbo"

    # FastH3 is the separate FastVideo VSA four-step engine.
    assert t2v("minimax-h3-fasth3-turbo") == "minimax-h3-fastvideo-int8_t2v_turbo"
    assert t2v("minimax-h3-fasth3-t2v-turbo") == "minimax-h3-fastvideo-int8_t2v_turbo"
    assert i2v("minimax-h3-fasth3-turbo") == "minimax-h3-fastvideo-int8_i2v_turbo"
    assert i2v("minimax-h3-fasth3-flf2v-turbo") == "minimax-h3-fastvideo-int8_flf2v_turbo"

    # FastH3 Two-Stage is the same request delivered at twice the canvas.
    assert t2v("minimax-h3-fasth3-turbo-2stage") == "minimax-h3-fastvideo-int8_t2v_turbo_2stage"
    assert t2v("minimax-h3-fasth3-t2v-turbo-2stage") == "minimax-h3-fastvideo-int8_t2v_turbo_2stage"
    assert i2v("minimax-h3-fasth3-turbo-2stage") == "minimax-h3-fastvideo-int8_i2v_turbo_2stage"
    assert i2v("minimax-h3-fasth3-i2v-turbo-2stage") == "minimax-h3-fastvideo-int8_i2v_turbo_2stage"
    assert (
        i2v("minimax-h3-fasth3-flf2v-turbo-2stage")
        == "minimax-h3-fastvideo-int8_flf2v_turbo_2stage"
    )

    # Balanced is the 8-step tier.
    assert t2v("minimax-h3-balanced") == "minimax-h3-fl2va-fp8_t2v_balanced"
    assert i2v("minimax-h3-balanced") == "minimax-h3-fl2va-fp8_i2v_balanced"
    assert i2v("minimax-h3-flf2v-balanced") == "minimax-h3-fl2va-fp8_flf2v_balanced"
    assert t2v("minimax-h3-r2v-balanced") == "minimax-h3-ref2va-fp8_r2v_balanced"

    # Two-stage reference-to-video keeps its Standard or Balanced tier and, like
    # every R2V selector, resolves on both the text and the image-conditioned tables.
    assert t2v("minimax-h3-r2v-2stage") == "minimax-h3-ref2va-fp8_r2v_2stage"
    assert t2v("minimax-h3-r2v-balanced-2stage") == "minimax-h3-ref2va-fp8_r2v_balanced_2stage"
    assert i2v("minimax-h3-r2v-2stage") == "minimax-h3-ref2va-fp8_r2v_2stage"
    assert i2v("minimax-h3-r2v-balanced-2stage") == "minimax-h3-ref2va-fp8_r2v_balanced_2stage"

    # FastH3 Reference is the FastH3 tier's r2v (FastVideo's FastH3 Omni), on
    # both tables like every R2V selector.
    for resolve in (t2v, i2v):
        assert resolve("minimax-h3-fasth3-r2v-turbo") == "minimax-h3-fastvideo-omni-int8_r2v_turbo"
        assert (
            resolve("minimax-h3-fasth3-r2v-turbo-2stage")
            == "minimax-h3-fastvideo-omni-int8_r2v_turbo_2stage"
        )

    # t2v-only aliases must not leak into the image-conditioned table.
    assert i2v("minimax-h3-t2v-turbo") == "minimax-h3-t2v-turbo"
    assert i2v("minimax-h3-fasth3-t2v-turbo-2stage") == "minimax-h3-fasth3-t2v-turbo-2stage"


def test_minimax_h3_audio_guide_selectors_route_only_on_sound_to_video() -> None:
    for workflow in ("ia2v", "flfa2v", "a2v"):
        for suffix, id_suffix in (("", ""), ("-2stage", "_2stage")):
            selector = f"minimax-h3-fasth3-{workflow}-turbo{suffix}"
            model_id = f"minimax-h3-fastvideo-int8_{workflow}_turbo{id_suffix}"
            assert (
                ChatToolsApi._resolve_model("sound_to_video", {"videoModel": selector}) == model_id
            )
            # The image tools cannot supply the required referenceAudio.
            for tool_name, args in (
                ("generate_video", {"videoModel": selector}),
                ("generate_video", {"videoModel": selector, "referenceImageIndices": [0]}),
                ("video_to_video", {"videoModel": selector}),
            ):
                assert ChatToolsApi._resolve_model(tool_name, args) == selector


def test_hosted_two_stage_selectors_describe_the_delivered_canvas_classes() -> None:
    definitions = {item["function"]["name"]: item for item in SogniTools.all}
    for tool_name, selectors in (
        (
            "generate_video",
            ("minimax-h3-fasth3-turbo-2stage", "minimax-h3-fasth3-t2v-turbo-2stage"),
        ),
        (
            "animate_photo",
            ("minimax-h3-fasth3-i2v-turbo-2stage", "minimax-h3-fasth3-flf2v-turbo-2stage"),
        ),
    ):
        properties = definitions[tool_name]["function"]["parameters"]["properties"]
        assert "outputScale" not in properties
        video_model = properties["videoModel"]
        for selector in selectors:
            assert selector in video_model["enum"]
            assert f'"{selector}"' in properties["loras"]["description"]
        # targetResolution names the delivered class on the 544, 768 and 384 px canvases.
        for delivery in (
            "960x544 delivers 1920x1088",
            "1344x768 delivers 2688x1536",
            "672x384 delivers 1344x768",
        ):
            assert delivery in video_model["description"]


def test_hosted_generate_video_offers_the_fasth3_reference_selectors() -> None:
    definitions = {item["function"]["name"]: item for item in SogniTools.all}
    properties = definitions["generate_video"]["function"]["parameters"]["properties"]
    for selector in ("minimax-h3-fasth3-r2v-turbo", "minimax-h3-fasth3-r2v-turbo-2stage"):
        assert selector in properties["videoModel"]["enum"]
        assert f'"{selector}"' in properties["loras"]["description"]
    assert "MiniMax H3 FastH3 Reference" in properties["videoModel"]["description"]
    for tool_name in ("generate_video", "animate_photo"):
        video_model = definitions[tool_name]["function"]["parameters"]["properties"]["videoModel"]
        assert "FastH3 has no R2V mode" not in video_model["description"]


@pytest.mark.asyncio
async def test_hosted_tools_and_chat_execute_support_forecast_cache() -> None:
    definitions = {item["function"]["name"]: item for item in SogniTools.all}
    for tool_name in ("generate_video", "animate_photo", "video_to_video"):
        props = definitions[tool_name]["function"]["parameters"]["properties"]
        assert props["forecastCache"]["enum"] == ["off", "conservative", "standard"], tool_name

    projects = FakeProjects()
    projects.wait_for_models = AsyncMock(
        return_value=[
            {"id": "minimax-h3-fl2va-fp8_t2v", "media": "video", "workerCount": 1},
            {"id": "minimax-h3-ref2va-fp8_v2v_controlnet", "media": "video", "workerCount": 1},
        ]
    )
    api = ChatToolsApi(projects)

    # Omitted forecastCache is not added to project_params.
    res_plain = await api.execute(
        tool_call("generate_video", '{"prompt":"Snowy fox","videoModel":"minimax-h3-t2v"}')
    )
    assert res_plain["success"] is True
    assert "forecastCache" not in projects.created[-1]

    # Explicit forecastCache forwards on generate_video and video_to_video (both key styles).
    res_gen = await api.execute(
        tool_call(
            "generate_video",
            '{"prompt":"Snowy fox","videoModel":"minimax-h3-t2v","forecastCache":"conservative"}',
        )
    )
    assert res_gen["success"] is True
    assert projects.created[-1]["forecastCache"] == "conservative"

    res_v2v = await api.execute(
        tool_call(
            "video_to_video",
            '{"prompt":"Snowy fox","videoModel":"minimax-h3-control","forecast_cache":"standard"}',
        )
    )
    assert res_v2v["success"] is True
    assert projects.created[-1]["forecastCache"] == "standard"


def test_direct_hosted_tool_schemas_match_standalone_golden_fingerprints() -> None:
    def sdk_key_order(value: object) -> object:
        # Mirror the SDK's case-insensitive ordering for these ASCII schema keys.
        # Python's default puts "loraStrengths" before "loras"; the SDK does not.
        if isinstance(value, dict):
            return {
                key: sdk_key_order(child)
                for key, child in sorted(value.items(), key=lambda item: item[0].casefold())
            }
        if isinstance(value, list):
            return [sdk_key_order(child) for child in value]
        return value

    fixture_path = Path(__file__).parent / "fixtures" / "hosted-tool-alias-parity.generated.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    definitions = {item["function"]["name"]: item for item in SogniTools.all}

    for vector in fixture["tools"]:
        definition = definitions[vector["hostedToolName"]]
        parameters = definition["function"].get("parameters", {})
        value = {"name": definition["function"]["name"], "parameters": parameters}
        serialized = json.dumps(
            sdk_key_order(value),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        fingerprint = hashlib.sha256(serialized.encode()).hexdigest()
        properties = parameters.get("properties", {})

        assert fingerprint == vector["hostedSchemaSha256"], vector["hostedToolName"]
        assert parameters.get("required", []) == vector["hostedRequired"]
        assert list(properties) == vector["hostedPropertyNames"]
        for alias in vector["argumentAliasTargets"] + vector["mediaAliasTargets"]:
            assert alias in properties, f"{vector['hostedToolName']} is missing {alias}"


@pytest.mark.asyncio
async def test_normalize_vision_messages_inlines_local_png_without_mutating_input(
    tmp_path: Path,
) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\npytest")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is here?"},
                {"type": "image_url", "image_url": {"url": str(image), "detail": "low"}},
            ],
        }
    ]

    result = await normalize_vision_messages(messages)

    assert result is not messages
    assert result[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert result[0]["content"][1]["image_url"]["detail"] == "low"
    assert messages[0]["content"][1]["image_url"]["url"] == str(image)


@pytest.mark.asyncio
async def test_normalize_vision_messages_enforces_type_and_count_limits(
    tmp_path: Path,
) -> None:
    invalid = tmp_path / "image.bmp"
    invalid.write_bytes(b"BMnot-supported")
    with pytest.raises(ValueError, match="PNG and JPEG"):
        await normalize_vision_messages(
            [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": str(invalid)}}],
                }
            ]
        )

    parts = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}} for _ in range(21)
    ]
    with pytest.raises(ValueError, match="maximum of 20"):
        await normalize_vision_messages([{"role": "user", "content": parts}])


def test_durable_chat_run_media_must_use_external_urls() -> None:
    assert_chat_run_external_media(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://cdn.example/input.png"},
                        }
                    ],
                }
            ],
            "mediaReferences": [{"url": "http://cdn.example/reference.png"}],
            "mediaContext": {"images": ["https://cdn.example/context.png"]},
        }
    )

    with pytest.raises(ValueError) as raised:
        assert_chat_run_external_media(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,AA=="},
                            }
                        ],
                    }
                ],
                "media_references": [{"url": "/tmp/input.png", "data_uri": "data:x"}],
                "media_context": {"uploadedVideos": ["file:///tmp/video.mp4"]},
            }
        )

    message = str(raised.value)
    assert "messages[0].content[0].image_url.url" in message
    assert "mediaReferences[0].url" in message
    assert "mediaReferences[0].dataUri" in message
    assert "mediaContext.uploadedVideos[0]" in message


@pytest.mark.asyncio
async def test_chat_stream_accumulates_chunks_tool_calls_and_final_metadata() -> None:
    stream = ChatStream("job-1")
    chunks = [
        {
            "content": "Hello ",
            "role": "assistant",
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call-1",
                    "function": {"name": "generate_image", "arguments": '{"prompt":'},
                }
            ],
        },
        {
            "content": "world",
            "finishReason": "tool_calls",
            "tool_calls": [
                {"index": 0, "function": {"arguments": '"moon"}'}},
            ],
        },
    ]
    for chunk in chunks:
        stream._push_chunk(chunk)
    stream._complete(
        123,
        {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        worker_name="worker-1",
        cost={"costInUSD": "0.01"},
    )

    yielded = [chunk async for chunk in stream]
    result = await stream.wait()

    assert yielded == chunks
    assert stream.content == "Hello world"
    assert stream.worker_name == stream.workerName == "worker-1"
    assert (
        stream.tool_calls
        == stream.toolCalls
        == [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "generate_image", "arguments": '{"prompt":"moon"}'},
            }
        ]
    )
    assert result == stream.final_result == stream.finalResult
    assert result["finishReason"] == "tool_calls"
    assert result["timeTaken"] == 123
    assert result["cost"] == {"costInUSD": "0.01"}


@pytest.mark.asyncio
async def test_failed_chat_stream_consistently_raises_for_waiters_and_iterators() -> None:
    stream = ChatStream("job-error")
    error = ChatJobError("denied", code=4081, job_id="job-error")
    stream._push_chunk({"content": "discarded"})
    stream._fail(error)

    with pytest.raises(ChatJobError) as waited:
        await stream.wait()
    with pytest.raises(ChatJobError) as first:
        await stream.__anext__()
    with pytest.raises(ChatJobError) as second:
        await asyncio.wait_for(stream.__anext__(), timeout=0.1)

    assert waited.value is first.value is second.value is error
    assert stream.tool_calls == []
    assert stream.final_result is None


@pytest.mark.asyncio
async def test_socket_completion_serializes_aliases_and_emits_stream_lifecycle() -> None:
    socket = FakeSocket()
    api = ChatApi(FakeClient(socket=socket), FakeProjects())
    tokens: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    states: list[dict[str, Any]] = []
    api.on("token", tokens.append)
    api.on("completed", completed.append)
    api.on("jobState", states.append)

    stream = await api.completions.create(
        model="model-1",
        messages=[{"role": "user", "content": "Hello"}],
        stream=True,
        max_tokens=128,
        top_p=0.8,
        safe_content_filter=False,
        billing_mode="subscription",
        think=False,
        sogni_tools="rich",
        response_format={"type": "json_object"},
    )

    assert isinstance(stream, ChatStream)
    request = socket.sent[0]
    job_id = request["data"]["jobID"]
    assert request["type"] == "llmJobRequest"
    assert request["data"] == {
        "jobID": job_id,
        "type": "llm",
        "model": "model-1",
        "messages": [{"role": "user", "content": "Hello"}],
        "appSource": "pytest-chat",
        "max_tokens": 128,
        "top_p": 0.8,
        "stream": True,
        "safeContentFilter": False,
        "billingMode": "subscription",
        "sogni_tools": "creative-tools",
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
    }

    socket.emit(
        "jobState",
        {"jobID": job_id, "type": "assigned", "workerName": "worker-a"},
    )
    socket.emit("jobTokens", {"jobID": job_id, "content": "Hi"})
    socket.emit(
        "llmJobResult",
        {
            "jobID": job_id,
            "timeTaken": 9,
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "workerName": "worker-final",
            "cost": {"costInToken": "0.2"},
        },
    )

    assert [chunk async for chunk in stream] == [tokens[0]]
    assert (await stream.wait())["content"] == "Hi"
    assert stream.worker_name == "worker-final"
    assert completed == [stream.final_result]
    assert states == [
        {
            "jobID": job_id,
            "type": "assigned",
            "workerName": "worker-a",
            "queuePosition": None,
            "modelId": None,
            "estimatedCost": None,
        }
    ]


@pytest.mark.asyncio
async def test_non_streaming_completion_resolves_from_socket_and_preserves_typed_error() -> None:
    socket = FakeSocket()
    api = ChatApi(FakeClient(socket=socket), FakeProjects())

    success_task = asyncio.create_task(
        api.completions.create(model="model-1", messages=[{"role": "user", "content": "Hello"}])
    )
    await asyncio.sleep(0)
    success_id = socket.sent[-1]["data"]["jobID"]
    socket.emit("jobTokens", {"jobID": success_id, "content": "Done"})
    socket.emit("llmJobResult", {"jobID": success_id, "timeTaken": 4})
    assert (await success_task)["content"] == "Done"

    failure_task = asyncio.create_task(
        api.completions.create(model="model-1", messages=[{"role": "user", "content": "Again"}])
    )
    await asyncio.sleep(0)
    failure_id = socket.sent[-1]["data"]["jobID"]
    socket.emit(
        "llmJobError",
        {
            "jobID": failure_id,
            "error": "subscription",
            "error_code": "4081",
            "error_message": "Upgrade required",
            "subscriptionLimit": True,
            "requiredPlans": ["unlimited"],
            "feature": "creative_tools",
        },
    )
    with pytest.raises(ChatJobError) as raised:
        await failure_task

    assert raised.value.code == "4081"
    assert raised.value.error_type == "subscription"
    assert raised.value.job_id == failure_id
    assert raised.value.subscription_limit is True
    assert raised.value.required_plans == ["unlimited"]


@pytest.mark.asyncio
async def test_chat_model_updates_waiting_and_estimation_match_javascript_encoding() -> None:
    quote_response = {
        "quote": {
            "costInUSD": 0.1,
            "costInSogni": 1,
            "costInSpark": 2,
            "costInToken": 2,
            "inputTokens": 10,
            "outputTokens": 8192,
        }
    }
    socket = FakeSocket([quote_response])
    api = ChatApi(FakeClient(socket=socket), FakeProjects())
    wait = asyncio.create_task(api.wait_for_models(timeout=0.5))
    await asyncio.sleep(0)
    socket.emit(
        "swarmLLMModels",
        {
            "legacy": 3,
            "model/α": {
                "workers": 2,
                "maxOutputTokens": {"default": 4096, "thinkingComplexDefault": 8192},
            },
        },
    )

    models = await wait
    assert models["legacy"] == {"workers": 3}
    models["legacy"]["workers"] = 99
    assert api.models["legacy"]["workers"] == 3

    messages = [{"role": "user", "content": "Moon 🌙"}]
    result = await api.estimate_cost(
        model="model/α",
        messages=messages,
        token_type="spark",
        think=True,
        task_profile="reasoning",
    )

    compact_json = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    javascript_length = len(compact_json.encode("utf-16-le")) // 2
    expected_input_tokens = (javascript_length + 3) // 4
    expected_path = "/api/v1/job-llm/estimate/" + "/".join(
        ["spark", quote("model/α", safe=""), str(expected_input_tokens), "8192"]
    )
    assert socket.gets == [{"path": expected_path, "params": None}]
    assert result == {
        "costInUSD": 0.1,
        "costInSogni": 1,
        "costInSpark": 2,
        "costInToken": 2,
        "inputTokens": 10,
        "outputTokens": 8192,
    }


@pytest.mark.asyncio
async def test_hosted_completion_maps_python_names_and_preserves_false_values() -> None:
    response = {"id": "chat-1", "choices": []}
    rest = FakeRest([response])
    api = ChatApi(FakeClient(rest=rest), FakeProjects())

    result = await api.hosted.create(
        model="hosted-model",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=32,
        top_p=0.5,
        token_type="spark",
        billing_mode="subscription",
        sogni_tools="rich",
        safe_content_filter=False,
        task_profile="coding",
        think=False,
        response_format={"type": "json_object"},
    )

    assert result is response
    call = rest.calls[0]
    assert call["path"] == "/v1/chat/completions"
    assert call["timeout"] == 300
    assert call["body"]["app_source"] == "pytest-chat"
    assert call["body"]["max_tokens"] == 32
    assert call["body"]["top_p"] == 0.5
    assert call["body"]["token_type"] == "spark"
    assert call["body"]["billingMode"] == "subscription"
    assert call["body"]["sogni_tools"] == "creative-tools"
    assert call["body"]["safe_content_filter"] is False
    assert call["body"]["task_profile"] == "coding"
    assert call["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert call["body"]["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_hosted_completion_converts_recognized_api_errors_only() -> None:
    recognized = ApiError(
        402,
        {
            "error": {
                "message": "Upgrade required",
                "type": "subscription_error",
                "code": "4081",
                "subscription": {
                    "subscriptionLimit": True,
                    "requiredPlans": ["unlimited"],
                    "feature": "hosted_tools",
                },
            }
        },
    )
    generic = ApiError(500, {"message": "upstream unavailable"})
    rest = FakeRest([recognized, generic])
    api = ChatApi(FakeClient(rest=rest), FakeProjects())
    params = {"model": "model", "messages": [{"role": "user", "content": "Hi"}]}

    with pytest.raises(ChatJobError) as raised:
        await api.hosted.create(params)
    assert raised.value.status == 402
    assert raised.value.code == "4081"
    assert raised.value.subscription_limit is True
    assert raised.value.required_plans == ["unlimited"]
    assert raised.value.retry_after is None
    assert raised.value.details is None

    with pytest.raises(ApiError) as reraised:
        await api.hosted.create(params)
    assert reraised.value is generic


@pytest.mark.asyncio
async def test_durable_run_requests_use_canonical_wire_fields_and_encoded_ids() -> None:
    created = {"id": "run / one", "status": "queued"}
    fetched = {**created, "status": "running"}
    canceled = {**created, "status": "cancelled"}
    confirmed = {**created, "status": "running", "confirmed": True}
    rest = FakeRest(
        [
            {"data": {"run": created}},
            {"data": {"run": fetched}},
            {"data": {"run": canceled}},
            {"data": {"run": confirmed}},
        ]
    )
    api = ChatApi(FakeClient(rest=rest), FakeProjects())

    result = await api.runs.create(
        messages=[{"role": "user", "content": "Create it"}],
        media_references=[{"url": "https://cdn.example/input.png"}],
        media_context={"images": ["https://cdn.example/context.png"]},
        max_estimated_capacity_units=12,
        confirm_cost=False,
        session_id="session-1",
        client_message_id="message-1",
        token_type="spark",
        billing_mode="subscription",
        runtime_config={"qualityTier": "fast"},
        idempotency_key="idem-1",
    )
    assert result is created
    assert await api.runs.get("run / one") is fetched
    assert await api.runs.cancel("run / one", "user request") is canceled
    assert (
        await api.runs.confirmCost(
            "run / one",
            tool_call_id="tool-1",
            decision="confirm",
            overrides={"number_of_variations": 2},
            reason="approved",
        )
        is confirmed
    )

    create_call = rest.calls[0]
    assert create_call["path"] == "/v1/chat/runs"
    assert create_call["headers"] == {"Idempotency-Key": "idem-1"}
    assert {key: value for key, value in create_call["body"].items() if value is not None} == {
        "messages": [{"role": "user", "content": "Create it"}],
        "media_references": [{"url": "https://cdn.example/input.png"}],
        "media_context": {"images": ["https://cdn.example/context.png"]},
        "max_estimated_capacity_units": 12,
        "confirm_cost": False,
        "session_id": "session-1",
        "client_message_id": "message-1",
        "token_type": "spark",
        "billing_mode": "subscription",
        "app_source": "pytest-chat",
        "runtime_config": {"qualityTier": "fast"},
    }
    encoded = "run%20%2F%20one"
    assert rest.calls[1]["path"] == f"/v1/chat/runs/{encoded}"
    assert rest.calls[2]["path"] == f"/v1/chat/runs/{encoded}/cancel"
    assert rest.calls[2]["body"] == {"reason": "user request"}
    assert rest.calls[3]["path"] == f"/v1/chat/runs/{encoded}/confirm-cost"
    assert rest.calls[3]["body"] == {
        "tool_call_id": "tool-1",
        "decision": "confirm",
        "overrides": {"number_of_variations": 2},
        "reason": "approved",
    }
    assert rest.calls[3]["headers"] is None


_COST_APPROVAL_PREVIEW = {
    "totalEstimatedCapacityUnits": 42.5,
    "tokenType": "spark",
    "validityUntil": "2026-09-16T20:05:00.000Z",
    "perToolBreakdown": [
        {"toolCallId": "call-1", "toolName": "generate_video", "capacityUnits": 42.5}
    ],
}


def _sent_fields(call: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in call["body"].items() if value is not None}


@pytest.mark.asyncio
async def test_durable_run_confirm_cost_sends_accepted_preview_and_idempotency_key() -> None:
    running = {"runId": "run / 1", "status": "running"}
    rest = FakeRest([{"data": {"run": running}}])
    api = ChatApi(FakeClient(rest=rest), FakeProjects())

    result = await api.runs.confirm_cost(
        "run / 1",
        tool_call_id="call-1",
        decision="confirm",
        accepted_cost_preview=_COST_APPROVAL_PREVIEW,
        overrides={"duration": 5},
        reason="approved in modal",
        idempotency_key="confirm-call-1",
    )

    assert result is running
    assert len(rest.calls) == 1, "confirm must not read the run to find a preview"
    call = rest.calls[0]
    assert call["method"] == "POST"
    assert call["path"] == "/v1/chat/runs/run%20%2F%201/confirm-cost"
    assert call["headers"] == {"Idempotency-Key": "confirm-call-1"}
    assert _sent_fields(call) == {
        "tool_call_id": "call-1",
        "decision": "confirm",
        "acceptedCostPreview": _COST_APPROVAL_PREVIEW,
        "overrides": {"duration": 5},
        "reason": "approved in modal",
    }


@pytest.mark.asyncio
async def test_durable_run_confirm_cost_accepts_js_style_names_and_mapping_preview() -> None:
    rest = FakeRest([{"data": {"run": {"status": "running"}}}])
    api = ChatApi(FakeClient(rest=rest), FakeProjects())

    await api.runs.confirmCost(
        "run-2",
        {
            "toolCallId": "call-2",
            "decision": "confirm",
            "acceptedCostPreview": MappingProxyType(dict(_COST_APPROVAL_PREVIEW)),
            "idempotencyKey": "confirm-call-2",
        },
    )

    call = rest.calls[0]
    assert call["headers"] == {"Idempotency-Key": "confirm-call-2"}
    assert isinstance(call["body"]["acceptedCostPreview"], dict)
    assert _sent_fields(call) == {
        "tool_call_id": "call-2",
        "decision": "confirm",
        "acceptedCostPreview": _COST_APPROVAL_PREVIEW,
    }


@pytest.mark.asyncio
async def test_durable_run_cancel_cost_needs_no_preview() -> None:
    rest = FakeRest([{"data": {"run": {"status": "running"}}}])
    api = ChatApi(FakeClient(rest=rest), FakeProjects())

    await api.runs.confirm_cost("run-3", tool_call_id="call-3", decision="cancel")

    call = rest.calls[0]
    assert call["headers"] is None
    assert _sent_fields(call) == {"tool_call_id": "call-3", "decision": "cancel"}


@pytest.mark.asyncio
async def test_rest_chat_errors_keep_the_servers_wait_and_details() -> None:
    # An OpenAI-style envelope becomes a ChatJobError; a plain Sogni error body
    # stays an ApiError. Either way the caller must still see how long to wait.
    enveloped = ApiError(
        429,
        {
            "error": {"message": "Slow down", "type": "rate_limit_error", "code": "126"},
            "retryAfter": 20,
            "details": {"scope": "account"},
        },
    )
    plain = ApiError(
        429,
        {"status": "error", "errorCode": 126, "message": "Chat run start rate limit exceeded."},
        "1800",
    )
    rest = FakeRest([enveloped, plain])
    api = ChatApi(FakeClient(rest=rest), FakeProjects())

    with pytest.raises(ChatJobError) as converted:
        await api.hosted.create({"model": "model", "messages": [{"role": "user", "content": "Hi"}]})
    with pytest.raises(ApiError) as passed_through:
        await api.runs.confirm_cost("run-5", tool_call_id="call-5", decision="cancel")

    assert converted.value.status == 429
    assert converted.value.retry_after == converted.value.retryAfter == 20
    assert converted.value.details == {"scope": "account"}
    assert passed_through.value is plain
    assert passed_through.value.retry_after == 1800


@pytest.mark.asyncio
async def test_durable_run_confirm_without_preview_surfaces_server_rejection() -> None:
    rejection = ApiError(
        400,
        {"status": "error", "message": 'acceptedCostPreview is required for decision="confirm"'},
    )
    rest = FakeRest([rejection])
    api = ChatApi(FakeClient(rest=rest), FakeProjects())

    with pytest.raises(ApiError) as raised:
        await api.runs.confirm_cost("run-4", tool_call_id="call-4", decision="confirm")

    assert raised.value.status == 400
    assert "acceptedCostPreview is required" in str(raised.value)
    assert len(rest.calls) == 1, "the client must not fetch and accept a preview on its own"
    assert "acceptedCostPreview" not in rest.calls[0]["body"]


@pytest.mark.asyncio
async def test_durable_run_sse_honors_zero_resume_id_and_skips_status_frames() -> None:
    rest = FakeRest(
        stream_lines=[
            "id: 1",
            "event: run_status",
            'data: {"type":"run_running","sequence":1}',
            "",
            "id: 2",
            "event: tool_started",
            'data: {"type":"tool_started","sequence":2}',
            "",
            # No final blank line: EOF processing must apply the same event filter.
            "event: run_status",
            'data: {"type":"run_completed","sequence":3}',
        ]
    )
    api = ChatApi(FakeClient(rest=rest), FakeProjects())

    events = [
        event
        async for event in api.runs.stream_events(
            "run / one",
            last_event_id=0,
        )
    ]

    assert events == [{"type": "tool_started", "sequence": 2}]
    assert rest.calls == [
        {
            "method": "STREAM",
            "path": "/v1/chat/runs/run%20%2F%20one/events/stream",
            "params": None,
            "headers": {"Accept": "text/event-stream", "Last-Event-ID": "0"},
            "timeout": None,
        }
    ]


@pytest.mark.asyncio
async def test_chat_tools_execute_all_routes_progress_with_python_alias() -> None:
    projects = FakeProjects()
    api = ChatToolsApi(projects)  # type: ignore[arg-type]
    updates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    call = tool_call(arguments='{"prompt":"Moon","number_of_variations":2}')

    results = await api.execute_all(
        [call],
        on_tool_progress=lambda current, progress: updates.append((current, progress)),
        token_type="spark",
    )

    assert results == [
        {
            "toolCallId": "call-1",
            "toolName": "generate_image",
            "success": True,
            "resultUrls": ["https://cdn.example/result.png"],
            "content": json.dumps(
                {
                    "success": True,
                    "media_type": "image",
                    "urls": ["https://cdn.example/result.png"],
                    "model": "image-fast",
                    "prompt": "Moon",
                }
            ),
        }
    ]
    assert projects.created == [
        {
            "type": "image",
            "modelId": "image-fast",
            "positivePrompt": "Moon",
            "numberOfMedia": 2,
            "tokenType": "spark",
        }
    ]
    assert [progress["status"] for _, progress in updates] == [
        "creating",
        "queued",
        "processing",
        "completed",
    ]
    assert all(current is call for current, _ in updates)


@pytest.mark.asyncio
async def test_chat_tools_forward_seedance_export_options_and_report_last_frames() -> None:
    class VideoProjects(FakeProjects):
        async def wait_for_models(self, _timeout: float) -> list[dict[str, Any]]:
            return [{"id": "seedance-2-5", "media": "video", "workerCount": 4}]

    projects = VideoProjects()
    projects.project.jobs = [
        SimpleNamespace(last_frame_url="https://cdn.example/last-1.png"),
        SimpleNamespace(last_frame_url=None),
    ]
    api = ChatToolsApi(projects)  # type: ignore[arg-type]
    call = tool_call(
        "generate_video",
        '{"prompt":"Harbor at dusk","outputFormat":"mov","returnLastFrame":true}',
    )

    result = await api.execute(call)

    assert result["success"] is True
    created = projects.created[0]
    assert created["outputFormat"] == "mov"
    assert created["returnLastFrame"] is True
    assert json.loads(result["content"])["lastFrameUrls"] == [
        "https://cdn.example/last-1.png",
        None,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("selector", "model_id", "label"),
    (
        ("minimax-h3-r2v-prism", "minimax-h3-prism-int8_r2v", "MiniMax H3 Prism"),
        ("minimax-h3-r2v-prism-2stage", "minimax-h3-prism-int8_r2v_2stage", "MiniMax H3 Prism"),
        (
            "minimax-h3-r2v-singularity-v3",
            "minimax-h3-singularity-v3-int8_r2v",
            "MiniMax H3 Singularity V3",
        ),
        (
            "minimax-h3-r2v-singularity-v3-2stage",
            "minimax-h3-singularity-v3-int8_r2v_2stage",
            "MiniMax H3 Singularity V3",
        ),
    ),
)
async def test_chat_tools_respect_explicit_prism_and_keep_it_out_of_automatic_selection(
    selector: str,
    model_id: str,
    label: str,
) -> None:
    class VideoProjects(FakeProjects):
        async def wait_for_models(self, _timeout: float) -> list[dict[str, Any]]:
            return [
                {"id": "minimax-h3-prism-int8_r2v", "media": "video", "workerCount": 9},
                {"id": "minimax-h3-prism-int8_r2v_2stage", "media": "video", "workerCount": 8},
                {"id": "minimax-h3-singularity-v3-int8_r2v", "media": "video", "workerCount": 12},
                {
                    "id": "minimax-h3-singularity-v3-int8_r2v_2stage",
                    "media": "video",
                    "workerCount": 11,
                },
                {"id": "minimax-h3-ref2va-fp8_r2v_balanced", "media": "video", "workerCount": 1},
            ]

    projects = VideoProjects()
    api = ChatToolsApi(projects)  # type: ignore[arg-type]
    # Both text-video and image-video selectors resolve the requested model.
    assert ChatToolsApi._resolve_model("generate_video", {"videoModel": selector}) == model_id
    assert (
        ChatToolsApi._resolve_model(
            "generate_video", {"videoModel": selector, "referenceImageIndices": [0]}
        )
        == model_id
    )
    call = tool_call(
        "generate_video",
        json.dumps(
            {
                "prompt": "A harbor at dusk",
                "videoModel": selector,
                "width": 960,
                "height": 544,
                "referenceImageIndices": [0],
            }
        ),
    )
    refused_filter = await api.execute(call, reference_image="harbor.png")
    assert not refused_filter["success"]
    assert (
        json.loads(refused_filter["content"])["error"]
        == f"{label} requires the Sensitive Content Filter off."
    )
    assert projects.created == []
    assert (await api.execute(call, safe_content_filter=False, reference_image="harbor.png"))[
        "success"
    ]
    assert projects.created[0]["modelId"] == model_id
    assert projects.created[0]["referenceImage"] == "harbor.png"
    assert projects.created[0]["disableNSFWFilter"] is True
    assert (projects.created[0]["width"], projects.created[0]["height"]) == (960, 544)
    default_call = tool_call("generate_video", '{"prompt":"A harbor at dusk"}')
    assert (await api.execute(default_call))["success"]
    assert projects.created[1]["modelId"] == "minimax-h3-ref2va-fp8_r2v_balanced"

    # When the requested mature H3 model is unavailable, refuse with model-accurate error text
    # instead of falling back to another R2V model.
    class UnavailableVideoProjects(FakeProjects):
        async def wait_for_models(self, _timeout: float) -> list[dict[str, Any]]:
            return [
                {"id": "minimax-h3-ref2va-fp8_r2v", "media": "video", "workerCount": 5},
                {"id": "minimax-h3-ref2va-fp8_r2v_balanced", "media": "video", "workerCount": 1},
            ]

    unavailable_projects = UnavailableVideoProjects()
    unavailable_api = ChatToolsApi(unavailable_projects)  # type: ignore[arg-type]
    refused_unavail = await unavailable_api.execute(
        call, safe_content_filter=False, reference_image="harbor.png"
    )
    assert not refused_unavail["success"]
    assert (
        json.loads(refused_unavail["content"])["error"]
        == f"The requested {label} model is unavailable."
    )
    assert unavailable_projects.created == []

    # Without an exported frame the tool result keeps its previous shape.
    projects.project.jobs = [SimpleNamespace(last_frame_url=None)]
    plain = await api.execute(tool_call("generate_video", '{"prompt":"Harbor at dusk"}'))
    assert "returnLastFrame" not in projects.created[1]
    assert "lastFrameUrls" not in json.loads(plain["content"])


def test_flux3_image_klein_selectors_route_on_generate_and_edit() -> None:
    for tool_name in ("generate_image", "edit_image"):
        for selector in ("flux-3-klein", "flux3-klein", "FLUX 3 Image Klein"):
            resolved = ChatToolsApi._resolve_model(tool_name, {"model": selector})
            assert resolved == "flux3_image_klein_sd_int8_convrot"


def test_moss_image_selectors_only_route_to_generation() -> None:
    for selector in ("moss-image", "MOSS Image SFT"):
        assert (
            ChatToolsApi._resolve_model("generate_image", {"model": selector})
            == "moss_image_sft_int8_convrot"
        )
        assert (
            ChatToolsApi._resolve_model("edit_image", {"model": selector})
            != "moss_image_sft_int8_convrot"
        )
    assert (
        ChatToolsApi._resolve_model("generate_image", {"model": "moss-image-8step"})
        == "moss_image_sft_dmd8_int8_convrot"
    )
    assert (
        ChatToolsApi._resolve_model("edit_image", {"model": "moss-image-8step"})
        != "moss_image_sft_dmd8_int8_convrot"
    )


@pytest.mark.asyncio
async def test_chat_tools_generate_music_defaults_to_minimax_music3() -> None:
    class MusicProjects(FakeProjects):
        def __init__(self, models: list[dict[str, Any]]) -> None:
            super().__init__()
            self.models = models

        async def wait_for_models(self, _timeout: float) -> list[dict[str, Any]]:
            return self.models

    pool = [
        {"id": "ace_step_1.5_xl_turbo", "media": "audio", "workerCount": 30},
        {"id": "minimax_music3", "media": "audio", "workerCount": 1},
        {"id": "qwen3_tts_1.7b_custom_voice_bf16", "media": "audio", "workerCount": 50},
    ]
    projects = MusicProjects(pool)
    api = ChatToolsApi(projects)  # type: ignore[arg-type]
    arguments = '{"prompt":"Warm lo-fi hip hop at 84 BPM in A minor","bpm":84,"keyscale":"A minor"}'

    # No model named: MiniMax Music 3, whatever the worker counts, without
    # the ACE-Step-only tempo and key controls.
    result = await api.execute(tool_call("generate_music", arguments))
    assert result["success"] is True
    assert projects.created[0]["modelId"] == "minimax_music3"
    assert "bpm" not in projects.created[0]
    assert "keyscale" not in projects.created[0]

    # ACE-Step named explicitly stays available, with its controls.
    named = json.loads(arguments) | {"model": "ace_step_1.5_xl_turbo"}
    await api.execute(tool_call("generate_music", json.dumps(named)))
    assert projects.created[1]["modelId"] == "ace_step_1.5_xl_turbo"
    assert projects.created[1]["bpm"] == 84
    assert projects.created[1]["keyscale"] == "A minor"

    # Without Music 3 online the next music model is ACE-Step XL Turbo, never speech.
    no_music3 = MusicProjects([model for model in pool if model["id"] != "minimax_music3"])
    await ChatToolsApi(no_music3).execute(tool_call("generate_music", arguments))  # type: ignore[arg-type]
    assert no_music3.created[0]["modelId"] == "ace_step_1.5_xl_turbo"

    # No model named and longer than Music 3's 300 s ceiling: ACE-Step, which renders up to 600 s.
    long_track = json.loads(arguments) | {"duration": 420}
    await api.execute(tool_call("generate_music", json.dumps(long_track)))
    assert projects.created[2]["modelId"] == "ace_step_1.5_xl_turbo"
    assert projects.created[2]["duration"] == 420

    # Only a speech model online: a song request fails instead of being read aloud.
    speech_only = MusicProjects([pool[2]])
    refused = await ChatToolsApi(speech_only).execute(  # type: ignore[arg-type]
        tool_call("generate_music", arguments)
    )
    assert refused["success"] is False
    assert "No compatible audio models" in refused["content"]
    assert speech_only.created == []


@pytest.mark.asyncio
async def test_chat_tools_reject_non_sogni_calls_or_route_custom_handler() -> None:
    api = ChatToolsApi(FakeProjects())  # type: ignore[arg-type]
    custom = tool_call("lookup_weather", '{"city":"Paris"}')

    with pytest.raises(ValueError, match="Not a Sogni tool"):
        await api.execute(custom)

    handled = await api.execute_all(
        [custom], on_tool_call=lambda _call: asyncio.sleep(0, result="sunny")
    )
    assert handled == [
        {
            "toolCallId": "call-1",
            "toolName": "lookup_weather",
            "success": True,
            "resultUrls": [],
            "content": "sunny",
        }
    ]


@pytest.mark.asyncio
async def test_chat_wait_for_models_times_out_and_removes_listener() -> None:
    api = ChatApi(FakeClient(), FakeProjects())

    with pytest.raises(TimeoutError, match="Timeout waiting for LLM models"):
        await api.waitForModels(timeout=0.01)

    assert "modelsUpdated" not in api._listeners


# Socket LLM streams across a transport drop (mirrors sogni-client
# scripts/check-chat-transport-recovery.cjs).
#
# A socket deploy refunds every in-flight LLM job and closes the socket; the
# `llmJobError` it sends first is best-effort. A plain network blip is different:
# the server keeps the job for 30 s and rebinds it when the same app-id
# reconnects. The SDK must never leave a stream waiting forever, must keep a
# stream the server rebound, and must mark connection failures as retryable so
# apps can re-issue the request.


def transport_harness(
    *, grace_seconds: float = 0.06, send_error: Exception | None = None
) -> tuple[ChatApi, FakeSocket, FakeClient]:
    socket = FakeSocket()
    if send_error is not None:

        async def failing_send(_message_type: str, _data: Any) -> None:
            raise send_error

        socket.send = failing_send  # type: ignore[method-assign]
    client = FakeClient(socket=socket)
    chat = ChatApi(client, FakeProjects())  # type: ignore[arg-type]
    chat._transport_tuning["grace_seconds"] = grace_seconds
    return chat, socket, client


async def open_stream(chat: ChatApi, socket: FakeSocket) -> tuple[ChatStream, str]:
    stream = await chat.completions.create(
        model="qwen", messages=[{"role": "user", "content": "hello"}], stream=True
    )
    return stream, socket.sent[-1]["data"]["jobID"]


async def drain(stream: ChatStream) -> str:
    content = ""
    async for chunk in stream:
        content += chunk["content"]
    return content


@pytest.mark.asyncio
async def test_stream_fails_retryably_when_reconnect_does_not_list_the_job() -> None:
    # Socket restarted: the reconnect handshake does not list the job, so the
    # stream fails at once with a retryable error instead of hanging.
    chat, socket, client = transport_harness(grace_seconds=10)
    stream, job_id = await open_stream(chat, socket)
    socket.emit("jobTokens", {"jobID": job_id, "content": "partial "})
    pending = asyncio.create_task(drain(stream))
    client.emit("connecting", {"network": "fast"})
    client.emit("connected", {"network": "fast"})
    socket.emit("authenticated", {"clientType": "artist", "activeLLMJobIDs": []})

    with pytest.raises(ChatJobError) as raised:
        await asyncio.wait_for(pending, 1)

    assert raised.value.error_type == "transport_lost"
    assert raised.value.errorType == "transport_lost"
    assert raised.value.retryable is True
    assert is_retryable_chat_error(raised.value) is True
    assert chat._transport_grace_timer is None, "no timer left behind"


@pytest.mark.asyncio
async def test_stream_rebound_inside_the_server_grace_keeps_going() -> None:
    # Network blip inside the server's grace: the job is listed (ids compare
    # case-insensitively), so the stream keeps going and completes normally.
    chat, socket, client = transport_harness(grace_seconds=0.03)
    stream, job_id = await open_stream(chat, socket)
    pending = asyncio.create_task(drain(stream))
    socket.emit("jobTokens", {"jobID": job_id, "content": "a"})
    client.emit("connecting", {"network": "fast"})
    client.emit("connected", {"network": "fast"})
    socket.emit("authenticated", {"clientType": "artist", "activeLLMJobIDs": [job_id.lower()]})
    await asyncio.sleep(0.06)
    socket.emit("jobTokens", {"jobID": job_id, "content": "b"})
    socket.emit("llmJobResult", {"jobID": job_id, "timeTaken": 1})

    assert await asyncio.wait_for(pending, 1) == "ab", "rebound stream delivers the rest"


@pytest.mark.asyncio
async def test_older_server_fails_a_silent_stream_after_the_grace_window() -> None:
    # Older server (no activeLLMJobIDs): the stream is failed when the grace
    # window passes in silence.
    chat, socket, client = transport_harness(grace_seconds=0.04)
    stream, _job_id = await open_stream(chat, socket)
    pending = asyncio.create_task(drain(stream))
    client.emit("connecting", {"network": "fast"})
    client.emit("connected", {"network": "fast"})
    socket.emit("authenticated", {"clientType": "artist"})

    with pytest.raises(ChatJobError) as raised:
        await asyncio.wait_for(pending, 1)
    assert raised.value.error_type == "transport_lost"


@pytest.mark.asyncio
async def test_older_server_keeps_a_stream_that_sends_a_frame_inside_the_grace() -> None:
    # A frame from the job inside the window proves it survived.
    chat, socket, client = transport_harness(grace_seconds=0.04)
    stream, job_id = await open_stream(chat, socket)
    pending = asyncio.create_task(drain(stream))
    client.emit("connecting", {"network": "fast"})
    client.emit("connected", {"network": "fast"})
    socket.emit("jobTokens", {"jobID": job_id, "content": "still here"})
    await asyncio.sleep(0.08)
    socket.emit("llmJobResult", {"jobID": job_id, "timeTaken": 1})

    assert await asyncio.wait_for(pending, 1) == "still here"


@pytest.mark.asyncio
async def test_server_restart_refund_is_a_retryable_failure() -> None:
    chat, socket, _client = transport_harness()
    stream, job_id = await open_stream(chat, socket)
    pending = asyncio.create_task(drain(stream))
    socket.emit(
        "llmJobError",
        {
            "jobID": job_id,
            "error": "server_restarting",
            "error_message": "Server is restarting; this LLM request was refunded.",
        },
    )

    with pytest.raises(ChatJobError) as raised:
        await asyncio.wait_for(pending, 1)
    assert raised.value.error_type == "server_restarting"
    assert raised.value.retryable is True


@pytest.mark.asyncio
async def test_terminal_close_fails_open_streams_immediately() -> None:
    # A terminal close (e.g. signed out) fails open streams at once.
    chat, socket, client = transport_harness(grace_seconds=10)
    stream, _job_id = await open_stream(chat, socket)
    pending = asyncio.create_task(drain(stream))
    client.emit("disconnected", {"code": 4021, "reason": "auth"})

    with pytest.raises(ChatJobError) as raised:
        await asyncio.wait_for(pending, 1)
    assert raised.value.error_type == "transport_lost"
    assert chat._transport_grace_timer is None


@pytest.mark.asyncio
async def test_duplicate_app_id_handoff_is_treated_like_a_reconnect() -> None:
    # 4015 hands the app-id to another connection: wait for the verdict rather
    # than failing at once.
    chat, socket, client = transport_harness(grace_seconds=10)
    stream, job_id = await open_stream(chat, socket)
    pending = asyncio.create_task(drain(stream))
    client.emit("disconnected", {"code": 4015, "reason": "duplicate"})
    await asyncio.sleep(0.02)
    assert not pending.done()
    socket.emit("jobTokens", {"jobID": job_id, "content": "handed over"})
    socket.emit("llmJobResult", {"jobID": job_id, "timeTaken": 1})

    assert await asyncio.wait_for(pending, 1) == "handed over"
    assert chat._transport_grace_timer is None


@pytest.mark.asyncio
async def test_a_request_that_could_not_be_sent_is_retryable() -> None:
    chat, _socket, _client = transport_harness(
        send_error=ConnectionError("WebSocket connection timeout")
    )

    with pytest.raises(ChatJobError) as raised:
        await chat.completions.create(
            model="qwen", messages=[{"role": "user", "content": "x"}], stream=True
        )

    assert raised.value.error_type == "transport_lost"
    assert raised.value.retryable is True
    assert "WebSocket connection timeout" in str(raised.value)
    assert chat._active_streams == {}, "no orphaned stream"
    assert chat._unsent_jobs == set()


@pytest.mark.asyncio
async def test_unsent_request_is_not_judged_by_the_reconnect() -> None:
    # A request still waiting inside `send` (e.g. for the reconnect) never
    # reached the server, so the handshake's job list says nothing about it.
    chat, socket, client = transport_harness(grace_seconds=10)
    release = asyncio.Event()
    sent: list[Any] = []

    async def slow_send(_message_type: str, data: Any) -> None:
        await release.wait()
        sent.append(data)

    socket.send = slow_send  # type: ignore[method-assign]
    creating = asyncio.create_task(
        chat.completions.create(
            model="qwen", messages=[{"role": "user", "content": "x"}], stream=True
        )
    )
    await asyncio.sleep(0.01)
    client.emit("connecting", {"network": "fast"})
    socket.emit("authenticated", {"clientType": "artist", "activeLLMJobIDs": []})
    release.set()
    stream = await asyncio.wait_for(creating, 1)

    assert chat._jobs_awaiting_reconnect == set()
    assert chat._transport_grace_timer is None
    job_id = sent[0]["jobID"]
    socket.emit("jobTokens", {"jobID": job_id, "content": "ok"})
    socket.emit("llmJobResult", {"jobID": job_id, "timeTaken": 1})
    assert await asyncio.wait_for(drain(stream), 1) == "ok"


@pytest.mark.asyncio
async def test_non_streaming_requests_reject_the_same_way() -> None:
    chat, socket, client = transport_harness(grace_seconds=10)
    pending = asyncio.create_task(
        chat.completions.create(model="qwen", messages=[{"role": "user", "content": "x"}])
    )
    await asyncio.sleep(0.005)
    client.emit("connecting", {"network": "fast"})
    socket.emit("authenticated", {"clientType": "artist", "activeLLMJobIDs": []})

    with pytest.raises(ChatJobError) as raised:
        await asyncio.wait_for(pending, 1)
    assert raised.value.retryable is True


def test_ordinary_failures_are_not_retryable() -> None:
    assert RETRYABLE_CHAT_ERROR_TYPES == ("server_restarting", "transport_lost")
    assert is_retryable_chat_error(ChatJobError("nope", error_type="invalid_request")) is False
    assert ChatJobError("nope").retryable is False
    assert is_retryable_chat_error(Exception("plain")) is False
    assert is_retryable_chat_error({"errorType": "transport_lost"}) is True

    import sogni_client

    assert sogni_client.is_retryable_chat_error is is_retryable_chat_error
    assert sogni_client.isRetryableChatError is is_retryable_chat_error
    assert sogni_client.RETRYABLE_CHAT_ERROR_TYPES is RETRYABLE_CHAT_ERROR_TYPES
