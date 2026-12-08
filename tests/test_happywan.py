"""Tests for Alibaba HappyWan and HappyWan Prime video model support."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import sogni_client
from sogni_client import (
    ApiError,
    ChatToolsApi,
    ProjectsApi,
    SogniTools,
    create_job_request_message,
    is_happywan_model,
    is_happywan_uncensored_model,
    isHappywanModel,
    isHappywanUncensoredModel,
)
from sogni_client.utils import (
    get_video_workflow_type,
    is_external_video_model,
    is_video_model,
    normalize_params,
)

MODELS = (
    "happywan",
    "happywan-prime",
    "happywan-uncensored",
    "happywan-prime-uncensored",
)
UNCENSORED_MODELS = {"happywan-uncensored", "happywan-prime-uncensored"}
VIDEO_OPTIONS = {
    "type": "video",
    "width": {"min": 432, "max": 2206, "step": 2, "default": 1920},
    "height": {"min": 432, "max": 1920, "step": 2, "default": 1080},
    "sampler": {"allowed": [], "default": None},
    "scheduler": {"allowed": [], "default": None},
}


def _urls(prefix: str, count: int, ext: str) -> list[str]:
    return [f"https://cdn.example.com/{prefix}-{idx + 1}.{ext}" for idx in range(count)]


def _request(model_id: str, **overrides: object) -> dict:
    params = normalize_params(
        {
            "type": "video",
            "model_id": model_id,
            "positive_prompt": "A slow tracking shot along a neon-lit street in rain.",
            "number_of_media": 1,
            "duration": 5,
            "width": 1920,
            "height": 1080,
            **overrides,
        }
    )
    return create_job_request_message("00000000-0000-4000-8000-000000000042", params, VIDEO_OPTIONS)


def test_happywan_predicates_and_exports() -> None:
    assert isHappywanModel is is_happywan_model
    assert isHappywanUncensoredModel is is_happywan_uncensored_model
    assert sogni_client.is_happywan_model is is_happywan_model
    assert sogni_client.is_happywan_uncensored_model is is_happywan_uncensored_model
    for model_id in MODELS:
        assert is_happywan_model(model_id) is True
        assert is_happywan_uncensored_model(model_id) is (model_id in UNCENSORED_MODELS)
        assert is_video_model(model_id) is True
        assert is_external_video_model(model_id) is True
        assert get_video_workflow_type(model_id) == "t2v"
    assert is_happywan_model("wan3.0-video") is False
    assert is_happywan_model("seedance-2-5") is False
    assert is_happywan_uncensored_model("happywan") is False
    assert is_happywan_uncensored_model("happywan-prime") is False


@pytest.mark.parametrize("model_id", MODELS)
def test_happywan_wire_contract_and_limits(model_id: str) -> None:
    base = _request(
        model_id,
        negative_prompt="blurry",
        steps=20,
        guidance=7.5,
        seed=12345,
        control_net={"name": "depth", "strength": 0.8},
        detailer_strength=0.6,
        prompt_extend=False,
        watermark=True,
    )
    assert "supportsSeedanceImageConsent" not in base
    assert base["outputFormat"] == "mp4"
    kf = base["keyFrames"][0]
    assert kf["fps"] == 24
    assert kf["frames"] == 121
    assert "negativePrompt" not in kf
    assert "steps" not in kf
    assert "guidanceScale" not in kf
    assert "currentControlNetsJob" not in kf
    assert "detailerStrength" not in kf
    assert "promptExtend" not in kf
    assert "watermark" not in kf
    if model_id in UNCENSORED_MODELS:
        assert "seed" not in kf
    else:
        assert kf["seed"] == 12345

    # Duration bounds: 2..45s at 24fps.
    assert _request(model_id, duration=2)["keyFrames"][0]["frames"] == 49
    assert _request(model_id, duration=45)["keyFrames"][0]["frames"] == 1081
    with pytest.raises(ValueError, match="between 2 and 45"):
        _request(model_id, duration=1)
    with pytest.raises(ValueError, match="between 2 and 45"):
        _request(model_id, duration=46)
    with pytest.raises(ApiError, match="fixed at 24 fps"):
        _request(model_id, fps=30)

    # 21:9 ultrawide buckets (480p 992x432 and 1080p 2206x946).
    uw480 = _request(model_id, width=992, height=432, ratio="21:9")["keyFrames"][0]
    assert uw480["width"] == 992
    assert uw480["height"] == 432
    assert uw480["ratio"] == "21:9"
    uw1080 = _request(model_id, width=2206, height=946, ratio="21:9")["keyFrames"][0]
    assert uw1080["width"] == 2206
    assert uw1080["height"] == 946

    # Export options: MOV + return_last_frame.
    exported = _request(model_id, output_format="mov", return_last_frame=True)
    assert exported["outputFormat"] == "mov"
    assert exported["keyFrames"][0]["returnLastFrame"] is True

    # First/last frame anchors AND last-frame-only are supported.
    flf = _request(model_id, reference_image=b"first", reference_image_end=b"last")
    assert flf["keyFrames"][0]["hasReferenceImage"] is True
    assert flf["keyFrames"][0]["hasReferenceImageEnd"] is True

    last_only = _request(model_id, reference_image_end=b"last")
    assert "hasReferenceImage" not in last_only["keyFrames"][0]
    assert last_only["keyFrames"][0]["hasReferenceImageEnd"] is True

    # Max loose references: 50 images, 10 videos, 10 audios = 70 total.
    max_refs = _request(
        model_id,
        reference_image_urls=_urls("img", 50, "jpg"),
        reference_video_urls=_urls("vid", 10, "mp4"),
        reference_audio_urls=_urls("aud", 10, "mp3"),
        reference_task_type="reference",
    )["keyFrames"][0]
    assert len(max_refs["referenceImageURLs"]) == 50
    assert len(max_refs["referenceVideoURLs"]) == 10
    assert len(max_refs["referenceAudioURLs"]) == 10
    assert max_refs["referenceTaskType"] == "reference"

    # Loose references without reference_task_type are allowed.
    loose_default = _request(model_id, reference_image_urls=_urls("img", 2, "jpg"))["keyFrames"][0]
    assert "referenceTaskType" not in loose_default

    # Edit and extend with reference video.
    for task in ("edit", "extend"):
        task_kf = _request(
            model_id,
            reference_video_urls=["https://cdn.example.com/source.mp4"],
            reference_task_type=task,
        )["keyFrames"][0]
        assert task_kf["referenceTaskType"] == task

    # Validation errors.
    with pytest.raises(ApiError, match="edit requires at least one reference video"):
        _request(model_id, reference_task_type="edit")
    with pytest.raises(ApiError, match="extend requires at least one reference video"):
        _request(model_id, reference_task_type="extend")
    with pytest.raises(ApiError, match="reference requires at least one loose"):
        _request(model_id, reference_task_type="reference")
    with pytest.raises(ApiError, match="must be reference, edit, or extend"):
        _request(model_id, reference_task_type="auto")
    with pytest.raises(ApiError, match="cannot be combined with loose"):
        _request(model_id, reference_image=b"first", reference_image_urls=_urls("img", 1, "jpg"))
    with pytest.raises(ApiError, match="omit it for first/last-frame"):
        _request(model_id, reference_image=b"first", reference_task_type="reference")
    with pytest.raises(ApiError, match="at most 50 reference images"):
        _request(model_id, reference_image_urls=_urls("img", 51, "jpg"))
    with pytest.raises(ApiError, match="at most 10 reference videos"):
        _request(model_id, reference_video_urls=_urls("vid", 11, "mp4"))
    with pytest.raises(ApiError, match="at most 10 reference audio clips"):
        _request(model_id, reference_audio_urls=_urls("aud", 11, "mp3"))
    with pytest.raises(ApiError, match="does not support document or webpage references"):
        _request(model_id, reference_file_url="https://cdn.example.com/brief.pdf")
    with pytest.raises(ApiError, match="does not support document or webpage references"):
        _request(model_id, reference_link_url="https://example.com")
    with pytest.raises(ApiError, match="does not support smartDuration"):
        _request(model_id, smart_duration=True)
    with pytest.raises(ApiError, match="0 through 2147483647"):
        _request(model_id, seed=2_147_483_648)
    with pytest.raises(ApiError, match="Use referenceTaskType instead of seedanceTaskType"):
        _request(model_id, seedance_task_type="edit")


def test_non_happywan_rejects_reference_task_type() -> None:
    with pytest.raises(ApiError, match="referenceTaskType is supported only by HappyWan"):
        _request(
            "wan3.0-video",
            reference_task_type="edit",
            reference_video_urls=["https://cdn.example.com/v.mp4"],
        )


@pytest.mark.asyncio
async def test_happywan_estimate_video_cost_and_asset_config() -> None:
    captured: list[tuple[str, dict[str, Any] | None]] = []

    async def fake_get(path: str, query: dict[str, Any] | None = None) -> dict[str, Any]:
        captured.append((path, query))
        return {
            "quote": {
                "project": {
                    "costInToken": 100,
                    "costInUSD": 0.5,
                    "costInSpark": 100,
                    "costInSogni": 0,
                }
            }
        }

    api = ProjectsApi.__new__(ProjectsApi)
    api.client = SimpleNamespace(socket=SimpleNamespace(get=fake_get, network="fast"))
    api._supported_models = []
    api._current_network_type = "fast"

    await api.estimate_video_cost(
        token_type="spark",
        model="happywan-prime",
        width=1280,
        height=720,
        duration=5,
        fps=24,
        number_of_media=1,
        reference_video_duration_seconds=5,
        reference_task_type="edit",
    )
    assert len(captured) == 1
    _, query = captured[0]
    assert query is not None
    assert query["referenceTaskType"] == "edit"
    assert query["referenceVideoDurationSeconds"] == 5

    for model_id in MODELS:
        cfg = await api.get_video_asset_config(model_id)
        assert cfg == {
            "workflowType": "t2v",
            "assets": {
                "referenceImage": "optional",
                "referenceImageEnd": "optional",
                "referenceAudio": "optional",
                "referenceAudioIdentity": "forbidden",
                "referenceVideo": "optional",
                "referenceMask": "forbidden",
            },
        }


def test_happywan_chat_routing_and_hosted_tools() -> None:
    for alias in ("happywan", "happy-wan", "happywan-1.0", "happywan-video", "happywan-standard"):
        for tool_name in ("generate_video", "animate_photo", "sound_to_video", "video_to_video"):
            assert ChatToolsApi._resolve_model(tool_name, {"videoModel": alias}) == "happywan"
    for alias in ("happywan-prime", "happy-wan-prime", "happywan-fast", "happywan-1.0-prime"):
        for tool_name in ("generate_video", "animate_photo", "sound_to_video", "video_to_video"):
            assert ChatToolsApi._resolve_model(tool_name, {"videoModel": alias}) == "happywan-prime"
    for alias in (
        "happywan-uncensored",
        "happy-wan-uncensored",
        "happywan-1.0-uncensored",
        "happywan-spicy",
        "happywan-video-uncensored",
        "happywan-standard-uncensored",
    ):
        for tool_name in ("generate_video", "animate_photo", "sound_to_video", "video_to_video"):
            assert (
                ChatToolsApi._resolve_model(tool_name, {"videoModel": alias})
                == "happywan-uncensored"
            )
    for alias in (
        "happywan-prime-uncensored",
        "happy-wan-prime-uncensored",
        "happywan-fast-uncensored",
        "happywan-turbo-uncensored",
        "happywan-1.0-prime-uncensored",
        "happywan-prime-spicy",
    ):
        for tool_name in ("generate_video", "animate_photo", "sound_to_video", "video_to_video"):
            assert (
                ChatToolsApi._resolve_model(tool_name, {"videoModel": alias})
                == "happywan-prime-uncensored"
            )

    by_name = {tool["function"]["name"]: tool for tool in SogniTools.all}
    for tool_name in (
        "generate_video",
        "animate_photo",
        "sound_to_video",
        "video_to_video",
        "extend_video",
        "replace_video_segment",
    ):
        enum = by_name[tool_name]["function"]["parameters"]["properties"]["videoModel"]["enum"]
        assert "happywan" in enum
        assert "happywan-prime" in enum
        assert "happywan-uncensored" in enum
        assert "happywan-prime-uncensored" in enum
    gv_props = by_name["generate_video"]["function"]["parameters"]["properties"]
    assert gv_props["duration"]["maximum"] == 45
    assert "21:9" in gv_props["ratio"]["enum"]
    assert gv_props["referenceTaskType"]["enum"] == ["reference", "edit", "extend"]
    ap_props = by_name["animate_photo"]["function"]["parameters"]["properties"]
    assert ap_props["outputFormat"]["enum"] == ["mp4", "mov"]
    assert ap_props["returnLastFrame"]["type"] == "boolean"
    v2v_props = by_name["video_to_video"]["function"]["parameters"]["properties"]
    assert v2v_props["duration"]["maximum"] == 45
    ext_props = by_name["extend_video"]["function"]["parameters"]["properties"]
    assert ext_props["outputFormat"]["enum"] == ["mp4", "mov"]
    assert ext_props["returnLastFrame"]["type"] == "boolean"
    assert ext_props["generateAudio"]["type"] == "boolean"
