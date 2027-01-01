"""Tests for PixVerse V7 support."""

from __future__ import annotations

import pytest

import sogni_client
from sogni_client import ApiError, ChatToolsApi, create_job_request_message, is_pixverse_model
from sogni_client.utils import (
    get_video_workflow_type,
    is_external_video_model,
    is_video_model,
    normalize_params,
)

MODEL = "pixverse-v7"
VIDEO_OPTIONS = {
    "type": "video",
    "width": {"min": 432, "max": 2880, "step": 2, "default": 1280},
    "height": {"min": 432, "max": 2560, "step": 2, "default": 720},
    "sampler": {"allowed": [], "default": None},
    "scheduler": {"allowed": [], "default": None},
}


def _urls(prefix: str, count: int, ext: str) -> list[str]:
    return [f"https://cdn.example.com/{prefix}-{i + 1}.{ext}" for i in range(count)]


def _request(**overrides: object) -> dict:
    params = normalize_params(
        {
            "type": "video",
            "model_id": MODEL,
            "positive_prompt": "A cyclist jumps a kerb.",
            "number_of_media": 1,
            "duration": 10,
            "width": 1920,
            "height": 1080,
            **overrides,
        }
    )
    return create_job_request_message("00000000-0000-4000-8000-000000000042", params, VIDEO_OPTIONS)


def test_pixverse_predicates_and_exports() -> None:
    assert sogni_client.isPixverseModel is sogni_client.is_pixverse_model is is_pixverse_model
    assert is_pixverse_model(MODEL) and not is_pixverse_model("happywan")
    assert is_video_model(MODEL) and is_external_video_model(MODEL)
    assert get_video_workflow_type(MODEL) == "t2v"


def test_pixverse_wire_contract() -> None:
    kf = _request(
        negative_prompt="blurry",
        steps=20,
        guidance=7.5,
        seed=42,
        generate_audio=True,
        control_net={"name": "depth", "strength": 0.8},
        detailer_strength=0.6,
        watermark=True,
    )["keyFrames"][0]
    assert (kf["fps"], kf["frames"], kf["seed"], kf["generateAudio"]) == (24, 241, 42, True)
    assert (kf["width"], kf["height"]) == (1920, 1080)
    for absent in (
        "negativePrompt",
        "steps",
        "guidanceScale",
        "currentControlNetsJob",
        "detailerStrength",
        "watermark",
    ):
        assert absent not in kf


@pytest.mark.parametrize(("seconds", "frames"), [(3, 73), (30, 721), (60, 1441)])
def test_pixverse_duration_range(seconds: int, frames: int) -> None:
    assert _request(duration=seconds)["keyFrames"][0]["frames"] == frames


def test_pixverse_21_9_480p_is_not_rejected_by_the_480px_minimum() -> None:
    kf = _request(width=992, height=432, ratio="21:9")["keyFrames"][0]
    assert (kf["width"], kf["height"], kf["ratio"]) == (992, 432, "21:9")


def test_pixverse_random_seed_matches_omission() -> None:
    assert _request(seed=-1) == _request()
    assert _request(seed=0)["keyFrames"][0]["seed"] == 0
    with pytest.raises(ApiError, match="seed"):
        _request(seed=-2)


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"reference_image": b"start", "reference_video": b"video"}, "start-frame"),
        (
            {"reference_image": b"start", "reference_image_urls": _urls("i", 1, "jpg")},
            "start-frame",
        ),
        ({"positive_prompt": "", "reference_image_urls": _urls("i", 1, "jpg")}, "non-empty"),
        ({"positive_prompt": " ", "reference_image": b"start"}, "non-empty"),
        (
            {"positive_prompt": "\ufeff", "reference_audio": True, "reference_video": True},
            "non-empty",
        ),
        ({"reference_video_urls": _urls("v", 1, "mp4") * 2}, "duplicate"),
        (
            {"reference_audio_urls": ["https://cdn.example/a", " https://cdn.example/a "]},
            "duplicate",
        ),
        ({"ratio": "adaptive"}, "ratio"),
        ({"positive_prompt": "a" * 20_001}, "20000"),
        ({"positive_prompt": "🎬" * 10_000 + "a"}, "20000"),
    ],
)
def test_pixverse_admission(params, error) -> None:
    with pytest.raises(ApiError, match=error):
        _request(**params)


def test_pixverse_accepts_admission_boundaries() -> None:
    for audio in ({"reference_audio": b"clip"}, {"reference_audio_urls": _urls("a", 1, "mp3")}):
        assert _request(positive_prompt="", **audio)["keyFrames"][0]["positivePrompt"] == ""
    images = _urls("i", 1, "jpg") * 2
    for ratio in ("16:9", "9:16", "4:3", "3:4", "1:1", "2:3", "3:2", "21:9"):
        kf = _request(ratio=ratio, positive_prompt="🎬" * 10_000, reference_image_urls=images)[
            "keyFrames"
        ][0]
        assert (kf["ratio"], kf["referenceImageURLs"]) == (ratio, images)
    # Socket drops URL slots that are empty after JavaScript trim.
    kf = _request(reference_image=b"start", reference_audio_urls=["\ufeff"])["keyFrames"][0]
    assert kf["hasReferenceImage"] and kf["referenceAudioURLs"] == ["\ufeff"]


@pytest.mark.parametrize("selector", ["sogni", "custom-writer"])
def test_prompt_extend_model_wire(selector) -> None:
    kf = _request(prompt_extend=True, prompt_extend_model=f"  {selector}\ufeff")["keyFrames"][0]
    assert (kf["promptExtend"], kf["promptExtendModel"]) == (True, selector)
    for absent in ({}, {"prompt_extend_model": None}):
        assert "promptExtendModel" not in _request(**absent)["keyFrames"][0]


@pytest.mark.parametrize("model", ["wan3.0-video", "happywan", "seedance-2-5"])
@pytest.mark.parametrize("selector", ["sogni", "vendor", 1, None])
def test_other_models_still_ignore_prompt_extend_model(model, selector) -> None:
    with_selector = _request(model_id=model, prompt_extend=True, prompt_extend_model=selector)
    assert with_selector["keyFrames"] == _request(model_id=model, prompt_extend=True)["keyFrames"]


def test_prompt_extend_model_does_not_enable_expansion() -> None:
    kf = _request(promptExtendModel=" Sogni ")["keyFrames"][0]
    assert kf["promptExtendModel"] == "Sogni"
    assert "promptExtend" not in kf
    kf = _request(promptExtend=False, promptExtendModel=" writer ")["keyFrames"][0]
    assert kf["promptExtend"] is False and kf["promptExtendModel"] == "writer"


@pytest.mark.parametrize(
    ("selector", "error"),
    [(" vendor ", "vendor"), ("\ufeff ", "non-empty string"), (1, "non-empty string")],
)
def test_prompt_extend_model_validation(selector, error) -> None:
    with pytest.raises(ApiError, match=error):
        _request(promptExtend=True, promptExtendModel=selector)


def test_pixverse_reference_limits() -> None:
    kf = _request(
        reference_image_urls=_urls("i", 30, "jpg"),
        reference_video_urls=_urls("v", 5, "mp4"),
        reference_audio_urls=_urls("a", 5, "mp3"),
    )["keyFrames"][0]
    assert [
        len(kf[k]) for k in ("referenceImageURLs", "referenceVideoURLs", "referenceAudioURLs")
    ] == [
        30,
        5,
        5,
    ]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"duration": 2}, "between 3 and 60"),
        ({"duration": 61}, "between 3 and 60"),
        ({"duration": 5.5}, "between 3 and 60"),
        ({"fps": 30}, "fixed at 24 fps"),
        ({"seed": 2_147_483_648}, "0 through 2147483647"),
        ({"reference_image_end": b"last"}, "does not support referenceImageEnd"),
        ({"reference_task_type": "edit"}, "referenceTaskType is supported only by HappyWan"),
        ({"seedance_task_type": "edit"}, "does not support seedanceTaskType"),
        ({"smart_duration": True}, "does not support smartDuration"),
        ({"reference_link_url": "https://example.com"}, "document or webpage"),
        ({"output_format": "mov"}, "MOV output is supported only"),
        ({"return_last_frame": True}, "Last-frame export is supported only"),
        ({"reference_image_urls": _urls("i", 31, "jpg")}, "at most 30 reference images"),
        ({"reference_video_urls": _urls("v", 6, "mp4")}, "at most 5 reference videos"),
        ({"reference_audio_urls": _urls("a", 6, "mp3")}, "at most 5 reference audio clips"),
    ],
)
def test_pixverse_refuses_unsupported_requests(overrides: dict, message: str) -> None:
    with pytest.raises(ApiError, match=message):
        _request(**overrides)


@pytest.mark.parametrize(
    "tool", ["generate_video", "animate_photo", "sound_to_video", "video_to_video"]
)
def test_pixverse_chat_selectors(tool: str) -> None:
    for alias in (
        "pixverse",
        "pixverse-v7",
        "pixverse-7",
        "pixverse7",
        "pixversev7",
        "pixverse-video",
    ):
        assert ChatToolsApi._resolve_model(tool, {"videoModel": alias}) == MODEL
