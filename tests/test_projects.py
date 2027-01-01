from __future__ import annotations

import asyncio
import json
import re
from datetime import timedelta
from typing import Any
from unittest.mock import ANY, AsyncMock

import pytest

import sogni_client
from sogni_client.errors import ApiError, ProjectError
from sogni_client.events import EventEmitter
from sogni_client.projects import (
    _MINIMAX_H3_T2V_ASSETS,
    VIDEO_WORKFLOW_ASSETS,
    Project,
    ProjectsApi,
    _video_asset_requirements,
    create_job_request_message,
)
from sogni_client.projects import _now as project_now
from sogni_client.utils import (
    calculate_video_frames,
    get_video_workflow_type,
    is_minimax_h3_balanced_model,
    is_minimax_h3_extend_model,
    is_minimax_h3_fasth3_reference_model,
    is_minimax_h3_forecast_cache_model,
    is_minimax_h3_model,
    is_minimax_h3_prism_model,
    is_minimax_h3_reference_model,
    is_minimax_h3_singularity_v3_model,
    is_minimax_h3_turbo_model,
    is_video_model,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
MP3 = b"ID3" + b"\0" * 16


@pytest.mark.parametrize("enabled", [True, False, None])
def test_priority_mode_is_explicit_on_generation_requests(enabled: bool | None) -> None:
    params = {
        "type": "image",
        "modelId": "flux",
        "positivePrompt": "A garden",
        "numberOfMedia": 1,
        "width": 1024,
        "height": 1024,
    }
    if enabled is not None:
        params["priorityMode"] = enabled
    wire = create_job_request_message("priority-project", params, model_options("image"))
    if enabled is None:
        assert "priorityMode" not in wire
    else:
        assert wire["priorityMode"] is enabled
    params["priorityMode"] = "true"
    with pytest.raises(ValueError, match="Priority mode must be true or false"):
        create_job_request_message("invalid", params, model_options("image"))


async def test_priority_mode_quotes_accept_python_parameter_names() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    client.socket.get = AsyncMock(
        return_value={
            "quote": {
                "project": {
                    "costInToken": "1",
                    "costInUSD": "0.01",
                    "costInSpark": "2",
                    "costInSogni": "3",
                }
            }
        }
    )
    await api.estimate_audio_cost(
        token_type="spark",
        model="minimax_music3",
        duration=30,
        steps=30,
        number_of_media=1,
        network="fast",
        priority_mode=True,
    )
    assert client.socket.get.await_args.args[1]["priorityMode"] == "true"


@pytest.mark.parametrize(
    "model_id",
    [
        "minimax-h3-ref2va-fp8_r2v",
        "minimax-h3-ref2va-fp8_r2v_balanced",
        "minimax-h3-ref2va-fp8_r2v_turbo",
        "minimax-h3-fastvideo-omni-int8_r2v_turbo",
    ],
)
def test_minimax_reference_compression_is_explicit(model_id: str) -> None:
    params = {
        "type": "video",
        "modelId": model_id,
        "numberOfMedia": 1,
        "positivePrompt": "A character walks.",
        "frames": 124,
        "width": 960,
        "height": 544,
        "referenceVideo": True,
    }

    def build(extra):
        return create_job_request_message(
            "vpack-contract", {**params, **extra}, model_options("video")
        )["keyFrames"][0]

    plain = build({})
    assert build({"referenceVideoCompression": "none"}) == plain
    assert build({"referenceVideoCompression": "vpack"}) == {
        **plain,
        "referenceVideoCompression": "vpack",
    }
    with pytest.raises(ValueError, match="none or vpack"):
        build({"referenceVideoCompression": "auto"})
    with pytest.raises(ValueError, match="uploaded reference video"):
        build(
            {"referenceVideoCompression": "vpack", "referenceVideo": None, "referenceImage": True}
        )
    if model_id != "minimax-h3-ref2va-fp8_r2v_turbo":
        with pytest.raises(ValueError, match="one-stage"):
            build({"referenceVideoCompression": "vpack", "modelId": model_id + "_2stage"})


@pytest.mark.parametrize("strength,denoise", [(0, 1), (1, 0), (0.25, 0.75), (None, 0.5)])
@pytest.mark.parametrize("output_format", ["png", "jpg", "webp"])
def test_worker_image_export_and_zero_strength(strength, denoise, output_format) -> None:
    message = create_job_request_message(
        "image-export",
        {
            "type": "image",
            "modelId": "coreml-sogni_artist_v1_768",
            "positivePrompt": "A ceramic mug",
            "numberOfMedia": 1,
            "seed": 0,
            "startingImage": PNG,
            "startingImageStrength": strength,
            "outputFormat": output_format,
            "embedPromptMetadata": False,
        },
        model_options("image"),
    )
    assert message["outputFormat"] == output_format
    assert message["embedPromptMetadata"] is False
    assert message["keyFrames"][0]["strength"] == denoise
    assert message["keyFrames"][0]["seed"] == 0


def test_worker_image_metadata_requires_boolean() -> None:
    with pytest.raises(ValueError, match="embedPromptMetadata must be a boolean"):
        create_job_request_message(
            "invalid",
            {
                "type": "image",
                "modelId": "coreml-sogni_artist_v1_768",
                "positivePrompt": "A mug",
                "embedPromptMetadata": "false",
            },
            model_options("image"),
        )


def model_options(kind: str, **overrides: Any) -> dict[str, Any]:
    options: dict[str, Any] = {
        "type": kind,
        "sampler": {"allowed": [], "default": None},
        "scheduler": {"allowed": [], "default": None},
    }
    options.update(overrides)
    return options


class FakeRest:
    def __init__(self, responses: list[Any] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def _response(self) -> Any:
        if not self.responses:
            raise AssertionError("Unexpected REST call")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        # Saved-upload reuse is unavailable unless a test opts in, so ordinary
        # project uploads stay on their existing presigned path.
        if path == "/v1/assets/capabilities":
            return {"status": "success", "data": {"enabled": False}}
        self.calls.append({"method": "GET", "path": path, "params": params})
        return self._response()

    async def put_bytes(self, url: str, data: bytes, *, content_type: str | None = None) -> None:
        self.calls.append(
            {
                "method": "PUT",
                "url": url,
                "data": data,
                "content_type": content_type,
            }
        )

    async def get_bytes(self, url: str) -> bytes:
        self.calls.append({"method": "GET_BYTES", "url": url})
        return b"result"


class FakeSocket(EventEmitter):
    def __init__(self) -> None:
        super().__init__()
        self.sent: list[tuple[str, Any]] = []
        self.get_calls: list[tuple[str, dict[str, Any] | None]] = []

    async def send(self, message_type: str, data: Any) -> None:
        self.sent.append((message_type, data))

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        self.get_calls.append((path, params))
        raise AssertionError(f"Unexpected socket GET: {path}")


class FakeClient(EventEmitter):
    def __init__(
        self, responses: list[Any] | None = None, *, app_source: str | None = "pytest"
    ) -> None:
        super().__init__()
        self.rest = FakeRest(responses)
        self.socket = FakeSocket()
        self.app_source = app_source


def test_image_request_matches_required_mac_worker_template_and_undefined_wire_fields() -> None:
    message = create_job_request_message(
        "project-1",
        {
            "type": "image",
            "modelId": "flux1-schnell-fp8",
            "positivePrompt": "a glass bird",
            "numberOfMedia": 1,
        },
        model_options("image"),
    )

    keyframe = message["keyFrames"][0]
    assert keyframe["cnRotationIsEnabled"] is True
    assert keyframe["startingImageZoomPanIsOn"] is False
    assert keyframe["negativePrompt"] == ""
    assert keyframe["scheduler"] is None
    assert keyframe["timeStepSpacing"] is None
    assert "seed" not in keyframe
    assert "steps" not in keyframe
    assert "guidanceScale" not in keyframe
    assert "sizePreset" not in keyframe


def test_image_request_validates_and_normalizes_custom_sizes_and_control_net_numbers() -> None:
    options = model_options(
        "image",
        sampler={"allowed": ["euler"], "default": "euler"},
        scheduler={"allowed": ["normal"], "default": "normal"},
        vae={"allowed": ["model.vae"], "default": "model.vae"},
    )
    message = create_job_request_message(
        "project-2",
        {
            "type": "image",
            "modelId": "z_image_turbo_bf16",
            "positivePrompt": "city",
            "numberOfMedia": 1,
            "width": "512",
            "height": "768",
            "sampler": "euler",
            "scheduler": "normal",
            "vae": "model.vae",
            "controlNet": {
                "name": "canny",
                "image": True,
                "strength": "0.25",
                "guidanceStart": "0.1",
                "guidanceEnd": 0.9,
                "mode": "prompt_priority",
            },
        },
        options,
    )

    keyframe = message["keyFrames"][0]
    assert keyframe["sizePreset"] == "custom"
    assert keyframe["width"] == 512
    assert keyframe["height"] == 768
    assert keyframe["comfySampler"] == "euler"
    assert keyframe["comfyScheduler"] == "normal"
    assert keyframe["vae"] == "model.vae"
    assert keyframe["currentControlNetsJob"] == [
        {
            "name": "canny",
            "cnImageState": "original",
            "hasImage": True,
            "controlStrength": 0.25,
            "controlMode": 1,
            "controlGuidanceStart": 0.1,
            "controlGuidanceEnd": 0.9,
        }
    ]

    invalid = {
        "type": "image",
        "modelId": "z_image_turbo_bf16",
        "positivePrompt": "city",
        "numberOfMedia": 1,
        "width": 255,
        "height": 512,
    }
    with pytest.raises(ValueError, match="Width"):
        create_job_request_message("invalid-size", invalid, options)


def test_controlnet_preprocess_is_sent_only_when_true() -> None:
    options = model_options(
        "image",
        sampler={"allowed": ["euler"], "default": "euler"},
        scheduler={"allowed": ["normal"], "default": "normal"},
    )

    def control_for(control: dict[str, object]) -> dict[str, object]:
        message = create_job_request_message(
            "project-cn",
            {
                "type": "image",
                "modelId": "coreml-sd15",
                "positivePrompt": "city",
                "numberOfMedia": 1,
                "controlNet": {"name": "depth", "image": True, **control},
            },
            options,
        )
        return message["keyFrames"][0]["currentControlNetsJob"][0]

    assert control_for({"preprocess": True})["preprocess"] is True
    # false or omitted: the image is the control map, and the request is unchanged
    assert "preprocess" not in control_for({"preprocess": False})
    assert "preprocess" not in control_for({})
    with pytest.raises(ValueError, match="controlNet.preprocess must be a boolean"):
        control_for({"preprocess": "yes"})


def test_video_request_serializes_frames_mask_and_validated_numeric_fields() -> None:
    message = create_job_request_message(
        "video-1",
        {
            "type": "video",
            "modelId": "ltx23-22b-fp8_v2v_distilled",
            "positivePrompt": "watercolor motion",
            "numberOfMedia": 1,
            "duration": "5",
            "fps": 24,
            "width": "480",
            "height": "720",
            "referenceVideo": True,
            "referenceMask": True,
            "controlNet": {"name": "inpaint", "strength": "0.4"},
            "teacacheThreshold": "0.5",
            "generateAudio": False,
            "trimEndFrame": True,
        },
        model_options("video"),
    )

    keyframe = message["keyFrames"][0]
    assert keyframe["frames"] == 121
    assert keyframe["fps"] == 24
    assert keyframe["width"] == 480
    assert keyframe["height"] == 720
    assert keyframe["hasReferenceVideo"] is True
    assert keyframe["hasReferenceMask"] is True
    assert keyframe["currentControlNetsJob"] == [{"name": "inpaint", "controlStrength": 0.4}]
    assert keyframe["teacacheThreshold"] == 0.5
    assert keyframe["generateAudio"] is False
    assert keyframe["trimEndFrame"] is True

    with pytest.raises(ValueError, match="teacacheThreshold"):
        create_job_request_message(
            "invalid-cache",
            {
                "type": "video",
                "modelId": "wan_v2.2-14b-fp8_t2v",
                "positivePrompt": "clouds",
                "numberOfMedia": 1,
                "teacacheThreshold": 1.1,
            },
            model_options("video"),
        )


def test_external_video_request_uses_fixed_fps_urls_and_omits_negative_prompt() -> None:
    message = create_job_request_message(
        "external-1",
        {
            "type": "video",
            "modelId": "seedance-2-0",
            "positivePrompt": "cinematic coast",
            "negativePrompt": "text",
            "numberOfMedia": 1,
            "duration": 4,
            "referenceImageUrls": ["https://cdn.example/image.png"],
            "referenceAudioUrls": ["https://cdn.example/audio.mp3"],
        },
        model_options("video"),
    )

    keyframe = message["keyFrames"][0]
    assert keyframe["fps"] == 24
    assert keyframe["frames"] == 97
    assert keyframe["referenceImageURLs"] == ["https://cdn.example/image.png"]
    assert keyframe["referenceAudioURLs"] == ["https://cdn.example/audio.mp3"]
    assert "negativePrompt" not in keyframe

    with pytest.raises(ApiError, match="require at least one image or video"):
        create_job_request_message(
            "external-invalid",
            {
                "type": "video",
                "modelId": "seedance-2-0",
                "positivePrompt": "music",
                "numberOfMedia": 1,
                "referenceAudioUrls": ["https://cdn.example/audio.mp3"],
            },
            model_options("video"),
        )


def test_wan_i2v_requires_a_reference_image() -> None:
    with pytest.raises(ApiError, match="requires at least one"):
        create_job_request_message(
            "invalid-assets",
            {
                "type": "video",
                "modelId": "wan_v2.2-14b-fp8_i2v",
                "positivePrompt": "motion",
                "numberOfMedia": 1,
            },
            model_options("video"),
        )


@pytest.mark.parametrize(
    ("model_id", "assets"),
    [
        ("happyhorse-1.1-t2v", {}),
        ("happyhorse-1.1-i2v", {"referenceImage": True}),
        ("happyhorse-1.1-r2v", {"referenceImageUrls": ["https://cdn.example/1.png"]}),
    ],
)
def test_retired_happyhorse_projects_refuse_previously_valid_inputs(model_id, assets) -> None:
    with pytest.raises(ApiError) as caught:
        create_job_request_message(
            "retired-video",
            {
                "type": "video",
                "modelId": model_id,
                "positivePrompt": "motion",
                "numberOfMedia": 1,
                **assets,
            },
            model_options("video"),
        )
    assert caught.value.status == 400
    assert caught.value.error_code == 0
    assert str(caught.value) == "HappyHorse has been retired. Select an available video model."


def test_audio_request_keeps_audio_fields_and_omits_negative_prompt() -> None:
    message = create_job_request_message(
        "audio-1",
        {
            "type": "audio",
            "modelId": "ace_step_1.5_turbo",
            "positivePrompt": "upbeat synthwave",
            "negativePrompt": "noise",
            "numberOfMedia": 2,
            "duration": 30,
            "bpm": 128,
            "lyrics": "",
            "composerMode": True,
            "promptStrength": 0.8,
        },
        model_options("audio"),
    )

    keyframe = message["keyFrames"][0]
    assert keyframe["duration"] == 30
    assert keyframe["bpm"] == 128
    assert keyframe["lyrics"] == ""
    assert keyframe["composerMode"] is True
    assert keyframe["promptStrength"] == 0.8
    assert "negativePrompt" not in keyframe
    assert message["numberOfImages"] == 2
    assert message["outputFormat"] == "mp3"


def test_seed_tts_preset_direction_and_billing_units() -> None:
    script = "漢字𠀀AΩ， 🚀\r\n[chuckles]"
    params = {
        "type": "audio",
        "modelId": "seed-tts-3-0",
        "positivePrompt": script,
        "numberOfMedia": 1,
        "speaker": "multi_male_michael_v3_uranus_bigtts",
        "language": "es-MX",
        "instruct": "Say the last line quietly.",
        "speechDelivery": {"speed": 0.9, "volume": 1, "pitch": -2},
        "speechCaptions": True,
        "speechOptions": {"inputFormat": "ssml", "sampleRate": 44100, "trailingSilenceMs": 250},
        "outputFormat": "wav",
    }
    assert ProjectsApi(FakeClient()).is_audio_model_id(params["modelId"])
    take = create_job_request_message("seed-1", params, model_options("audio"))
    frame = take["keyFrames"][0]
    for field in (
        "speaker",
        "language",
        "instruct",
        "speechDelivery",
        "speechCaptions",
        "speechOptions",
        "positivePrompt",
    ):
        assert frame[field] == params[field]
    assert take["outputFormat"] == "wav"
    assert sogni_client.count_seed_tts_characters(script) == 23
    assert sogni_client.countSeedTtsCharacters("𠀀" * 10_000) == 20_000
    assert sogni_client.count_seed_tts_characters("は한\u3006") == 3


async def test_seed_private_library_first_use_and_preview_event() -> None:
    client = FakeClient()
    client.rest.post = AsyncMock(return_value={"data": {"id": "my-voice", "state": "ready"}})
    api = ProjectsApi(client)
    voice = await api.seed_speech.enroll(
        "my-voice", name="Narrator", audio=b"abc", format="wav", language=1, rights_confirmed=True
    )
    client.rest.post.assert_awaited_with(
        "/v1/seed-speech/voices/my-voice",
        {
            "name": "Narrator",
            "audio": "YWJj",
            "format": "wav",
            "language": 1,
            "rightsConfirmed": True,
        },
    )
    assert voice["state"] == "ready"
    await api.seed_speech.save_dictionary(["omg/oh my god"], 1)
    client.rest.post.assert_awaited_with(
        "/v1/seed-speech/dictionary", {"tone": ["omg/oh my god"], "revision": 1}
    )
    frame = create_job_request_message(
        "p",
        {
            "type": "audio",
            "modelId": "seed-tts-3-0",
            "positivePrompt": "Hello",
            "speechOptions": {
                "private_voice_id": "my-voice",
                "activate_voice": True,
                "dictionary_revision": 2,
                "stream_playback": True,
            },
        },
        model_options("audio"),
    )["keyFrames"][0]
    assert frame["speechOptions"] == {
        "privateVoiceId": "my-voice",
        "activateVoice": True,
        "dictionaryRevision": 2,
        "streamPlayback": True,
    }
    chunks = []
    api.on("speechAudio", chunks.append)
    packet = {"projectId": "p", "jobId": "j", "sequence": 0, "pcm": "AQI=", "sampleRate": 24000}
    client.socket.emit("speechAudio", packet)
    assert chunks == [packet]


async def test_seed_tts_restored_recording_refreshes_each_caption_artifact() -> None:
    api = ProjectsApi(FakeClient())
    project = Project({"type": "audio", "modelId": "seed-tts-3-0", "numberOfMedia": 1}, api)
    api._projects.append(project)
    api._handle_job_state({"type": "jobStarted", "jobID": project.id, "imgID": "take"})
    job = project.job("take")
    assert job and job.has_speech_captions is None
    await job._sync_with_rest_data({"result": {"hasSpeechCaptions": True}})
    assert job.has_speech_captions is True
    api.media_download_url = AsyncMock(return_value="https://cdn.example/subtitles")
    for format, artifact in (("json", "speechCaptionsJson"), ("srt", "speechCaptionsSrt")):
        assert await job.get_speech_captions_url(format) == "https://cdn.example/subtitles"
        api.media_download_url.assert_awaited_with(
            {"jobId": project.id, "id": "take", "type": "complete", "artifact": artifact}
        )


async def test_seed_tts_audio_estimate_transmits_only_positive_safe_units() -> None:
    client = FakeClient()
    price = dict.fromkeys(("costInToken", "costInUSD", "costInSpark", "costInSogni"), "1")
    client.socket.get = AsyncMock(return_value={"quote": {"project": price}})
    api = ProjectsApi(client)
    options = dict(
        token_type="spark",
        model="seed-tts-3-0",
        duration=30,
        steps=1,
        number_of_media=2,
        network="fast",
        billing_mode="tokens",
    )
    for value in (20_000, None, 0, -1, True, 1.5, 2**53):
        await api.estimate_audio_cost(**options, characters=value)
        path, query = client.socket.get.await_args.args
        assert path == "/api/v1/job-audio/estimate/spark/seed-tts-3-0/30/1/2"
        assert query["network"] == "fast" and query["billingMode"] == "tokens"
        if value == 20_000:
            assert query["characters"] == value
        else:
            assert "characters" not in query


@pytest.mark.asyncio
@pytest.mark.parametrize("edition", [None, "seed-audio-1-5-uncensored"])
async def test_seed_audio_quote_request_and_completed_artifact(edition: str | None) -> None:
    api = ProjectsApi(FakeClient())
    source = "https://example.com/scene.mp4"
    api.client.socket.post = AsyncMock(return_value={"quoteId": "pinned"})
    quote = (
        await api.quote_seed_audio_translation(source, edition)
        if edition
        else await api.quote_seed_audio_translation(source)
    )
    api.client.socket.post.assert_awaited_once_with(
        "/api/v1/job-audio/quote",
        {
            "model": edition or "seed-audio-1-5",
            "seedAudioOperation": "translate",
            "referenceVideoUrls": [source],
            "tokenType": "spark",
            "numberOfMedia": 1,
        },
        timeout=190.0,
    )
    params = {
        "type": "audio",
        "modelId": edition or "seed-audio-1-5",
        "positivePrompt": "",
        "seedAudioOperation": "translate",
        "seedAudioQuoteId": quote["quoteId"],
        "seedAudioDubbing": {"targetLanguage": "es-MX"},
        "seedAudioInclude": ["video_url"],
    }
    frame = create_job_request_message("project", params, model_options("audio"))["keyFrames"][0]
    for field in ("seedAudioOperation", "seedAudioQuoteId", "seedAudioDubbing", "seedAudioInclude"):
        assert frame[field] == params[field]
    job = _seedance_project(api)._add_job(
        {
            "id": "dub",
            "projectId": "project",
            "status": "completed",
            "seedAudioArtifacts": [{"id": "video", "kind": "video"}],
        }
    )
    api.media_download_url = AsyncMock(return_value="signed-url")
    assert await job.get_seed_audio_artifact_url("video") == "signed-url"
    api.media_download_url.assert_awaited_once_with(
        {
            "jobId": job.project_id,
            "id": "dub",
            "type": "complete",
            "artifact": "seedAudio",
            "seedAudioArtifactId": "video",
        }
    )
    with pytest.raises(ValueError):
        await job.get_seed_audio_artifact_url("missing")


@pytest.mark.parametrize("full_text", [True, False])
def test_speech_request_keeps_voice_controls_and_clone_reference(full_text: bool) -> None:
    message = create_job_request_message(
        "speech-1",
        {
            "type": "audio",
            "modelId": "qwen3_tts_1.7b_voice_clone_bf16",
            "positivePrompt": "The compute is borrowed. The voice is yours.",
            "numberOfMedia": 1,
            "language": "Auto",
            "creativity": 0.9,
            "speaker": "ryan",
            "instruct": "warm and unhurried",
            "referenceText": "These are the exact words in the clip.",
            "fullText": full_text,
            "referenceAudio": True,
            "outputFormat": "wav",
        },
        model_options("audio"),
    )

    keyframe = message["keyFrames"][0]
    assert keyframe["speaker"] == "ryan"
    assert keyframe["instruct"] == "warm and unhurried"
    assert keyframe["referenceText"] == "These are the exact words in the clip."
    assert keyframe["fullText"] is full_text
    assert keyframe["hasReferenceAudio"] is True
    assert keyframe["language"] == "Auto"
    assert keyframe["creativity"] == 0.9
    assert keyframe["comfySampler"] is None
    assert keyframe["comfyScheduler"] is None
    assert message["outputFormat"] == "wav"


@pytest.mark.asyncio
async def test_speech_model_options_expose_voice_controls_without_music_controls() -> None:
    api = ProjectsApi(FakeClient())
    api.get_supported_models = AsyncMock(
        return_value=[
            {
                "id": "qwen3_tts_1.7b_voice_clone_bf16",
                "tier": "qwen3-tts-clone",
            }
        ]
    )
    api._get_model_tiers = AsyncMock(
        return_value={
            "qwen3-tts-clone": {
                "type": "audio",
                "steps": {"min": 1, "max": 1, "default": 1},
                "language": {"allowed": ["Auto", "English"], "default": "Auto"},
                "creativity": {"min": 0.1, "max": 2, "decimals": 1, "default": 0.9},
                "speaker": {"allowed": ["serena", "ryan"], "default": "serena"},
                "instruct": {"maxLength": 512, "required": False},
                "referenceText": {"maxLength": 1024},
                "fullText": {"default": False},
                "acceptInputAudio": True,
                "requiresReferenceAudio": True,
            }
        }
    )

    options = await api.get_model_options("qwen3_tts_1.7b_voice_clone_bf16")

    assert options["type"] == "audio"
    assert options["speaker"] == {"allowed": ["serena", "ryan"], "default": "serena"}
    assert options["instruct"] == {"maxLength": 512, "required": False}
    assert options["referenceText"] == {"maxLength": 1024}
    assert options["fullText"] == {"default": False}
    assert options["acceptsReferenceAudio"] is True
    assert options["requiresReferenceAudio"] is True
    assert "duration" not in options
    assert "sampler" not in options
    assert "scheduler" not in options


def test_minimax_h3_reference_request_uses_numbered_assets_and_frame_grid() -> None:
    message = create_job_request_message(
        "h3-reference",
        {
            "type": "video",
            "modelId": "minimax-h3-ref2va-fp8_r2v",
            "positivePrompt": "A character walks into frame and speaks.",
            "negativePrompt": "",
            "numberOfMedia": 1,
            "duration": 6,
            "referenceImage": True,
            "contextImages": [True],
            "referenceVideo": True,
            "referenceVideoDurations": [4],
            "referenceAudio": True,
            "width": 1024,
            "height": 768,
            "attribution": {
                "workloadKind": "agent_mediated",
                "operationId": "H3-OP",
            },
        },
        model_options("video"),
    )

    keyframe = message["keyFrames"][0]
    assert keyframe["fps"] == 24
    assert keyframe["frames"] == 141
    assert keyframe["hasReferenceImage"] is True
    assert keyframe["hasContextImage2"] is True
    assert keyframe["hasReferenceVideo1"] is True
    assert keyframe["referenceVideo1DurationSeconds"] == 4
    assert keyframe["hasReferenceAudio1"] is True
    assert message["workloadKind"] == "agent_mediated"
    assert message["operationId"] == "H3-OP"


@pytest.mark.parametrize(
    ("model", "fps", "duration", "frames", "quoted", "submitted"),
    [
        # They disagree by more than a second: quote the longer render.
        ("pixverse-v7", 24, 60, 73, 1441, 1441),
        ("happywan", 24, 12, 73, 289, 289),
        ("wan3.0-video", 30, 10, 91, 301, 301),
        ("seedance-2-5", 24, 10, 121, 241, 241),
        ("ltx25-22b-int8_t2v_distilled", 24, 6, 81, 145, 145),
        ("wan_v2.2-14b-fp8_t2v", 16, 6, 49, 97, 97),
        ("minimax-h3-fl2va-fp8_t2v", 24, 7, 124, 175, 175),
        # Exact frames with a placeholder or rounded duration: unchanged.
        ("pixverse-v7", 24, 5, 1441, 1441, 121),
        ("minimax-h3-fl2va-fp8_t2v", 24, 7, 158, 158, 175),
        ("ltx25-22b-int8_t2v_distilled", 24, 6, 137, 137, 145),
        ("pixverse-v7", 24, 0, 120, 120, None),
        ("pixverse-v7", 24, 6, 120, 120, 145),  # exactly one second apart
        ("seedance-2-5", 0, 30, 97, 97, None),
        ("ltx25-22b-int8_t2v_distilled", 6, 6, 33, 33, None),
        ("seedance-2-5", 23.976, 6, 120, 120, None),
        ("pixverse-v7", "24", 60, 73, 1441, None),
        ("pixverse-v7", 24, 60, "73", 1441, None),
        ("pixverse-v7", 24, "bad", 73, 73, None),
        # One field only, and sources that keep their own frame count: unchanged.
        ("pixverse-v7", 24, None, 120, 120, 120),
        ("pixverse-v7", 24, 5, None, 121, 121),
        ("flashvsr_v1.1_tiny_long_bf16", 24, 60, 121, 121, 121),
        ("sam3_video_segment_fp16", 24, 60, 121, 121, None),
    ],
)
async def test_video_estimate_covers_the_submitted_render(
    model, fps, duration, frames, quoted, submitted
):
    """create() lets duration win over frames, so a quote may not be shorter than that render."""
    client = FakeClient()
    costs = dict.fromkeys(("costInToken", "costInUSD", "costInSpark", "costInSogni"), "1")
    client.socket.get = AsyncMock(return_value={"quote": {"project": costs}})
    size = (1344, 768) if is_minimax_h3_model(model) else (1280, 720)
    params = {"width": size[0], "height": size[1], "fps": fps}
    if duration is not None:
        params["duration"] = duration
    if frames is not None:
        params["frames"] = frames
    if submitted is not None:
        upscale = model == sogni_client.FLASHVSR_VIDEO_UPSCALE_MODEL_ID
        source = {"referenceVideo": True, "upscaleResolution": 1080} if upscale else {}
        wire = create_job_request_message(
            "video",
            {
                "type": "video",
                "modelId": model,
                "positivePrompt": "" if upscale else "Pan",
                "numberOfMedia": 1,
                **params,
                **source,
            },
            model_options("video"),
        )["keyFrames"][0]
        assert wire["frames"] == submitted
    await ProjectsApi(client).estimate_video_cost(model=model, token_type="spark", **params)
    assert client.socket.get.await_args.args[0].endswith(f"/{quoted}/{fps}")


async def test_pixverse_mixed_inputs_fail_before_upload() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("video"))
    api._process_assets = AsyncMock()
    with pytest.raises(ApiError, match="start-frame"):
        await api.create(
            type="video",
            model_id="pixverse-v7",
            positive_prompt="Pan",
            number_of_media=1,
            reference_image=PNG,
            reference_audio_urls=["https://cdn.example.com/beat.mp3"],
        )
    api._process_assets.assert_not_awaited()
    assert not client.socket.sent


def test_wan3_and_seedance25_use_current_external_video_contracts() -> None:
    wan3 = create_job_request_message(
        "wan3",
        {
            "type": "video",
            "modelId": "wan3.0-video",
            "positivePrompt": "",
            "numberOfMedia": 1,
            "duration": 30,
            "referenceLinkUrl": "https://example.com/reference",
            "promptExtend": False,
            "ratio": "9:16",
            "watermark": False,
            "wan3TaskType": "extend",
        },
        model_options("video"),
    )["keyFrames"][0]
    assert wan3["fps"] == 30
    assert wan3["frames"] == 901
    assert wan3["referenceLinkURL"] == "https://example.com/reference"
    assert wan3["promptExtend"] is False
    assert wan3["ratio"] == "9:16"
    assert "watermark" not in wan3
    assert "wan3TaskType" not in wan3
    # 30 seconds is the maximum smartDuration used to reach implicitly, and the
    # retired field never reaches the wire.
    assert "smartDuration" not in wan3

    with pytest.raises(ApiError, match="promptExtend must be a boolean"):
        create_job_request_message(
            "wan3-invalid-prompt-expand",
            {
                "type": "video",
                "modelId": "wan3.0-video",
                "positivePrompt": "Keep this literal.",
                "numberOfMedia": 1,
                "promptExtend": "false",
            },
            model_options("video"),
        )

    # smartDuration is retired: it reserved the 30s maximum at admission while the
    # render usually came back far shorter. Rejected at the SDK boundary now.
    with pytest.raises(ApiError, match="smartDuration has been retired"):
        create_job_request_message(
            "wan3-smart-duration",
            {
                "type": "video",
                "modelId": "wan3.0-video",
                "positivePrompt": "Let the model pick.",
                "numberOfMedia": 1,
                "smartDuration": True,
            },
            model_options("video"),
        )

    # The retirement rejects the field's presence, not its value, so an explicit
    # false must fail the same way instead of quietly reading as "off".
    with pytest.raises(ApiError, match="smartDuration has been retired"):
        create_job_request_message(
            "wan3-smart-duration-false",
            {
                "type": "video",
                "modelId": "wan3.0-video",
                "positivePrompt": "Explicitly off.",
                "numberOfMedia": 1,
                "smartDuration": False,
            },
            model_options("video"),
        )

    # Enhanced accepts an end frame without a first frame and ignores legacy options.
    enhanced = create_job_request_message(
        "wan3-enhanced",
        {
            "type": "video",
            "modelId": "wan3.0-spicy-video",
            "positivePrompt": "Enhanced render.",
            "numberOfMedia": 1,
            "duration": 10,
            "referenceImageEnd": True,
            "watermark": True,
        },
        model_options("video"),
    )["keyFrames"][0]
    assert "watermark" not in enhanced
    assert enhanced["frames"] == 301

    with pytest.raises(ApiError, match="does not accept document or webpage references"):
        create_job_request_message(
            "wan3-enhanced-link",
            {
                "type": "video",
                "modelId": "wan3.0-spicy-video",
                "positivePrompt": "Enhanced render.",
                "numberOfMedia": 1,
                "duration": 10,
                "referenceLinkUrl": "https://example.com/ref",
            },
            model_options("video"),
        )

    request = create_job_request_message(
        "seedance25",
        {
            "type": "video",
            "modelId": "seedance-2-5",
            "positivePrompt": "Use the soundtrack as a loose timing reference.",
            "numberOfMedia": 1,
            "duration": 30,
            "seedanceTaskType": "reference",
            "referenceAudioUrls": ["https://cdn.example/audio.mp3"],
        },
        model_options("video"),
    )
    assert request["supportsSeedanceImageConsent"] is True
    seedance = request["keyFrames"][0]
    assert seedance["frames"] == 721
    assert seedance["seedanceTaskType"] == "reference"


def _seedance_request(**overrides: Any) -> dict[str, Any]:
    return create_job_request_message(
        "00000000-0000-4000-8000-000000000001",
        {
            "type": "video",
            "modelId": "seedance-2-5",
            "positivePrompt": "Continue @Video1 after the final frame.",
            "numberOfMedia": 1,
            "duration": 5,
            "width": 1280,
            "height": 720,
            **overrides,
        },
        model_options("video"),
    )


def test_seedance_sizes_skip_the_480px_video_minimum() -> None:
    # The server resolves Seedance sizes (a ratio and a band by area), so
    # Seedance's 21:9 480p size, 992x432, reaches the wire unchanged.
    for model_id in (
        "seedance-2-5",
        "seedance-2-5-uncensored",
        "seedance-2-0",
        "seedance-2-0-mini",
    ):
        keyframe = _seedance_request(modelId=model_id, width=992, height=432)["keyFrames"][0]
        assert (keyframe["width"], keyframe["height"]) == (992, 432)
    with pytest.raises(ValueError, match=r"Video height must greater or equal 480, got 432"):
        _seedance_request(modelId="wan_v2.2-14b-fp8_t2v_lightx2v", width=992, height=432)


def test_seedance25_export_options_reach_the_wire_and_are_validated() -> None:
    exported = _seedance_request(outputFormat="mov", returnLastFrame=True)
    assert exported["outputFormat"] == "mov"
    assert exported["keyFrames"][0]["returnLastFrame"] is True
    assert _seedance_request()["outputFormat"] == "mp4"
    assert "returnLastFrame" not in _seedance_request()["keyFrames"][0]
    # An explicit false is forwarded, like the TypeScript SDK.
    assert _seedance_request(returnLastFrame=False)["keyFrames"][0]["returnLastFrame"] is False

    with pytest.raises(ApiError, match=r"^Video outputFormat must be mp4 or mov\.$") as raised:
        _seedance_request(outputFormat="avi")
    assert raised.value.status == 400
    with pytest.raises(
        ApiError, match=r"^MOV output is supported only by Seedance 2\.5 and 2\.6, and HappyWan\.$"
    ):
        _seedance_request(modelId="seedance-2-0", outputFormat="mov")
    with pytest.raises(
        ApiError,
        match=r"^Last-frame export is supported only by Seedance 2\.5 and 2\.6, MiniMax H3, and HappyWan\.$",
    ):
        _seedance_request(modelId="seedance-2-0", returnLastFrame=True)
    with pytest.raises(ApiError, match=r"^returnLastFrame must be a boolean\.$"):
        _seedance_request(returnLastFrame="true")
    # Other video models keep mp4, which stays valid everywhere.
    assert _seedance_request(modelId="seedance-2-0", outputFormat="mp4")["outputFormat"] == "mp4"


@pytest.mark.parametrize(
    "model_id,steps",
    [
        ("minimax-h3-fl2va-fp8_t2v", 20),
        ("minimax-h3-ref2va-fp8_r2v", 20),
        ("minimax-h3-fastvideo-int8_t2v_turbo", 4),
    ],
)
def test_minimax_last_frame_export_is_explicit(model_id: str, steps: int) -> None:
    params = {
        "type": "video",
        "modelId": model_id,
        "positivePrompt": "Harbor at dusk",
        "numberOfMedia": 1,
        "width": 1344,
        "height": 768,
        "duration": 124 / 24,
        "steps": steps,
        "tokenType": "spark",
    }
    options = model_options("video")
    if "_r2v" in model_id:
        params["referenceImage"] = "uploaded-image"
    assert (
        "returnLastFrame"
        not in create_job_request_message("video", params, options)["keyFrames"][0]
    )
    for enabled in (True, False):
        wire = create_job_request_message("video", {**params, "returnLastFrame": enabled}, options)
        assert wire["keyFrames"][0]["returnLastFrame"] is enabled


@pytest.mark.parametrize(
    ("model_id", "images", "videos", "audios"),
    [
        ("seedance-2-5-uncensored", 30, 10, 10),
        ("seedance-2-5-flash-uncensored", 10, 5, 5),
    ],
)
def test_seedance25_uncensored_keeps_its_id_and_sku_limits(
    model_id: str, images: int, videos: int, audios: int
) -> None:
    def uncensored(**overrides: Any) -> dict[str, Any]:
        return _seedance_request(modelId=model_id, **overrides)

    def urls(kind: str, count: int, extension: str) -> list[str]:
        return [f"https://cdn.example/{kind}-{index}.{extension}" for index in range(count)]

    for task in ("edit", "extend"):
        frame = uncensored(
            referenceVideoUrls=["https://cdn.example/source.mp4"], seedanceTaskType=task
        )["keyFrames"][0]
        assert frame["modelID"] == model_id
        assert frame["seedanceTaskType"] == task
    audio_only = uncensored(
        referenceAudioUrls=["https://cdn.example/voice.mp3"], seedanceTaskType="reference"
    )
    assert audio_only["keyFrames"][0]["seedanceTaskType"] == "reference"
    with pytest.raises(ApiError, match="require seedanceTaskType"):
        uncensored(referenceVideoUrls=["https://cdn.example/source.mp4"])

    maximum = uncensored(
        referenceImageUrls=urls("image", images, "jpg"),
        referenceVideoUrls=urls("video", videos, "mp4"),
        referenceAudioUrls=urls("audio", audios, "mp3"),
        seedanceTaskType="reference",
    )["keyFrames"][0]
    assert len(maximum["referenceImageURLs"]) == images
    assert len(maximum["referenceVideoURLs"]) == videos
    assert len(maximum["referenceAudioURLs"]) == audios
    for field, kind, count, extension in (
        ("referenceImageUrls", "image", images + 1, "jpg"),
        ("referenceVideoUrls", "video", videos + 1, "mp4"),
        ("referenceAudioUrls", "audio", audios + 1, "mp3"),
    ):
        with pytest.raises(ApiError, match=f"{model_id} supports at most {count - 1}"):
            uncensored(**{field: urls(kind, count, extension)}, seedanceTaskType="reference")

    assert uncensored(duration=30)["keyFrames"][0]["frames"] == 30 * 24 + 1
    assert uncensored(duration=4)["keyFrames"][0]["frames"] == 4 * 24 + 1
    for duration in (31, 3):
        with pytest.raises(ValueError, match="between 4 and 30"):
            uncensored(duration=duration)

    exported = uncensored(outputFormat="mov", returnLastFrame=True)
    assert exported["outputFormat"] == "mov"
    assert exported["keyFrames"][0]["returnLastFrame"] is True


@pytest.mark.parametrize("model_id", ["seedance-2-5-flash", "seedance-2-5-flash-uncensored"])
def test_seedance_flash_rejects_1080p_and_draft(model_id: str) -> None:
    with pytest.raises(ApiError, match="480p and 720p"):
        _seedance_request(modelId=model_id, width=1920, height=1080)
    with pytest.raises(ApiError, match="draft mode"):
        _seedance_request(modelId=model_id, seedanceDraft=True)


def _urls(kind: str, count: int, extension: str) -> list[str]:
    return [f"https://cdn.example/{kind}-{index}.{extension}" for index in range(count)]


@pytest.mark.parametrize(
    ("model_id", "images", "videos", "audios", "largest"),
    [
        ("seedance-2-6", 30, 10, 10, (3840, 2160)),
        ("seedance-2-6-uncensored", 30, 10, 10, (3840, 2160)),
        ("seedance-2-6-flash", 10, 5, 5, (1920, 1080)),
        ("seedance-2-6-flash-uncensored", 10, 5, 5, (1920, 1080)),
    ],
)
def test_seedance26_keeps_its_id_limits_and_options(
    model_id: str, images: int, videos: int, audios: int, largest: tuple[int, int]
) -> None:
    def v26(**overrides: Any) -> dict[str, Any]:
        return _seedance_request(modelId=model_id, **overrides)

    width, height = largest
    maximum = v26(
        referenceImageUrls=_urls("image", images, "jpg"),
        referenceVideoUrls=_urls("video", videos, "mp4"),
        referenceAudioUrls=_urls("audio", audios, "mp3"),
        seedanceTaskType="reference",
        duration=30,
        width=width,
        height=height,
        outputFormat="mov",
        returnLastFrame=True,
    )
    frame = maximum["keyFrames"][0]
    assert frame["modelID"] == model_id
    assert maximum["supportsSeedanceImageConsent"] is True
    assert len(frame["referenceImageURLs"]) == images
    assert len(frame["referenceVideoURLs"]) == videos
    assert len(frame["referenceAudioURLs"]) == audios
    assert frame["frames"] == 30 * 24 + 1
    assert (frame["width"], frame["height"]) == largest
    assert maximum["outputFormat"] == "mov"
    assert frame["returnLastFrame"] is True

    for size in ((1280, 720), (1920, 1080)):
        assert (v26(width=size[0], height=size[1])["keyFrames"][0]["width"]) == size[0]
    # Audio-only loose references are valid, as on Seedance 2.5.
    audio_only = v26(
        referenceAudioUrls=["https://cdn.example/voice.mp3"], seedanceTaskType="reference"
    )
    assert audio_only["keyFrames"][0]["seedanceTaskType"] == "reference"
    for task in ("edit", "extend"):
        edited = v26(referenceVideoUrls=["https://cdn.example/source.mp4"], seedanceTaskType=task)
        assert edited["keyFrames"][0]["seedanceTaskType"] == task
    with pytest.raises(ApiError, match=r"^Seedance 2\.6 loose-reference requests require"):
        v26(referenceVideoUrls=["https://cdn.example/source.mp4"])
    with pytest.raises(
        ApiError, match=r"^Seedance 2\.6 edit requires at least one reference video"
    ):
        v26(seedanceTaskType="edit")
    with pytest.raises(ApiError, match=f"{model_id} supports at most {images} image assets"):
        v26(referenceImageUrls=_urls("image", images + 1, "jpg"), seedanceTaskType="reference")
    for duration in (31, 3):
        with pytest.raises(ValueError, match="between 4 and 30"):
            v26(duration=duration)
    # Draft mode stays Seedance 2.5 only.
    with pytest.raises(ApiError, match="supported only by Seedance 2.5"):
        v26(seedanceDraft=True)
    # 2.6 has no 480p tier, including the 21:9 480p canvas; 2.6 Flash renders 480p.
    for small in ((854, 480), (992, 432)):
        if "flash" in model_id:
            assert v26(width=small[0], height=small[1])["keyFrames"][0]["width"] == small[0]
        else:
            with pytest.raises(ApiError, match="720p"):
                v26(width=small[0], height=small[1])


@pytest.mark.parametrize("model_id", ["seedance-2-6", "seedance-2-6-uncensored"])
def test_seedance26_rejects_480p(model_id: str) -> None:
    with pytest.raises(ApiError, match=r"^Seedance 2\.6 supports 720p, 1080p, and 4K\.$"):
        _seedance_request(modelId=model_id, width=854, height=480)


@pytest.mark.parametrize("model_id", ["seedance-2-6-flash", "seedance-2-6-flash-uncensored"])
def test_seedance26_flash_accepts_480p_and_rejects_4k(model_id: str) -> None:
    for width, height in ((854, 480), (480, 854), (640, 640), (992, 432)):
        frame = _seedance_request(modelId=model_id, width=width, height=height)["keyFrames"][0]
        assert (frame["width"], frame["height"]) == (width, height)
    with pytest.raises(ApiError, match=r"^Seedance 2\.6 Flash supports 480p, 720p, and 1080p\.$"):
        _seedance_request(modelId=model_id, width=3840, height=2160)


@pytest.mark.asyncio
async def test_seedance26_estimates_validate_the_size_band() -> None:
    api = ProjectsApi(FakeClient())
    api.client.socket.get = AsyncMock(
        return_value={
            "quote": {
                "project": {"costInToken": 1, "costInUSD": 0.1, "costInSpark": 2, "costInSogni": 3}
            }
        }
    )
    await api.estimate_video_cost(
        model="seedance-2-6", token_type="spark", width=1920, height=1080, duration=20, fps=24
    )
    path, _query = api.client.socket.get.await_args.args
    assert path.endswith("/spark/seedance-2-6/1920/1080/481/24")
    with pytest.raises(ApiError, match="Seedance 2.6 supports 720p"):
        await api.estimate_video_cost(
            model="seedance-2-6", token_type="spark", width=854, height=480, duration=5, fps=24
        )
    await api.estimate_video_cost(
        model="seedance-2-6-flash", token_type="spark", width=854, height=480, duration=5, fps=24
    )
    path, _query = api.client.socket.get.await_args.args
    assert path.endswith("/spark/seedance-2-6-flash/854/480/121/24")
    with pytest.raises(ApiError, match="Seedance 2.6 Flash supports 480p, 720p, and 1080p"):
        await api.estimate_video_cost(
            model="seedance-2-6-flash",
            token_type="spark",
            width=3840,
            height=2160,
            duration=5,
            fps=24,
        )


@pytest.mark.parametrize("model_id", ["seedance-2-0-mini", "seedance-2-0-mini-uncensored"])
def test_seedance_mini_uncensored_keeps_its_id_and_every_mini_limit(model_id: str) -> None:
    def mini(**overrides: Any) -> dict[str, Any]:
        return _seedance_request(modelId=model_id, **overrides)

    def urls(kind: str, count: int, extension: str) -> list[str]:
        return [f"https://cdn.example/{kind}-{index}.{extension}" for index in range(count)]

    maximum = mini(
        referenceImageUrls=urls("image", 6, "jpg"),
        referenceVideoUrls=urls("video", 3, "mp4"),
        referenceAudioUrls=urls("audio", 3, "mp3"),
    )["keyFrames"][0]
    assert maximum["modelID"] == model_id
    assert len(maximum["referenceImageURLs"]) == 6
    assert len(maximum["referenceVideoURLs"]) == 3
    assert len(maximum["referenceAudioURLs"]) == 3
    assert (
        len(mini(referenceImageUrls=urls("image", 9, "jpg"))["keyFrames"][0]["referenceImageURLs"])
        == 9
    )
    for overrides, message in (
        ({"referenceImageUrls": urls("image", 10, "jpg")}, "at most 9 image"),
        ({"referenceVideoUrls": urls("video", 4, "mp4")}, "at most 3 video"),
        (
            {
                "referenceImageUrls": urls("image", 1, "jpg"),
                "referenceAudioUrls": urls("audio", 4, "mp3"),
            },
            "at most 3 audio",
        ),
        (
            {
                "referenceImageUrls": urls("image", 9, "jpg"),
                "referenceVideoUrls": urls("video", 3, "mp4"),
                "referenceAudioUrls": urls("audio", 1, "mp3"),
            },
            "at most 12 total",
        ),
    ):
        with pytest.raises(ApiError, match=f"{model_id} supports {message}"):
            mini(**overrides)
    with pytest.raises(ApiError, match="audio references require at least one image or video"):
        mini(referenceAudioUrls=["https://cdn.example/voice.mp3"])
    with pytest.raises(
        ApiError, match=r"^seedanceTaskType is supported only by Seedance 2\.5 and 2\.6\.$"
    ):
        mini(referenceVideoUrls=["https://cdn.example/source.mp4"], seedanceTaskType="edit")

    assert mini(duration=15)["keyFrames"][0]["frames"] == 15 * 24 + 1
    assert mini(duration=4)["keyFrames"][0]["frames"] == 4 * 24 + 1
    for duration in (16, 3):
        with pytest.raises(ValueError, match="between 4 and 15"):
            mini(duration=duration)
    with pytest.raises(ApiError, match="only by Seedance 2.5"):
        mini(outputFormat="mov")
    with pytest.raises(ApiError, match="only by Seedance 2.5"):
        mini(returnLastFrame=True)


@pytest.mark.asyncio
async def test_api_key_refusal_preserves_limit_without_changing_existing_errors() -> None:
    limit = {
        "window": "daily",
        "currency": "spark",
        "limit": "25",
        "used": "24.5",
        "requested": "1.2",
        "resetAt": 1790899200000,
    }
    api = ProjectsApi(FakeClient())
    events: list[dict[str, Any]] = []
    api.on("project", events.append)
    api.on("job", events.append)
    for code in sogni_client.API_KEY_ERROR_CODES.values():
        for img_id in (None, "job"):
            details = {"apiKeyLimit": limit} if code in (4202, 4203, 4204) else {}
            api._handle_job_error(
                {
                    "jobID": "project",
                    "imgID": img_id,
                    "error": str(code),
                    "error_message": "This key does not allow this request.",
                    **details,
                }
            )
            error = events[-1]["error"]
            assert error == {
                "code": code,
                "message": "This key does not allow this request.",
                **details,
            }
            assert not sogni_client.is_model_consent_required_error(error)
            assert ProjectError(error).api_key_limit == details.get("apiKeyLimit")
    api._handle_job_error({"jobID": "old", "error": "4102", "error_message": "Too long."})
    assert events[-1]["error"] == {"code": 4102, "message": "Too long."}


@pytest.mark.asyncio
async def test_model_consent_refusal_keeps_the_agreement_on_the_project_error() -> None:
    consent = {"key": "seedance-2-5-uncensored", "version": 1, "modelId": "seedance-2-5-uncensored"}
    message = (
        "Seedance 2.5 Uncensored requires a one-time likeness and consent agreement. "
        "Review and accept it in the Sogni app, then try again."
    )
    api = ProjectsApi(FakeClient())
    project = Project(
        {
            "type": "video",
            "modelId": "seedance-2-5-uncensored",
            "positivePrompt": "Harbor at dusk",
            "numberOfMedia": 1,
        },
        api,
    )
    api._projects.append(project)
    events: list[dict[str, Any]] = []
    api.on("project", events.append)
    waiting = asyncio.create_task(project.wait_for_completion())

    api._handle_job_error(
        {
            "jobID": project.id,
            "isFromWorker": False,
            "error": "4103",
            "error_message": message,
            "consentRequired": consent,
        }
    )

    with pytest.raises(ProjectError, match="one-time likeness and consent agreement") as raised:
        await waiting
    assert raised.value.code == sogni_client.MODEL_CONSENT_REQUIRED_ERROR_CODE == 4103
    assert raised.value.error["consentRequired"] == consent
    assert raised.value.consent_required == consent
    assert raised.value.consentRequired == consent
    assert sogni_client.is_model_consent_required_error(raised.value)
    assert events[0]["error"] == {"code": 4103, "message": message, "consentRequired": consent}

    # Other job errors carry no agreement.
    api._handle_job_error({"jobID": "other", "error": "4102", "error_message": "Too long."})
    assert "consentRequired" not in events[-1]["error"]
    assert not sogni_client.is_model_consent_required_error(events[-1]["error"])


@pytest.mark.asyncio
async def test_mini_uncensored_consent_refusal_names_the_shared_agreement() -> None:
    # Seedance 2.0 Mini Uncensored shares the Seedance 2.5 Uncensored agreement:
    # the key stays the shared one and modelId names the refused model.
    consent = {
        "key": "seedance-2-5-uncensored",
        "version": 2,
        "modelId": "seedance-2-0-mini-uncensored",
    }
    message = (
        "Seedance 2.0 Mini Uncensored requires a one-time likeness and consent agreement. "
        "Review and accept it in the Sogni app, then try again."
    )
    api = ProjectsApi(FakeClient())
    project = Project(
        {
            "type": "video",
            "modelId": "seedance-2-0-mini-uncensored",
            "positivePrompt": "Harbor at dusk",
            "numberOfMedia": 1,
        },
        api,
    )
    api._projects.append(project)
    waiting = asyncio.create_task(project.wait_for_completion())

    api._handle_job_error(
        {
            "jobID": project.id,
            "isFromWorker": False,
            "error": "4103",
            "error_message": message,
            "consentRequired": consent,
        }
    )

    with pytest.raises(ProjectError) as raised:
        await waiting
    assert str(raised.value) == message
    assert raised.value.code == sogni_client.MODEL_CONSENT_REQUIRED_ERROR_CODE
    assert raised.value.consent_required == consent
    assert sogni_client.is_model_consent_required_error(raised.value)


async def test_model_not_yet_available_refusal_keeps_the_socket_message() -> None:
    message = (
        "This model is not yet available, try Wan 3 Spicy or MiniMax H3 video in the meantime."
    )
    api = ProjectsApi(FakeClient())
    project = Project(
        {
            "type": "video",
            "modelId": "seedance-2-5-uncensored",
            "positivePrompt": "Harbor at dusk",
            "numberOfMedia": 1,
        },
        api,
    )
    api._projects.append(project)
    events: list[dict[str, Any]] = []
    api.on("project", events.append)
    waiting = asyncio.create_task(project.wait_for_completion())

    api._handle_job_error(
        {
            "jobID": project.id,
            "isFromWorker": False,
            "error": "4104",
            "modelId": "seedance-2-5-uncensored",
            "error_message": message,
        }
    )

    with pytest.raises(ProjectError) as raised:
        await waiting
    assert str(raised.value) == message
    assert raised.value.code == sogni_client.MODEL_NOT_YET_AVAILABLE_ERROR_CODE == 4104
    assert raised.value.consent_required is None
    assert not sogni_client.is_model_consent_required_error(raised.value)
    assert events[0]["error"] == {"code": 4104, "message": message}


@pytest.mark.parametrize("model", ["seedance-2-5", "seedance-2-5-uncensored"])
def test_seedance_draft_and_finalize_wire_contract(model: str) -> None:
    frame = _seedance_request(modelId=model, seedanceDraft=True)["keyFrames"][0]
    assert frame["seedanceDraft"] is True
    assert frame["frames"] == 121
    assert "seedanceDraftJobId" not in frame
    params = {
        "type": "video",
        "modelId": model,
        "positivePrompt": "",
        "numberOfMedia": 1,
        "seedanceDraftJobId": "draft-job",
    }
    final = create_job_request_message("final", params, model_options("video"))["keyFrames"][0]
    assert final["seedanceDraftJobId"] == "draft-job"
    assert final["positivePrompt"] == "Finalize the Seedance 2.5 draft at 1080p."
    assert "seedanceDraft" not in final
    assert "seedanceDraftFinalResolution" not in final
    for resolution in ("1080p", "4k"):
        selected = create_job_request_message(
            "final", {**params, "seedanceDraftFinalResolution": resolution}, model_options("video")
        )["keyFrames"][0]
        assert selected["seedanceDraftFinalResolution"] == resolution
        assert selected["seedanceDraftJobId"] == "draft-job"
        assert "frames" not in selected
        assert "ratio" not in selected
    direct = _seedance_request(modelId=model, width=3840, height=2160)["keyFrames"][0]
    assert (direct["width"], direct["height"]) == (3840, 2160)
    assert "seedanceDraftFinalResolution" not in direct
    assert _seedance_request(seedanceDraft=False) == _seedance_request()


@pytest.mark.parametrize(
    "extra",
    [
        {"seedanceDraft": "true"},
        {"seedanceDraft": None},
        {"seedanceDraftJobId": " "},
        {"seedanceDraftJobId": 1},
        {"seedanceDraft": True, "seedanceDraftJobId": "draft-job"},
        {"modelId": "seedance-2-0", "seedanceDraft": True},
        {"modelId": "seedance-2-0", "seedanceDraftJobId": "draft-job"},
        {"seedanceDraftFinalResolution": "4k"},
        {"seedanceDraftJobId": "draft-job", "seedanceDraftFinalResolution": None},
        {"seedanceDraftJobId": "draft-job", "seedanceDraftFinalResolution": "720p"},
        {"seedanceDraftJobId": "draft-job", "seedanceDraftFinalResolution": "4K"},
        {"seedanceDraftJobId": "draft-job", "seedanceDraftFinalResolution": []},
    ],
)
def test_seedance_draft_rejects_invalid_fields(extra: dict[str, Any]) -> None:
    with pytest.raises(ApiError, match="[Ss]eedance"):
        _seedance_request(**extra)


@pytest.mark.parametrize(
    "field,value",
    [
        ("referenceImage", PNG),
        ("referenceImageEnd", PNG),
        ("referenceImageUrls", ["https://cdn.example/image.jpg"]),
        ("referenceVideo", b"video"),
        ("referenceVideoUrls", ["https://cdn.example/video.mp4"]),
        ("referenceAudio", MP3),
        ("referenceAudioUrls", ["https://cdn.example/audio.mp3"]),
        ("referenceAudioIdentity", MP3),
        ("duration", 5),
        ("frames", 121),
        ("ratio", "16:9"),
        ("seed", 0),
        ("generateAudio", False),
        ("seedanceTaskType", "reference"),
    ],
)
def test_seedance_finalize_rejects_overriding_draft_inputs(field: str, value: Any) -> None:
    params = {
        "type": "video",
        "modelId": "seedance-2-5",
        "positivePrompt": "",
        "numberOfMedia": 1,
        "seedanceDraftJobId": "draft-job",
        field: value,
    }
    with pytest.raises(ApiError, match=f"remove {field}"):
        create_job_request_message("final", params, model_options("video"))


@pytest.mark.parametrize("count", [0, 2, True, "1"])
def test_seedance_finalize_is_one_render(count: Any) -> None:
    params = {
        "type": "video",
        "modelId": "seedance-2-5",
        "positivePrompt": "",
        "numberOfMedia": count,
        "seedanceDraftJobId": "draft-job",
    }
    with pytest.raises(ApiError, match="numberOfMedia must be 1"):
        create_job_request_message("final", params, model_options("video"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra,expected",
    [
        ({"seedance_draft": True}, {"seedanceDraft": "1"}),
        ({"seedance_draft": False}, {}),
        ({"seedance_draft_job_id": "draft-job"}, {"seedanceDraftJobId": "draft-job"}),
        (
            {"seedance_draft_job_id": "draft-job", "seedance_draft_final_resolution": "4k"},
            {"seedanceDraftJobId": "draft-job", "seedanceDraftFinalResolution": "4k"},
        ),
        (
            {"seedance_draft_job_id": "draft-job", "seedance_draft_final_resolution": "1080p"},
            {"seedanceDraftJobId": "draft-job", "seedanceDraftFinalResolution": "1080p"},
        ),
    ],
)
async def test_seedance_draft_estimates_forward_python_fields(extra, expected) -> None:
    api = ProjectsApi(FakeClient())
    api.client.socket.get = AsyncMock(
        return_value={
            "quote": {
                "project": {"costInToken": 1, "costInUSD": 0.1, "costInSpark": 2, "costInSogni": 3}
            }
        }
    )
    await api.estimate_video_cost(
        model="seedance-2-5", token_type="spark", width=864, height=496, duration=8, fps=24, **extra
    )
    path, query = api.client.socket.get.await_args.args
    assert path.endswith("/spark/seedance-2-5/864/496/193/24")
    assert {
        key: value for key, value in query.items() if key.startswith("seedanceDraft")
    } == expected


@pytest.mark.asyncio
async def test_seedance_draft_metadata_survives_socket_and_rest_updates() -> None:
    api = ProjectsApi(FakeClient())
    project = _seedance_project(api)
    events: list[dict[str, Any]] = []
    api.on("job", events.append)
    expiry = "2026-11-17T20:00:00.000Z"
    await api._apply_job_result(
        {
            "jobID": project.id,
            "imgID": "draft-job",
            "resultUrl": "https://cdn.example/draft.mp4",
            "seedanceDraft": True,
            "seedanceDraftExpiresAt": expiry,
            "vendorTaskId": "never-expose",
        }
    )
    job = project.job("draft-job")
    assert job is not None
    assert job.seedance_draft is job.seedanceDraft is True
    assert job.seedance_draft_expires_at == job.seedanceDraftExpiresAt == expiry
    event = [item for item in events if item.get("type") == "completed"][-1]
    assert event["seedanceDraft"] is True
    assert event["seedanceDraftExpiresAt"] == expiry
    assert "vendorTaskId" not in event
    await job._sync_with_rest_data(
        {
            "imgID": job.id,
            "status": "jobCompleted",
            "seedanceDraftJobId": "top-level-draft",
            "seedanceDraftFinalResolution": "4k",
            "result": {
                "seedanceDraftJobId": "receipt-draft",
                "seedanceDraftFinalResolution": "1080p",
            },
        }
    )
    assert job.seedance_draft_job_id == job.seedanceDraftJobId == "top-level-draft"
    assert job.seedance_draft_final_resolution == job.seedanceDraftFinalResolution == "4k"
    await job._sync_with_rest_data({"imgID": job.id, "status": "jobCompleted"})
    assert job.seedance_draft is True
    assert job.seedance_draft_expires_at == expiry
    assert job.seedance_draft_job_id == "top-level-draft"
    assert job.seedance_draft_final_resolution == "4k"


@pytest.mark.asyncio
@pytest.mark.parametrize("replay", [False, True])
async def test_seedance_draft_metadata_restores_from_nested_receipts(replay: bool) -> None:
    api = ProjectsApi(FakeClient())
    project = _seedance_project(api)
    events: list[dict[str, Any]] = []
    api.on("job", events.append)
    metadata = {
        "seedanceDraft": True,
        "seedanceDraftExpiresAt": "2026-11-17T20:00:00.000Z",
        "seedanceDraftJobId": "source-draft",
        "seedanceDraftFinalResolution": "4k",
    }
    record = {
        "status": "completed",
        "imageCount": 1,
        "completedWorkerJobs": [
            {
                "imgID": "restored-draft",
                "status": "jobCompleted",
                "resultUrl": "https://cdn.example/draft.mp4",
                "result": {**metadata, "vendorTaskId": "never-expose"},
            }
        ],
    }
    if replay:
        await api._replay_raw_project(project, record, False)
        event = [item for item in events if item.get("type") == "completed"][-1]
        assert {key: event[key] for key in metadata} == metadata
        assert "vendorTaskId" not in event
    else:
        api.get = AsyncMock(return_value=record)
        await project._sync_to_server()
    job = project.job("restored-draft")
    assert job is not None
    assert {key: job.to_dict()[key] for key in metadata} == metadata


def _seedance_project(api: ProjectsApi) -> Project:
    project = Project(
        {
            "type": "video",
            "modelId": "seedance-2-5",
            "positivePrompt": "Harbor at dusk",
            "numberOfMedia": 1,
            "outputFormat": "mov",
            "returnLastFrame": True,
        },
        api,
    )
    api._projects.append(project)
    return project


@pytest.mark.asyncio
async def test_seedance25_job_result_carries_the_exported_last_frame() -> None:
    api = ProjectsApi(FakeClient())
    project = _seedance_project(api)
    events: list[dict[str, Any]] = []
    api.on("job", events.append)
    api._handle_job_state({"type": "jobStarted", "jobID": project.id, "imgID": "clip-1"})

    await api._apply_job_result(
        {
            "jobID": project.id,
            "imgID": "clip-1",
            "resultUrl": "https://cdn.example/clip.mov",
            "lastFrameUrl": "https://cdn.example/clip-last.png",
            "lastFrameKey": "clip-1/lastFrame.png",
            "outputFormat": "mov",
            "triggeredNSFWFilter": False,
        }
    )

    job = project.job("clip-1")
    assert job is not None
    assert job.last_frame_url == job.lastFrameUrl == "https://cdn.example/clip-last.png"
    assert job.to_dict()["lastFrameKey"] == "clip-1/lastFrame.png"
    assert job.to_dict()["outputFormat"] == "mov"
    completed = [event for event in events if event.get("type") == "completed"]
    assert completed[-1]["lastFrameUrl"] == "https://cdn.example/clip-last.png"
    assert completed[-1]["outputFormat"] == "mov"
    assert completed[-1]["lastFrameKey"] == "clip-1/lastFrame.png"

    api.media_download_url = AsyncMock(return_value="https://cdn.example/clip-last-fresh.png")
    assert await job.get_last_frame_url() == "https://cdn.example/clip-last-fresh.png"
    api.media_download_url.assert_awaited_once_with(
        {"jobId": project.id, "id": "clip-1", "type": "complete", "artifact": "lastFrame"}
    )
    assert job.last_frame_url == "https://cdn.example/clip-last-fresh.png"

    # A result without export fields leaves the job's known values alone.
    await job._sync_with_rest_data({"imgID": "clip-1", "status": "jobCompleted"})
    assert job.last_frame_url == "https://cdn.example/clip-last-fresh.png"
    assert job.to_dict()["outputFormat"] == "mov"


@pytest.mark.asyncio
async def test_seedance25_export_fields_are_read_from_rest_records_and_receipts() -> None:
    api = ProjectsApi(FakeClient())
    project = _seedance_project(api)
    api.get = AsyncMock(
        return_value={
            "status": "completed",
            "imageCount": 1,
            "completedWorkerJobs": [
                {
                    "imgID": "rest-clip",
                    "status": "jobCompleted",
                    "worker": {"name": "seedance"},
                    "resultUrl": "https://cdn.example/rest.mov",
                    "result": {
                        "lastFrameUrl": "https://cdn.example/rest-last.png",
                        "lastFrameKey": "rest-clip/lastFrame.png",
                        "outputFormat": "mov",
                    },
                },
            ],
        }
    )

    await project._sync_to_server()

    job = project.job("rest-clip")
    assert job is not None
    assert job.last_frame_url == "https://cdn.example/rest-last.png"
    assert job.to_dict()["lastFrameKey"] == "rest-clip/lastFrame.png"
    assert job.to_dict()["outputFormat"] == "mov"

    # A top-level field wins over the receipt.
    await job._sync_with_rest_data(
        {
            "imgID": "rest-clip",
            "status": "jobCompleted",
            "lastFrameUrl": "https://cdn.example/top-level-last.png",
            "result": {"lastFrameUrl": "https://cdn.example/receipt-last.png"},
        }
    )
    assert job.last_frame_url == "https://cdn.example/top-level-last.png"


@pytest.mark.asyncio
async def test_seedance25_replayed_completion_carries_the_exported_last_frame() -> None:
    api = ProjectsApi(FakeClient())
    project = _seedance_project(api)
    events: list[dict[str, Any]] = []
    api.on("job", events.append)

    await api._replay_raw_project(
        project,
        {
            "completedWorkerJobs": [
                {
                    "imgID": "replayed-clip",
                    "status": "jobCompleted",
                    "resultUrl": "https://cdn.example/replayed.mov",
                    "result": {
                        "lastFrameUrl": "https://cdn.example/replayed-last.png",
                        "outputFormat": "mov",
                    },
                }
            ]
        },
        False,
    )

    completed = [event for event in events if event.get("type") == "completed"]
    assert completed[-1]["jobId"] == "replayed-clip"
    assert completed[-1]["lastFrameUrl"] == "https://cdn.example/replayed-last.png"
    assert completed[-1]["outputFormat"] == "mov"
    job = project.job("replayed-clip")
    assert job is not None
    assert job.last_frame_url == "https://cdn.example/replayed-last.png"


@pytest.mark.asyncio
async def test_queue_eta_liveness_and_eta_confidence_are_observable() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project(
        {
            "type": "video",
            "modelId": "seedance-2-5",
            "positivePrompt": "queued",
            "numberOfMedia": 1,
        },
        api,
    )
    api._projects.append(project)

    api._handle_job_state(
        {
            "type": "queued",
            "jobID": project.id,
            "queuePosition": 2,
            "estimatedStartSeconds": 90,
            "queueStatus": "waiting",
        }
    )
    assert project.queue_status == "waiting"
    assert project.estimated_start_at is not None

    api._handle_job_state({"type": "jobStarted", "jobID": project.id, "imgID": "job-eta"})
    api._handle_job_progress(
        {
            "jobID": project.id,
            "imgID": "job-eta",
            "progress": 0.1,
            "etaMin": 40,
            "etaMax": 80,
        }
    )
    job = project.job("job-eta")
    assert job is not None
    assert job.eta_range == {"min": 40, "max": 80}
    assert project.estimated_start_at is None
    assert project.queue_status is None

    api._list_active_project_ids = AsyncMock(return_value=[project.id])
    api.get = AsyncMock(side_effect=AssertionError("REST must not be used for an active project"))
    project._last_updated = project_now() - timedelta(minutes=3)
    await project._check_for_timeout()
    assert project.status == "processing"
    api.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancel_waits_for_server_confirmation_and_deduplicates_requests() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project(
        {
            "type": "image",
            "modelId": "flux1-schnell-fp8",
            "positivePrompt": "cancel",
            "numberOfMedia": 1,
        },
        api,
    )
    api._projects.append(project)

    async def confirm(message_type: str, data: Any) -> None:
        client.socket.sent.append((message_type, data))
        client.socket.emit("artistCancelConfirmation", {"jobID": project.id, "didCancel": True})

    client.socket.send = AsyncMock(side_effect=confirm)
    await asyncio.gather(api.cancel(project.id), api.cancel(project.id))

    assert client.socket.send.await_count == 1
    assert project.status == "canceled"
    assert project not in api.tracked_projects


@pytest.mark.asyncio
async def test_lora_catalog_is_scoped_cached_and_exposes_constraints() -> None:
    client = FakeClient(
        [
            {
                "data": {
                    "lastUpdated": "2026-08-26T00:00:00Z",
                    "loras": [
                        {"loraId": "warm", "modelIds": ["krea2_turbo_fp8_scaled"]},
                        {"loraId": "other", "modelIds": ["z_image_bf16"]},
                    ],
                    "constraints": {"maxPerRequest": 4, "minStrength": -2, "maxStrength": 2},
                }
            },
            {
                "data": {
                    "lastUpdated": "2026-08-26T00:00:00Z",
                    "loras": [
                        {"loraId": "warm", "modelIds": ["krea2_turbo_fp8_scaled"]},
                        {"loraId": "other", "modelIds": ["z_image_bf16"]},
                    ],
                    "models": ["krea2_turbo_fp8_scaled", "z_image_bf16"],
                    "constraints": {"maxPerRequest": 4, "minStrength": -2, "maxStrength": 2},
                }
            },
        ]
    )
    api = ProjectsApi(client)

    first = await api.available_loras(model_id="krea2_turbo_fp8_scaled")
    second = await api.available_loras(model_id="krea2_turbo_fp8_scaled")

    assert [item["loraId"] for item in first["loras"]] == ["warm"]
    assert second == first
    assert (await api.get_lora("warm"))["loraId"] == "warm"
    assert await api.lora_constraints() == {
        "maxPerRequest": 4,
        "minStrength": -2,
        "maxStrength": 2,
    }


@pytest.mark.asyncio
async def test_create_normalizes_python_names_uploads_assets_and_annotates_content_types() -> None:
    client = FakeClient(
        [
            {"data": {"uploadUrl": "https://upload.example/image"}},
            {"data": {"uploadUrl": "https://upload.example/audio"}},
        ],
        app_source="python-tests",
    )
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("video"))

    project = await api.create(
        type="video",
        model_id="ltx23-22b-fp8_i2v_distilled",
        positive_prompt="portrait speaking",
        number_of_media=1,
        duration=1,
        reference_image=PNG,
        reference_audio_identity=MP3,
    )

    assert project.params["modelId"] == "ltx23-22b-fp8_i2v_distilled"
    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    assert request["appSource"] == "python-tests"
    keyframe = request["keyFrames"][0]
    assert keyframe["hasReferenceImage"] is True
    assert keyframe["hasReferenceAudioIdentity"] is True
    assert keyframe["referenceImageContentType"] == "image/png"
    assert keyframe["referenceAudioIdentityContentType"] == "audio/mpeg"
    assert keyframe["referenceAudioContentType"] == "audio/mpeg"
    assert [
        (call["path"], call["params"]) for call in client.rest.calls if call["method"] == "GET"
    ] == [
        (
            "/v1/image/uploadUrl",
            {
                "imageId": ANY,
                "jobId": project.id,
                "type": "referenceImage",
                "contentType": "image/png",
            },
        ),
        (
            "/v1/media/uploadUrl",
            {
                "jobId": project.id,
                "type": "referenceAudio",
                "contentType": "audio/mpeg",
            },
        ),
    ]
    puts = [call for call in client.rest.calls if call["method"] == "PUT"]
    assert [call["content_type"] for call in puts] == ["image/png", "audio/mpeg"]


@pytest.mark.asyncio
async def test_voice_clone_uploads_reference_audio_and_annotates_its_type() -> None:
    client = FakeClient([{"data": {"uploadUrl": "https://upload.example/voice"}}])
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("audio"))

    project = await api.create(
        type="audio",
        model_id="qwen3_tts_1.7b_voice_clone_bf16",
        positive_prompt="The compute is borrowed. The voice is yours.",
        number_of_media=1,
        reference_audio=MP3,
        reference_text="These are the exact words in the clip.",
        full_text=True,
        output_format="wav",
    )

    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    keyframe = request["keyFrames"][0]
    assert keyframe["hasReferenceAudio"] is True
    assert keyframe["referenceAudioContentType"] == "audio/mpeg"
    assert keyframe["fullText"] is True
    assert keyframe["referenceText"] == "These are the exact words in the clip."
    assert [
        (call["path"], call["params"]) for call in client.rest.calls if call["method"] == "GET"
    ] == [
        (
            "/v1/media/uploadUrl",
            {
                "jobId": project.id,
                "type": "referenceAudio",
                "contentType": "audio/mpeg",
            },
        )
    ]
    put = next(call for call in client.rest.calls if call["method"] == "PUT")
    assert put["data"] == MP3
    assert put["content_type"] == "audio/mpeg"


@pytest.mark.asyncio
async def test_krea_identity_edit_uploads_context_image_and_enforces_limit() -> None:
    client = FakeClient([{"data": {"uploadUrl": "https://upload.example/context"}}])
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("image"))

    project = await api.create(
        type="image",
        model_id="krea2_identity_edit_v1_2",
        positive_prompt="Change the jacket to blue and preserve identity.",
        number_of_media=1,
        width=1024,
        height=1024,
        steps=10,
        guidance=1,
        token_type="spark",
        context_images=[PNG],
    )

    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    keyframe = request["keyFrames"][0]
    assert keyframe["modelID"] == "krea2_identity_edit_v1_2"
    assert keyframe["guidanceScale"] == 1
    assert keyframe["hasContextImage1"] is True
    assert keyframe["hasContextImage2"] is False
    assert request["tokenType"] == "spark"
    assert client.rest.calls[0] == {
        "method": "GET",
        "path": "/v1/image/uploadUrl",
        "params": {
            "imageId": ANY,
            "jobId": project.id,
            "type": "contextImage1",
            "contentType": "image/png",
        },
    }
    assert client.rest.calls[1]["method"] == "PUT"
    assert client.rest.calls[1]["content_type"] == "image/png"

    with pytest.raises(ApiError, match="Up to 2 context images"):
        await api.create(
            type="image",
            model_id="krea2_identity_edit_v1_2",
            positive_prompt="Too many references.",
            number_of_media=1,
            context_images=[PNG, PNG, PNG],
        )


@pytest.mark.asyncio
async def test_flux3_image_klein_is_a_comfy_model_with_ten_references() -> None:
    client = FakeClient([{"data": {"uploadUrl": f"https://upload.example/{i}"}} for i in range(10)])
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(
        return_value=model_options(
            "image",
            sampler={"allowed": ["euler", "er_sde"], "default": "euler"},
            scheduler={"allowed": ["simple"], "default": "simple"},
        )
    )

    await api.create(
        type="image",
        model_id="flux3_image_klein_sd_int8_convrot",
        positive_prompt="The person from the first image in the jacket from the tenth image.",
        number_of_media=1,
        width=1024,
        height=1024,
        steps=16,
        sampler="euler",
        scheduler="simple",
        context_images=[PNG] * 10,
    )

    keyframe = client.socket.sent[-1][1]["keyFrames"][0]
    assert keyframe["modelID"] == "flux3_image_klein_sd_int8_convrot"
    assert keyframe["comfySampler"] == "euler"
    assert keyframe["comfyScheduler"] == "simple"
    assert all(keyframe[f"hasContextImage{i}"] is True for i in range(1, 11))
    assert keyframe["hasContextImage11"] is False

    with pytest.raises(ApiError, match="Up to 10 context images"):
        await api.create(
            type="image",
            model_id="flux3_image_klein_sd_int8_convrot",
            positive_prompt="Too many references.",
            number_of_media=1,
            context_images=[PNG] * 11,
        )


@pytest.mark.asyncio
async def test_create_normalizes_nested_control_net_python_names() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("image"))

    await api.create(
        type="image",
        model_id="flux1-schnell-fp8",
        positive_prompt="line art",
        number_of_media=1,
        control_net={
            "name": "canny",
            "image": True,
            "strength": 0.4,
            "guidance_start": 0.2,
            "guidance_end": 0.8,
            "mode": "balanced",
        },
    )

    control = client.socket.sent[-1][1]["keyFrames"][0]["currentControlNetsJob"][0]
    assert control["controlGuidanceStart"] == 0.2
    assert control["controlGuidanceEnd"] == 0.8


@pytest.mark.asyncio
async def test_project_state_tracks_monotonic_progress_and_completes_after_jobs_finish() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project(
        {
            "type": "image",
            "modelId": "flux1-schnell-fp8",
            "positivePrompt": "bird",
            "numberOfMedia": 1,
            "steps": 4,
        },
        api,
    )
    api._projects.append(project)
    completed: list[list[str]] = []
    project.on("completed", completed.append)

    api._handle_job_state({"jobID": project.id, "imgID": "image-1", "type": "jobStarted"})
    job = project.job("image-1")
    assert job is not None
    api._handle_job_progress({"jobID": project.id, "imgID": job.id, "step": 2, "stepCount": 4})
    api._handle_job_progress({"jobID": project.id, "imgID": job.id, "step": 1, "stepCount": 4})
    assert job.step == 2
    assert job.progress == project.progress == 50

    waiting = asyncio.create_task(project.wait_for_completion())
    await api._apply_job_result(
        {
            "jobID": project.id,
            "imgID": job.id,
            "resultUrl": "https://cdn.example/result.png",
            "performedStepCount": 4,
            "lastSeed": "123",
        }
    )
    assert not waiting.done()
    api._handle_job_state({"jobID": project.id, "type": "jobCompleted"})

    assert await waiting == ["https://cdn.example/result.png"]
    assert completed[-1] == ["https://cdn.example/result.png"]
    assert project.status == "completed"
    assert job.status == "completed"
    assert job.seed == 123
    assert project.progress == 100


@pytest.mark.asyncio
async def test_external_progress_ignores_booleans_and_eta_provides_progress_fallback() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project(
        {
            "type": "video",
            "modelId": "seedance-2-0",
            "positivePrompt": "coast",
            "numberOfMedia": 1,
        },
        api,
    )
    api._projects.append(project)
    api._handle_job_state({"jobID": project.id, "imgID": "video-1", "type": "jobStarted"})
    job = project.job("video-1")
    assert job is not None

    api._handle_job_progress({"jobID": project.id, "imgID": job.id, "progress": 0.5})
    assert job.progress == 50
    api._handle_job_progress({"jobID": project.id, "imgID": job.id, "progress": True})
    assert job.progress == 50

    job._update({"externalProgress": None, "step": 0, "stepCount": 0})
    api._handle_job_eta({"jobID": project.id, "imgID": job.id, "etaSeconds": 120})
    assert job.eta is not None
    assert job.eta_seconds is not None
    assert 1 <= job.progress <= 95


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "model_id", "output_format", "endpoint", "content_type", "id_key"),
    [
        (
            "image",
            "flux1-schnell-fp8",
            "webp",
            "/v1/image/downloadUrl",
            "image/webp",
            "imageId",
        ),
        (
            "audio",
            "ace_step_1.5_turbo",
            "wav",
            "/v1/media/downloadUrl",
            "audio/wav",
            "id",
        ),
    ],
)
async def test_result_fallback_download_uses_output_content_type(
    kind: str,
    model_id: str,
    output_format: str,
    endpoint: str,
    content_type: str,
    id_key: str,
) -> None:
    client = FakeClient([{"data": {"downloadUrl": "https://cdn.example/result"}}])
    api = ProjectsApi(client)
    project = Project(
        {
            "type": kind,
            "modelId": model_id,
            "positivePrompt": "result",
            "numberOfMedia": 1,
            "outputFormat": output_format,
        },
        api,
    )
    api._projects.append(project)
    job = project._add_job(
        {
            "id": "media-1",
            "projectId": project.id,
            "status": "processing",
            "step": 0,
            "stepCount": 1,
        }
    )

    await api._apply_job_result({"jobID": project.id, "imgID": job.id})

    assert job.result_url == "https://cdn.example/result"
    assert client.rest.calls[0] == {
        "method": "GET",
        "path": endpoint,
        "params": {
            "jobId": project.id,
            id_key: job.id,
            "type": "complete",
            "contentType": content_type,
        },
    }


@pytest.mark.parametrize("img_id", ["render", None])
@pytest.mark.parametrize(
    "category",
    [
        "content_policy",
        "input_validation",
        "timeout",
        "result_storage",
        "cancelled",
        "vendor_failed",
        "asset_resolution",
        "vendor_transient",
        "future_category",
        None,
    ],
)
def test_socket_failure_preserves_server_category(img_id: str | None, category: str | None) -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    events = []
    api.on("job" if img_id else "project", events.append)
    payload = {
        "jobID": "untracked-project",
        "imgID": img_id,
        "isFromWorker": False,
        "error": "5061",
        "error_message": "Service message changed",
        "vendorFailureReason": "Private detail",
    }
    expected = {"code": 5061, "message": "Service message changed"}
    if category:
        payload["vendorFailureCategory"] = category
        expected["vendorFailureCategory"] = category
    client.socket.emit("jobError", payload)
    assert events[-1]["error"] == expected


def test_socket_failure_keeps_the_provider_code_beside_its_category() -> None:
    # An app can tell a soundtrack refusal from a picture refusal without reading prose (2026-10-31);
    # the raw reason and response still stay out.
    client = FakeClient()
    api = ProjectsApi(client)
    events = []
    api.on("job", events.append)
    message = "Seedance blocked this video. Its generated soundtrack may match copyrighted audio."
    client.socket.emit(
        "jobError",
        {
            "jobID": "untracked-project",
            "imgID": "render",
            "isFromWorker": False,
            "error": "5061",
            "error_message": message,
            "vendorFailureCategory": "content_policy",
            "vendorErrorCode": "OutputAudioSensitiveContentDetected.PolicyViolation",
            "vendorFailureReason": "Private detail",
            "vendorResponse": {"internal": True},
        },
    )
    assert events[-1]["error"] == {
        "code": 5061,
        "message": message,
        "vendorFailureCategory": "content_policy",
        "vendorErrorCode": "OutputAudioSensitiveContentDetected.PolicyViolation",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("img_id", ["render", None])
@pytest.mark.parametrize("category", ["asset_resolution", "vendor_transient", "future_category"])
async def test_tracked_failure_preserves_additional_server_categories(
    img_id: str | None, category: str
) -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project({"type": "video", "numberOfMedia": 1}, api)
    api._projects.append(project)
    job = None
    if img_id:
        job = project._add_job(
            {"id": img_id, "projectId": project.id, "status": "processing", "stepCount": 1}
        )
    failed = []
    project.on("failed", failed.append)
    waiting = asyncio.create_task(project.wait_for_completion())
    expected = {
        "code": 5061,
        "message": "Generation failed",
        "vendorFailureCategory": category,
    }
    client.socket.emit(
        "jobError",
        {
            "jobID": project.id,
            "imgID": img_id,
            "error": 5061,
            "error_message": "Generation failed",
            "vendorFailureCategory": category,
        },
    )

    with pytest.raises(ProjectError) as raised:
        await waiting
    assert raised.value.error == expected
    assert failed == [expected]
    assert project.error == expected
    if job:
        assert job.error == expected


@pytest.mark.asyncio
async def test_project_failure_preserves_structured_subscription_error() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project(
        {
            "type": "image",
            "modelId": "flux1-schnell-fp8",
            "positivePrompt": "bird",
            "numberOfMedia": 1,
        },
        api,
    )
    api._projects.append(project)
    waiting = asyncio.create_task(project.wait_for_completion())

    api._handle_job_error(
        {
            "jobID": project.id,
            "error": "4078",
            "error_message": "Subscription required",
            "subscriptionLimit": True,
            "requiredPlans": ["unlimited"],
            "feature": "image",
        }
    )

    with pytest.raises(ProjectError) as raised:
        await waiting
    assert raised.value.code == 4078
    assert raised.value.error["subscriptionLimit"] is True
    assert raised.value.error["requiredPlans"] == ["unlimited"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,reason", [("cancelled", "artistCanceled"), ("errored", "Generation failed")]
)
async def test_project_rest_terminal_status_settles_completion(status: str, reason: str) -> None:
    api = ProjectsApi(FakeClient())
    project = Project({"type": "image", "numberOfMedia": 1, "steps": 4}, api)
    api.get = AsyncMock(
        return_value={"status": status, "reason": reason, "completedWorkerJobs": []}
    )
    waiting = asyncio.create_task(project.wait_for_completion())
    await project._sync_to_server()
    with pytest.raises(ProjectError, match=reason):
        await waiting
    with pytest.raises(ProjectError, match=reason):
        await project.wait_for_completion()
    assert project.finished
    assert project._timeout_handle is None


@pytest.mark.asyncio
async def test_live_cancellation_settles_completion_without_a_failed_event() -> None:
    project = Project({"type": "image", "numberOfMedia": 1}, ProjectsApi(FakeClient()))
    failed = []
    project.on("failed", failed.append)
    waiting = asyncio.create_task(project.wait_for_completion())
    project._update({"status": "canceled"})
    with pytest.raises(ProjectError, match="Project canceled"):
        await waiting
    assert failed == []


@pytest.mark.asyncio
async def test_project_rest_sync_recovers_completed_jobs_and_direct_result_aliases() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project(
        {
            "type": "image",
            "modelId": "flux1-schnell-fp8",
            "positivePrompt": "recovered",
            "numberOfMedia": 2,
            "numberOfPreviews": 1,
            "steps": 10,
        },
        api,
    )
    api._projects.append(project)
    api.get = AsyncMock(
        return_value={
            "status": "completed",
            "imageCount": 1,
            "stepCount": 5,
            "previewCount": 0,
            "completedWorkerJobs": [
                {
                    "imgID": "rest-image",
                    "status": "jobCompleted",
                    "performedSteps": 5,
                    "worker": {"name": "worker-one"},
                    "seedUsed": 123,
                    "triggeredNSFWFilter": False,
                    "imageFile": "https://cdn.example/recovered.webp",
                }
            ],
        }
    )

    waiting = asyncio.create_task(project.wait_for_completion())
    await project._sync_to_server()

    assert await waiting == ["https://cdn.example/recovered.webp"]
    assert project.status == "completed"
    assert project.params["numberOfMedia"] == 1
    assert project.params["numberOfPreviews"] == 0
    assert project.params["steps"] == 5
    job = project.job("rest-image")
    assert job is not None
    assert job.status == "completed"
    assert job.worker_name == "worker-one"
    assert job.seed == 123
    assert job.result_url == "https://cdn.example/recovered.webp"


@pytest.mark.asyncio
async def test_project_timeout_retries_then_notifies_server_and_fails_local_state() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project(
        {
            "type": "video",
            "modelId": "seedance-2-0",
            "positivePrompt": "timeout",
            "numberOfMedia": 1,
        },
        api,
    )
    api._projects.append(project)
    job = project._add_job(
        {
            "id": "timed-job",
            "projectId": project.id,
            "status": "processing",
            "step": 0,
            "stepCount": 0,
        }
    )
    api.get = AsyncMock(
        side_effect=ApiError(
            404,
            {"status": "error", "message": "not ready", "errorCode": 404},
        )
    )
    api._list_active_project_ids = AsyncMock(return_value=[])
    api.get_status = AsyncMock(side_effect=ApiError(404, {"message": "not found"}))
    waiting = asyncio.create_task(project.wait_for_completion())
    project._last_updated = project_now() - timedelta(minutes=3)

    await project._check_for_timeout()
    await project._check_for_timeout()
    assert project.status != "failed"
    await project._check_for_timeout()

    with pytest.raises(ProjectError, match="timed out"):
        await waiting
    assert job.status == "failed"
    assert project.status == "failed"
    assert client.socket.sent == [
        (
            "jobError",
            {
                "jobID": project.id,
                "error": "artistCanceled",
                "error_message": "artistCanceled",
                "isFromWorker": False,
            },
        )
    ]


@pytest.mark.asyncio
async def test_projects_api_emits_normalized_public_project_and_job_events() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project_events: list[dict[str, Any]] = []
    job_events: list[dict[str, Any]] = []
    api.on("project", project_events.append)
    api.on("job", job_events.append)

    api._handle_job_state({"type": "queued", "jobID": "untracked", "queuePosition": 4})
    api._handle_job_state(
        {
            "type": "initiatingModel",
            "jobID": "untracked",
            "imgID": "job-1",
            "workerName": "worker",
            "positivePrompt": "prompt",
            "negativePrompt": "negative",
            "jobIndex": 0,
            "preparation": {"download": 50},
        }
    )
    api._handle_job_progress(
        {
            "jobID": "untracked",
            "imgID": "job-1",
            "step": 2,
            "stepCount": 4,
            "progress": 0.5,
        }
    )
    api._handle_job_eta({"jobID": "untracked", "imgID": "job-1", "etaSeconds": 12})
    await api._apply_job_result(
        {
            "jobID": "untracked",
            "imgID": "job-1",
            "resultUrl": "https://cdn.example/direct.mp4",
            "performedStepCount": 4,
            "lastSeed": "99",
        }
    )
    api._handle_job_error(
        {
            "jobID": "untracked-error",
            "imgID": "job-2",
            "error": "workerDisconnected",
            "error_message": "gone",
        }
    )

    assert project_events == [{"type": "queued", "projectId": "untracked", "queuePosition": 4}]
    assert [event["type"] for event in job_events] == [
        "initiating",
        "progress",
        "jobETA",
        "completed",
        "error",
    ]
    assert job_events[0]["preparation"] == {"download": 50}
    assert job_events[1] == {
        "type": "progress",
        "projectId": "untracked",
        "jobId": "job-1",
        "step": 2,
        "stepCount": 4,
        "progress": 0.5,
    }
    assert job_events[3] == {
        "type": "completed",
        "projectId": "untracked",
        "jobId": "job-1",
        "resultUrl": "https://cdn.example/direct.mp4",
        "isNSFW": False,
        "nsfwDetected": False,
        "nsfwSources": [],
        "userCanceled": False,
        "steps": 4,
        "seed": 99,
    }
    assert job_events[4]["error"] == {
        "code": 5002,
        "originalCode": "workerDisconnected",
        "message": "gone",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("source_seed", [0, 42])
async def test_job_enhance_and_enhanced_image_surface_use_python_and_js_aliases(
    source_seed,
) -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    parent = Project(
        {
            "type": "image",
            "modelId": "z_image_turbo_bf16",
            "positivePrompt": "original",
            "seed": 99,
            "stylePrompt": "original style",
            "numberOfMedia": 1,
            "tokenType": "sogni",
            "sizePreset": "square",
        },
        api,
    )
    source = parent._add_job(
        {
            "id": "source",
            "projectId": parent.id,
            "status": "completed",
            "step": 5,
            "stepCount": 5,
            "seed": source_seed,
            "resultUrl": "https://cdn.example/source.png",
        }
    )
    enhanced = Project(
        {
            "type": "image",
            "modelId": "krea2_turbo_fp8_scaled",
            "positivePrompt": "enhanced",
            "numberOfMedia": 1,
        },
        api,
    )
    enhanced_job = enhanced._add_job(
        {
            "id": "enhanced",
            "projectId": enhanced.id,
            "status": "completed",
            "step": 5,
            "stepCount": 5,
            "resultUrl": "https://cdn.example/enhanced.png",
        }
    )
    enhanced._update({"status": "completed"})
    api.create = AsyncMock(return_value=enhanced)
    api.get_size_presets = AsyncMock(return_value=[{"id": "square", "width": 1024, "height": 1024}])

    result = await source.enhance("light", positive_prompt="override")

    assert result == "https://cdn.example/enhanced.png"
    submitted = api.create.await_args.args[0]
    # The parent's preset belongs to its own model; it is sent as a custom size.
    assert api.get_size_presets.await_args.args == ("fast", "z_image_turbo_bf16")
    assert submitted["modelId"] == "krea2_turbo_fp8_scaled"
    assert submitted["modelId"] != "flux1-schnell-fp8"
    assert submitted["steps"] == 8
    assert submitted["positivePrompt"] == "override"
    assert submitted["stylePrompt"] == "original style"
    assert submitted["tokenType"] == "sogni"
    assert submitted["seed"] == source_seed
    assert submitted["startingImage"] == b"result"
    assert submitted["startingImageStrength"] == pytest.approx(0.85)
    assert submitted["sizePreset"] == "custom"
    assert (submitted["width"], submitted["height"]) == (1024, 1024)
    assert source.image_url == source.imageUrl == "https://cdn.example/source.png"
    assert source.enhanced_image is not None
    assert source.enhancedImage is not None
    assert source.enhanced_image["result"] == enhanced_job.result_url
    assert await source.enhanced_image["get_result_url"]() == enhanced_job.result_url
    assert await source.enhancedImage["getResultUrl"]() == enhanced_job.result_url


@pytest.mark.asyncio
async def test_estimate_enhancement_cost_delegates_to_image_estimator_defaults() -> None:
    api = ProjectsApi(FakeClient())
    expected = {"token": "1", "usd": "2", "spark": "3", "sogni": "4"}
    api.estimate_cost = AsyncMock(return_value=expected)

    assert await api.estimate_enhancement_cost("heavy", "sogni") is expected
    assert await api.estimateEnhancementCost("light") is expected
    assert (
        await api.estimate_enhancement_cost("medium", size={"width": 1152, "height": 896})
        is expected
    )
    assert api.estimate_cost.await_args_list[0].kwargs == {
        "network": "fast",
        "token_type": "sogni",
        "model": "krea2_turbo_fp8_scaled",
        "image_count": 1,
        "step_count": 8,
        "preview_count": 0,
        "cn_enabled": False,
        # Guide influence, as enhance() submits it: heavy denoise 0.49 keeps 0.51.
        "starting_image_strength": pytest.approx(0.51),
    }
    assert api.estimate_cost.await_args_list[1].kwargs["starting_image_strength"] == pytest.approx(
        0.85
    )
    sized = api.estimate_cost.await_args_list[2].kwargs
    assert sized["starting_image_strength"] == pytest.approx(0.65)
    assert (sized["width"], sized["height"]) == (1152, 896)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parent_size", "expected"),
    [
        ({"sizePreset": "custom", "width": 1152, "height": 896}, (1152, 896)),
        ({"width": 832, "height": 1216}, (832, 1216)),
        ({}, None),
    ],
)
async def test_job_enhance_keeps_the_parent_canvas(parent_size, expected) -> None:
    api = ProjectsApi(FakeClient())
    parent = Project(
        {"type": "image", "modelId": "z_image_turbo_bf16", "numberOfMedia": 1, **parent_size},
        api,
    )
    source = parent._add_job(
        {
            "id": "source",
            "projectId": parent.id,
            "status": "completed",
            "resultUrl": "https://cdn.example/source.png",
        }
    )
    enhanced = Project({"type": "image", "modelId": "krea2_turbo_fp8_scaled"}, api)
    enhanced._update({"status": "completed"})
    api.create = AsyncMock(return_value=enhanced)
    api.get_size_presets = AsyncMock(return_value=[])

    await source.enhance("heavy")

    submitted = api.create.await_args.args[0]
    api.get_size_presets.assert_not_awaited()
    assert submitted["startingImageStrength"] == pytest.approx(0.51)
    if expected is None:
        assert "sizePreset" not in submitted and "width" not in submitted
    else:
        assert submitted["sizePreset"] == "custom"
        assert (submitted["width"], submitted["height"]) == expected


@pytest.mark.asyncio
async def test_job_enhance_refuses_an_unknown_parent_preset_before_paying() -> None:
    api = ProjectsApi(FakeClient())
    parent = Project(
        {
            "type": "image",
            "modelId": "z_image_turbo_bf16",
            "numberOfMedia": 1,
            "sizePreset": "no_such_preset",
        },
        api,
    )
    source = parent._add_job(
        {
            "id": "source",
            "projectId": parent.id,
            "status": "completed",
            "resultUrl": "https://cdn.example/source.png",
        }
    )
    api.create = AsyncMock()
    api.get_size_presets = AsyncMock(return_value=[{"id": "square", "width": 1024, "height": 1024}])

    with pytest.raises(ValueError, match='Size preset "no_such_preset" is not available'):
        await source.enhance("light")
    api.create.assert_not_awaited()


def test_minimax_h3_step_counts_are_fixed_per_acceleration_tier() -> None:
    tiers = {
        "minimax-h3-fl2va-fp8_t2v": (20, ""),
        "minimax-h3-fl2va-fp8_t2v_balanced": (8, " Balanced"),
        "minimax-h3-fl2va-fp8_t2v_turbo": (4, " Turbo"),
        "minimax-h3-fastvideo-int8_t2v_turbo": (4, " Turbo"),
        "minimax-h3-ref2va-fp8_r2v_balanced": (8, " Balanced"),
        "minimax-h3-prism-int8_r2v": (8, " Prism"),
        "minimax-h3-prism-int8_r2v_2stage": (8, " Prism"),
        "minimax-h3-singularity-v3-int8_r2v": (8, " Singularity V3"),
        "minimax-h3-singularity-v3-int8_r2v_2stage": (8, " Singularity V3"),
    }
    for model_id, (steps, label) in tiers.items():
        params: dict[str, Any] = {
            "type": "video",
            "modelId": model_id,
            "positivePrompt": "a kite",
            "numberOfMedia": 1,
            "steps": steps,
        }
        if model_id.endswith(("_r2v_balanced", "_r2v", "_r2v_2stage")):
            params["referenceImage"] = True
        # The matching step count is accepted.
        create_job_request_message("h3-steps", params, model_options("video"))

        with pytest.raises(ApiError, match=f"MiniMax H3{label} steps are fixed at {steps}"):
            create_job_request_message(
                "h3-steps-bad", {**params, "steps": steps + 1}, model_options("video")
            )


def test_minimax_h3_reference_video_durations_are_optional_preflight_hints() -> None:
    params: dict[str, Any] = {
        "type": "video",
        "modelId": "minimax-h3-ref2va-fp8_r2v",
        "positivePrompt": "a subject walks",
        "numberOfMedia": 1,
        "referenceImage": True,
        "referenceVideo": True,
    }
    # Socket probes the uploaded media, so omitting the hints is valid.
    create_job_request_message("h3-r2v", params, model_options("video"))

    # When supplied they are still validated early.
    with pytest.raises(ApiError, match="must contain one entry for each uploaded reference video"):
        create_job_request_message(
            "h3-r2v-bad",
            {**params, "referenceVideoDurations": [3.0, 4.0]},
            model_options("video"),
        )
    with pytest.raises(ApiError, match=r"referenceVideoDurations\[0\] must be between 2 and 15"):
        create_job_request_message(
            "h3-r2v-range",
            {**params, "referenceVideoDurations": [0.5]},
            model_options("video"),
        )


_MINIMAX_H3_TWO_STAGE_IDS = {
    "t2v": ("minimax-h3-fastvideo-int8_t2v_turbo_2stage", "minimax-h3-fastvideo-int8_t2v_turbo"),
    "i2v": ("minimax-h3-fastvideo-int8_i2v_turbo_2stage", "minimax-h3-fastvideo-int8_i2v_turbo"),
    "flf2v": (
        "minimax-h3-fastvideo-int8_flf2v_turbo_2stage",
        "minimax-h3-fastvideo-int8_flf2v_turbo",
    ),
}
# Retired by the socket on 2026-09-14: one ``_2stage`` id per workflow serves
# every canvas class, so these spellings are not MiniMax H3 ids any more.
_MINIMAX_H3_RETIRED_720P_IDS = (
    "minimax-h3-fastvideo-int8_t2v_turbo_2stage_720p",
    "minimax-h3-fastvideo-int8_i2v_turbo_2stage_720p",
    "minimax-h3-fastvideo-int8_flf2v_turbo_2stage_720p",
)
_MINIMAX_H3_TIERS = {
    20: (
        "minimax-h3-fl2va-fp8_t2v",
        "minimax-h3-fl2va-fp8_i2v",
        "minimax-h3-fl2va-fp8_flf2v",
        "minimax-h3-ref2va-fp8_r2v",
        "minimax-h3-ref2va-fp8_r2v_2stage",
    ),
    8: (
        "minimax-h3-fl2va-fp8_t2v_balanced",
        "minimax-h3-fl2va-fp8_i2v_balanced",
        "minimax-h3-fl2va-fp8_flf2v_balanced",
        "minimax-h3-ref2va-fp8_r2v_balanced",
        "minimax-h3-ref2va-fp8_r2v_balanced_2stage",
        # FastH3 Reference: 8 steps although its ids end in _turbo.
        "minimax-h3-fastvideo-omni-int8_r2v_turbo",
        "minimax-h3-fastvideo-omni-int8_r2v_turbo_2stage",
        # Prism and Singularity V3: fixed 8-step recipes.
        "minimax-h3-prism-int8_r2v",
        "minimax-h3-prism-int8_r2v_2stage",
        "minimax-h3-singularity-v3-int8_r2v",
        "minimax-h3-singularity-v3-int8_r2v_2stage",
    ),
    4: (
        "minimax-h3-fl2va-fp8_t2v_turbo",
        "minimax-h3-fl2va-fp8_i2v_turbo",
        "minimax-h3-fl2va-fp8_flf2v_turbo",
        "minimax-h3-ref2va-fp8_r2v_turbo",
        *(ids for pair in _MINIMAX_H3_TWO_STAGE_IDS.values() for ids in pair),
    ),
}


def _h3_params(model_id: str, steps: int, **changes: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "type": "video",
        "modelId": model_id,
        "positivePrompt": "integrated_multimodal_description: [Shot 1] A kite over a beach.",
        "numberOfMedia": 1,
        "duration": 6,
        "width": 1344,
        "height": 768,
        "steps": steps,
        **changes,
    }
    if any(workflow in model_id for workflow in ("_i2v", "_flf2v", "_r2v")):
        params["referenceImage"] = True
    if "_flf2v" in model_id:
        params["referenceImageEnd"] = True
    return params


def test_minimax_h3_two_stage_ids_are_fasth3_requests_delivered_at_twice_the_canvas() -> None:
    for workflow, (model_id, base_id) in _MINIMAX_H3_TWO_STAGE_IDS.items():
        assert is_video_model(model_id)
        assert is_minimax_h3_model(model_id)
        assert is_minimax_h3_turbo_model(model_id)
        assert not is_minimax_h3_balanced_model(model_id)
        assert not is_minimax_h3_reference_model(model_id)
        assert get_video_workflow_type(model_id) == workflow
        for duration in (1, 5, 6, 10, 15.08, 30):
            assert calculate_video_frames(model_id, duration, 24) == calculate_video_frames(
                base_id, duration, 24
            )

        # 2K sends the 768p canvas; 1080p and 720p send the chosen aspect at a 544 px
        # or 384 px short edge. The clip is delivered at twice the canvas.
        for width, height in (
            (1344, 768),
            (768, 1344),
            (960, 544),
            (544, 960),
            (672, 384),
            (384, 672),
            (384, 384),
        ):
            sent = create_job_request_message(
                "h3-2stage",
                _h3_params(model_id, 4, width=width, height=height),
                model_options("video"),
            )["keyFrames"][0]
            base = create_job_request_message(
                "h3-fasth3",
                _h3_params(base_id, 4, width=width, height=height),
                model_options("video"),
            )["keyFrames"][0]
            # The request is the FastH3 request with only the model id changed.
            assert sent["modelID"] == model_id
            assert {**sent, "modelID": base_id} == base
            assert (sent["width"], sent["height"], sent["steps"], sent["frames"]) == (
                width,
                height,
                4,
                141,
            )
        with pytest.raises(ApiError, match="MiniMax H3 Turbo steps are fixed at 4"):
            create_job_request_message(
                "h3-2stage-steps", _h3_params(model_id, 20), model_options("video")
            )
        # The delivered size is not a canvas.
        with pytest.raises(ApiError, match="MiniMax H3 dimensions must use a 32px grid"):
            create_job_request_message(
                "h3-2stage-size",
                _h3_params(model_id, 4, width=1920, height=1088),
                model_options("video"),
            )


# Two-stage reference-to-video: the Standard (20-step) or Balanced (8-step) R2V
# request on its own id, rendered on the half canvas and delivered at 2x.
_MINIMAX_H3_R2V_TWO_STAGE_IDS = {
    20: ("minimax-h3-ref2va-fp8_r2v_2stage", "minimax-h3-ref2va-fp8_r2v"),
    8: ("minimax-h3-ref2va-fp8_r2v_balanced_2stage", "minimax-h3-ref2va-fp8_r2v_balanced"),
}


def test_minimax_h3_two_stage_r2v_ids_are_their_tier_requests_delivered_at_twice_the_canvas() -> (
    None
):
    for steps, (model_id, base_id) in _MINIMAX_H3_R2V_TWO_STAGE_IDS.items():
        assert is_video_model(model_id)
        assert is_minimax_h3_model(model_id)
        assert not is_minimax_h3_turbo_model(model_id)
        assert is_minimax_h3_balanced_model(model_id) is (steps == 8)
        assert is_minimax_h3_reference_model(model_id)
        assert get_video_workflow_type(model_id) == "r2v"
        for duration in (1, 5, 6, 10, 15.08, 30):
            assert calculate_video_frames(model_id, duration, 24) == calculate_video_frames(
                base_id, duration, 24
            )
        for width, height in (
            (1344, 768),
            (768, 1344),
            (960, 544),
            (544, 960),
            (672, 384),
            (384, 672),
        ):
            sent = create_job_request_message(
                "h3-r2v-2stage",
                _h3_params(model_id, steps, width=width, height=height),
                model_options("video"),
            )["keyFrames"][0]
            base = create_job_request_message(
                "h3-r2v",
                _h3_params(base_id, steps, width=width, height=height),
                model_options("video"),
            )["keyFrames"][0]
            # The request is the tier's R2V request with only the model id changed.
            assert sent["modelID"] == model_id
            assert {**sent, "modelID": base_id} == base
            assert (sent["width"], sent["height"], sent["steps"], sent["frames"]) == (
                width,
                height,
                steps,
                141,
            )
        with pytest.raises(ApiError, match="steps are fixed at"):
            create_job_request_message(
                "h3-r2v-2stage-steps",
                _h3_params(model_id, 8 if steps == 20 else 20),
                model_options("video"),
            )
        # The delivered size is not a canvas.
        with pytest.raises(ApiError, match="MiniMax H3 dimensions must use a 32px grid"):
            create_job_request_message(
                "h3-r2v-2stage-size",
                _h3_params(model_id, steps, width=1920, height=1088),
                model_options("video"),
            )


# FastH3 Reference (FastVideo's FastH3 Omni): the FastH3 tier's own r2v
# checkpoint and its two-stage id, which takes the same request.
_MINIMAX_H3_FASTH3_REFERENCE_IDS = (
    "minimax-h3-fastvideo-omni-int8_r2v_turbo_2stage",
    "minimax-h3-fastvideo-omni-int8_r2v_turbo",
)


def test_minimax_h3_fasth3_reference_ids_are_8_step_r2v_requests() -> None:
    model_id, base_id = _MINIMAX_H3_FASTH3_REFERENCE_IDS
    for candidate in _MINIMAX_H3_FASTH3_REFERENCE_IDS:
        assert is_video_model(candidate)
        assert is_minimax_h3_model(candidate)
        assert is_minimax_h3_reference_model(candidate)
        assert is_minimax_h3_fasth3_reference_model(candidate)
        assert not is_minimax_h3_turbo_model(candidate)
        assert not is_minimax_h3_balanced_model(candidate)
        assert get_video_workflow_type(candidate) == "r2v"
        # The id ends in _turbo, but any steps other than 8 are refused.
        with pytest.raises(ApiError, match=r"^MiniMax H3 FastH3 Reference steps are fixed at 8\.$"):
            create_job_request_message(
                "h3-fasth3-reference-steps", _h3_params(candidate, 4), model_options("video")
            )
    assert not is_minimax_h3_fasth3_reference_model("minimax-h3-fastvideo-int8_i2v_turbo")
    assert not is_minimax_h3_fasth3_reference_model("minimax-h3-ref2va-fp8_r2v_turbo")
    for width, height in ((1344, 768), (960, 544), (672, 384), (384, 672)):
        sent = create_job_request_message(
            "h3-fasth3-reference-2stage",
            _h3_params(model_id, 8, width=width, height=height),
            model_options("video"),
        )["keyFrames"][0]
        base = create_job_request_message(
            "h3-fasth3-reference",
            _h3_params(base_id, 8, width=width, height=height),
            model_options("video"),
        )["keyFrames"][0]
        # The two-stage request is the one-stage request with only the model id changed.
        assert sent["modelID"] == model_id
        assert {**sent, "modelID": base_id} == base
        assert (sent["width"], sent["height"], sent["steps"]) == (width, height, 8)


def test_minimax_h3_prism_is_an_8_step_one_stage_r2v_request() -> None:
    balanced = "minimax-h3-ref2va-fp8_r2v_balanced"
    variants = (
        (
            "minimax-h3-prism-int8_r2v",
            "MiniMax H3 Prism",
            is_minimax_h3_prism_model,
            is_minimax_h3_singularity_v3_model,
        ),
        (
            "minimax-h3-singularity-v3-int8_r2v",
            "MiniMax H3 Singularity V3",
            is_minimax_h3_singularity_v3_model,
            is_minimax_h3_prism_model,
        ),
    )
    for model_id, label, is_variant, is_other_variant in variants:
        assert is_video_model(model_id)
        assert is_minimax_h3_model(model_id)
        assert is_minimax_h3_reference_model(model_id)
        assert is_variant(model_id)
        assert not is_other_variant(model_id)
        assert sogni_client.is_minimax_h3_keyframe_model(model_id)
        assert not is_minimax_h3_balanced_model(model_id)
        assert not is_minimax_h3_turbo_model(model_id)
        assert not is_minimax_h3_fasth3_reference_model(model_id)
        assert get_video_workflow_type(model_id) == "r2v"
        assert is_minimax_h3_model(f"{model_id}_2stage")
        assert is_variant(f"{model_id}_2stage")
        assert not is_other_variant(f"{model_id}_2stage")
        assert sogni_client.is_minimax_h3_keyframe_model(f"{model_id}_2stage")
        assert not is_variant(balanced)
        for duration in (5, 6, 10, 15.08):
            assert calculate_video_frames(model_id, duration, 24) == calculate_video_frames(
                balanced, duration, 24
            )
        for steps in (4, 20):
            with pytest.raises(ApiError, match=rf"^{label} steps are fixed at 8\.$"):
                create_job_request_message(
                    "h3-prism-steps", _h3_params(model_id, steps), model_options("video")
                )
            with pytest.raises(ApiError, match=rf"^{label} steps are fixed at 8\.$"):
                create_job_request_message(
                    "h3-prism-steps",
                    _h3_params(f"{model_id}_2stage", steps),
                    model_options("video"),
                )
        # Apart from its id and steps, the request is Balanced R2V's: references,
        # keyframes and LoRAs travel the same way.
        changes = {
            "contextImages": [True, True],
            "keyframes": [{"image": True, "frameIndex": 72}],
            "loras": ["h3-realism-people-t2v-i2v-r2v"],
            "loraStrengths": [0.8],
            "disableNSFWFilter": True,
        }
        sent = create_job_request_message(
            "h3-prism", _h3_params(model_id, 8, **changes), model_options("video")
        )["keyFrames"][0]
        base = create_job_request_message(
            "h3-prism", _h3_params(balanced, 8, **changes), model_options("video")
        )["keyFrames"][0]
        assert sent["modelID"] == model_id
        enlarged = create_job_request_message(
            "h3-prism", _h3_params(f"{model_id}_2stage", 8, **changes), model_options("video")
        )["keyFrames"][0]
        assert enlarged == {**sent, "modelID": f"{model_id}_2stage"}
        assert {**sent, "modelID": balanced} == base
        assert sent["hasKeyframeImage1"] is True
        assert sent["keyframeFrameIndices"] == [72]


def test_minimax_h3_retired_720p_two_stage_ids_are_not_h3_ids() -> None:
    for model_id in _MINIMAX_H3_RETIRED_720P_IDS:
        assert not is_minimax_h3_model(model_id)
        assert not is_minimax_h3_turbo_model(model_id)
        assert not is_minimax_h3_balanced_model(model_id)
        assert not is_minimax_h3_reference_model(model_id)


_RETIRED_OUTPUT_SCALE = (
    r"^outputScale is no longer supported\. For MiniMax H3 1080p or 2K output use the two-stage "
    r"model ids minimax-h3-fastvideo-int8_t2v_turbo_2stage, "
    r"minimax-h3-fastvideo-int8_i2v_turbo_2stage or minimax-h3-fastvideo-int8_flf2v_turbo_2stage\.$"
)


def test_minimax_h3_requests_refuse_the_retired_output_scale() -> None:
    covered = 0
    for steps, ids in _MINIMAX_H3_TIERS.items():
        for model_id in ids:
            plain = create_job_request_message(
                "h3-plain", _h3_params(model_id, steps), model_options("video")
            )
            assert "outputScale" not in json.dumps(plain, default=str)
            # Any value, in either key style, is refused with the socket's wording.
            for key, value in (("outputScale", 2), ("outputScale", 1), ("output_scale", None)):
                with pytest.raises(ApiError, match=_RETIRED_OUTPUT_SCALE) as raised:
                    create_job_request_message(
                        "h3-retired",
                        _h3_params(model_id, steps, **{key: value}),
                        model_options("video"),
                    )
                assert raised.value.status == 400
            covered += 1
    assert covered == 26

    # The retired field is refused on every video model, not only on MiniMax H3.
    with pytest.raises(ApiError, match=_RETIRED_OUTPUT_SCALE):
        create_job_request_message(
            "ltx-retired",
            {
                "type": "video",
                "modelId": "ltx25-22b-int8_t2v_distilled",
                "positivePrompt": "a kite",
                "numberOfMedia": 1,
                "duration": 5,
                "width": 1280,
                "height": 720,
                "outputScale": 1,
            },
            model_options("video"),
        )


async def test_create_refuses_the_retired_output_scale_before_any_request() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("video"))  # type: ignore[method-assign]
    with pytest.raises(ApiError, match=_RETIRED_OUTPUT_SCALE):
        await api.create(_h3_params("minimax-h3-fastvideo-int8_t2v_turbo", 4), output_scale=2)
    api.get_model_options.assert_not_awaited()
    assert client.socket.sent == []
    assert client.socket.get_calls == []


_MINIMAX_H3_AUDIO_GUIDE_MODES = {
    "ia2v": ("minimax-h3-fastvideo-int8_ia2v_turbo", ("referenceImage", "referenceAudio")),
    "flfa2v": (
        "minimax-h3-fastvideo-int8_flfa2v_turbo",
        ("referenceImage", "referenceImageEnd", "referenceAudio"),
    ),
    "a2v": ("minimax-h3-fastvideo-int8_a2v_turbo", ("referenceAudio",)),
}
_MINIMAX_H3_AUDIO_UPLOADS = {"referenceImage": PNG, "referenceImageEnd": PNG, "referenceAudio": MP3}
_MINIMAX_H3_AUDIO_FLAGS = {
    "referenceImage": "hasReferenceImage",
    "referenceImageEnd": "hasReferenceImageEnd",
    "referenceAudio": "hasReferenceAudio",
}


def _h3_audio_request(model_id: str, uploads: tuple[str, ...], **changes: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "type": "video",
        "modelId": model_id,
        "positivePrompt": "The singer performs the uploaded song under warm stage light.",
        "numberOfMedia": 1,
        "frames": 243,
        "width": 1344,
        "height": 768,
        "steps": 4,
        "guidance": 1,
        **{field: _MINIMAX_H3_AUDIO_UPLOADS[field] for field in uploads},
    }
    for key, value in changes.items():
        if value is None:
            params.pop(key, None)
        else:
            params[key] = value
    return create_job_request_message("h3-audio", params, model_options("video"))["keyFrames"][0]


def test_minimax_h3_audio_guide_ids_take_exactly_their_uploads() -> None:
    assert sogni_client.MINIMAX_H3_FASTH3_IA2V_MODEL_ID == "minimax-h3-fastvideo-int8_ia2v_turbo"
    assert (
        sogni_client.MINIMAX_H3_FASTH3_FLFA2V_MODEL_ID == "minimax-h3-fastvideo-int8_flfa2v_turbo"
    )
    assert sogni_client.MINIMAX_H3_FASTH3_A2V_MODEL_ID == "minimax-h3-fastvideo-int8_a2v_turbo"
    assert VIDEO_WORKFLOW_ASSETS["flfa2v"] == {
        "referenceImage": "required",
        "referenceImageEnd": "required",
        "referenceAudio": "required",
        "referenceAudioIdentity": "forbidden",
        "referenceVideo": "forbidden",
        "referenceMask": "forbidden",
    }
    checked = 0
    for workflow, (base_id, uploads) in _MINIMAX_H3_AUDIO_GUIDE_MODES.items():
        for model_id in (base_id, f"{base_id}_2stage"):
            assert is_video_model(model_id)
            assert is_minimax_h3_model(model_id)
            assert is_minimax_h3_turbo_model(model_id)
            assert sogni_client.is_minimax_h3_audio_guide_model(model_id)
            assert sogni_client.isMinimaxH3AudioGuideModel(model_id)
            assert not is_minimax_h3_balanced_model(model_id)
            assert not is_minimax_h3_reference_model(model_id)
            assert get_video_workflow_type(model_id) == workflow

            plain = _h3_audio_request(model_id, uploads)
            assert plain["modelID"] == model_id
            for field, flag in _MINIMAX_H3_AUDIO_FLAGS.items():
                assert plain.get(flag) is (True if field in uploads else None), (model_id, flag)
            assert "hasReferenceAudio1" not in plain
            assert (plain["fps"], plain["frames"], plain["steps"]) == (24, 243, 4)
            for absent in ("generateAudio", "audioStart", "audioDuration", "loras"):
                assert absent not in plain
            assert _h3_audio_request(model_id, uploads, audioStart=2.5)["audioStart"] == 2.5
            assert _h3_audio_request(model_id, uploads, audioStart=0)["audioStart"] == 0
            assert _h3_audio_request(model_id, uploads, generateAudio=True)["generateAudio"] is True
            assert _h3_audio_request(model_id, uploads, loras=[], loraStrengths=[]) == plain
            if model_id.endswith("_2stage"):
                # The two-stage request is the base request with only the id changed.
                base = _h3_audio_request(base_id, uploads)
                assert {**plain, "modelID": base_id} == base

            for field in uploads:
                with pytest.raises(ApiError, match=f"{workflow} workflow requires {field}"):
                    _h3_audio_request(model_id, uploads, **{field: None})
            for field in ("referenceImage", "referenceImageEnd", "referenceVideo"):
                if field not in uploads:
                    with pytest.raises(
                        ApiError, match=f"{workflow} workflow does not support {field}"
                    ):
                        _h3_audio_request(model_id, uploads, **{field: PNG})
            with pytest.raises(ApiError, match="does not support referenceAudioIdentity"):
                _h3_audio_request(model_id, uploads, referenceAudioIdentity=MP3)
            with pytest.raises(ApiError, match="referenceAudios is supported only"):
                _h3_audio_request(model_id, uploads, referenceAudios=[MP3])

            with pytest.raises(ApiError, match=f"MiniMax H3 {workflow} output always carries"):
                _h3_audio_request(model_id, uploads, generateAudio=False)
            for loras in (
                ["h3-realism-people"],
                ["personal-owned"],
                ["h3-realism-people", "personal-owned"],
            ):
                strengths = [0.8] * len(loras)
                frame = _h3_audio_request(model_id, uploads, loras=loras, loraStrengths=strengths)
                assert frame["loras"] == loras
                assert frame["loraStrengths"] == strengths
            with pytest.raises(ApiError, match="MiniMax H3 has no audioDuration input"):
                _h3_audio_request(model_id, uploads, audioDuration=10)
            for audio_start in (-1, float("nan"), float("inf"), "1", True):
                with pytest.raises(
                    ApiError, match=f"MiniMax H3 {workflow} audioStart must be a number"
                ):
                    _h3_audio_request(model_id, uploads, audioStart=audio_start)
            with pytest.raises(ApiError, match=_RETIRED_OUTPUT_SCALE):
                _h3_audio_request(model_id, uploads, outputScale=2)
            with pytest.raises(ApiError, match="MiniMax H3 frames must be 124"):
                _h3_audio_request(model_id, uploads, frames=121)
            checked += 1
    assert checked == 6


def test_other_minimax_h3_ids_refuse_audio_guide_inputs() -> None:
    for steps, ids in _MINIMAX_H3_TIERS.items():
        for model_id in ids:
            params = _h3_params(model_id, steps)
            assert not sogni_client.is_minimax_h3_audio_guide_model(model_id)
            if "_r2v" not in model_id:
                with pytest.raises(ApiError, match="workflow does not support referenceAudio"):
                    create_job_request_message(
                        "h3-audio-other", {**params, "referenceAudio": MP3}, model_options("video")
                    )
            with pytest.raises(ApiError, match="audioStart is supported only by the MiniMax H3"):
                create_job_request_message(
                    "h3-audio-other", {**params, "audioStart": 1}, model_options("video")
                )
            with pytest.raises(ApiError, match="MiniMax H3 has no audioDuration input"):
                create_job_request_message(
                    "h3-audio-other", {**params, "audioDuration": 6}, model_options("video")
                )
    # The LTX audio workflows keep their own detection and are not audio-guide ids.
    assert get_video_workflow_type("ltx23-22b-fp8_a2v_distilled") == "a2v"
    assert get_video_workflow_type("ltx23-22b-fp8_ia2v_distilled") == "ia2v"
    assert not sogni_client.is_minimax_h3_audio_guide_model("ltx23-22b-fp8_a2v_distilled")
    assert not is_minimax_h3_model("minimax-h3-fl2va-fp8_ia2v_turbo")


def test_minimax_h3_frames_for_audio_duration_is_the_smallest_covering_grid_value() -> None:
    frames_for = sogni_client.get_minimax_h3_frames_for_audio_duration
    assert sogni_client.getMinimaxH3FramesForAudioDuration is frames_for
    for seconds, frames in (
        (0.5, 124),
        (5, 124),
        (124 / 24, 124),
        (124.01 / 24, 141),
        (141 / 24, 141),
        (6, 158),
        (10, 243),
        (243 / 24, 243),
        (362 / 24, 362),
        (15.1, 362),
        (60, 362),
    ):
        assert frames_for(seconds) == frames, seconds
    for tenths in range(1, 201):
        seconds = tenths / 10
        frames = frames_for(seconds)
        assert (frames - 124) % 17 == 0 and 124 <= frames <= 362
        if frames < 362:
            assert frames >= seconds * 24 - 1e-6
            assert frames - 17 < 124 or frames - 17 < seconds * 24
    for bad in (0, -1, float("nan"), float("inf"), None, "5", True):
        with pytest.raises(ValueError, match="Audio duration must be a finite number"):
            frames_for(bad)  # type: ignore[arg-type]


# MiniMax H3 intermediate keyframes. Every H3 workflow except t2v pins still
# images between the first and last frame: keyframes[i]["image"] rides in its own
# keyframeImage<i+1> slot (caller order) and the frame indices travel as
# keyframeFrameIndices in the same order. Ref2VA references keep their
# contextImage slots in the same request.
_MINIMAX_H3_KEYFRAME_IDS = (
    "minimax-h3-fl2va-fp8_i2v",
    "minimax-h3-fl2va-fp8_i2v_turbo",
    "minimax-h3-fl2va-fp8_i2v_balanced",
    "minimax-h3-fl2va-fp8_flf2v",
    "minimax-h3-fl2va-fp8_flf2v_turbo",
    "minimax-h3-fl2va-fp8_flf2v_balanced",
    "minimax-h3-fastvideo-int8_i2v_turbo",
    "minimax-h3-fastvideo-int8_flf2v_turbo",
    "minimax-h3-fastvideo-int8_i2v_turbo_2stage",
    "minimax-h3-fastvideo-int8_flf2v_turbo_2stage",
    *(
        f"{base_id}{suffix}"
        for base_id, _uploads in _MINIMAX_H3_AUDIO_GUIDE_MODES.values()
        for suffix in ("", "_2stage")
    ),
    "minimax-h3-ref2va-fp8_r2v",
    "minimax-h3-ref2va-fp8_r2v_turbo",
    "minimax-h3-ref2va-fp8_r2v_balanced",
    "minimax-h3-ref2va-fp8_r2v_2stage",
    "minimax-h3-ref2va-fp8_r2v_balanced_2stage",
    "minimax-h3-fastvideo-omni-int8_r2v_turbo",
    "minimax-h3-fastvideo-omni-int8_r2v_turbo_2stage",
    # Prism and Singularity V3 scenes often depend on a pinned still, so they keep keyframes.
    "minimax-h3-prism-int8_r2v",
    "minimax-h3-prism-int8_r2v_2stage",
    "minimax-h3-singularity-v3-int8_r2v",
    "minimax-h3-singularity-v3-int8_r2v_2stage",
)
# Every H3 id without keyframe support: text-to-video.
_MINIMAX_H3_NON_KEYFRAME_IDS = (
    "minimax-h3-fl2va-fp8_t2v",
    "minimax-h3-fl2va-fp8_t2v_turbo",
    "minimax-h3-fl2va-fp8_t2v_balanced",
    "minimax-h3-fastvideo-int8_t2v_turbo",
    "minimax-h3-fastvideo-int8_t2v_turbo_2stage",
)
# One id per workflow, and each workflow's own uploads as boolean placeholders.
_H3_KEYFRAME_WORKFLOW_IDS = {
    "t2v": "minimax-h3-fl2va-fp8_t2v",
    "i2v": "minimax-h3-fl2va-fp8_i2v",
    "flf2v": "minimax-h3-fl2va-fp8_flf2v",
    "ia2v": "minimax-h3-fastvideo-int8_ia2v_turbo",
    "flfa2v": "minimax-h3-fastvideo-int8_flfa2v_turbo",
    "a2v": "minimax-h3-fastvideo-int8_a2v_turbo",
    "r2v": "minimax-h3-ref2va-fp8_r2v",
}
_H3_KEYFRAME_WORKFLOW_UPLOADS = {
    "t2v": (),
    "i2v": ("referenceImage",),
    "flf2v": ("referenceImage", "referenceImageEnd"),
    "ia2v": ("referenceImage", "referenceAudio"),
    "flfa2v": ("referenceImage", "referenceImageEnd", "referenceAudio"),
    "a2v": ("referenceAudio",),
    "r2v": ("referenceImage",),
}
_BOTH_ANCHORS_HINT = "use referenceImage and referenceImageEnd for the first and last frames"


def _keyframe_edge_hint(workflow: str, frames: int) -> str:
    """What the frame error adds for frame 0 or the last frame, by workflow."""

    if workflow in ("i2v", "flf2v", "flfa2v"):
        return _BOTH_ANCHORS_HINT
    if workflow == "ia2v":
        return (
            "use referenceImage for the first frame, and the last frame "
            f"({frames - 1}) cannot be pinned"
        )
    return f"frames 0 and {frames - 1} cannot be pinned"


def _keyframes_wrong_model(model_id: str) -> str:
    return (
        "keyframes is supported only by the MiniMax H3 image-to-video, first/last-frame, "
        "Sound to Video and Reference to Video workflows (i2v, flf2v, ia2v, flfa2v, a2v and "
        f"r2v model ids); {model_id} does not accept keyframes."
    )


def _keyframe_steps(model_id: str) -> int:
    if (
        is_minimax_h3_fasth3_reference_model(model_id)
        or is_minimax_h3_prism_model(model_id)
        or is_minimax_h3_singularity_v3_model(model_id)
    ):
        return 8
    if is_minimax_h3_turbo_model(model_id):
        return 4
    return 8 if is_minimax_h3_balanced_model(model_id) else 20


def _keyframe_params(model_id: str, **changes: Any) -> dict[str, Any]:
    """An otherwise valid H3 request; duration 10 resolves 243 frames."""

    params: dict[str, Any] = {
        "type": "video",
        "modelId": model_id,
        "positivePrompt": "One continuous shot through the record store.",
        "numberOfMedia": 1,
        "duration": 10,
        "width": 1344,
        "height": 768,
        "steps": _keyframe_steps(model_id),
    }
    for field in _H3_KEYFRAME_WORKFLOW_UPLOADS[get_video_workflow_type(model_id) or "t2v"]:
        params[field] = True
    for key, value in changes.items():
        if value is None:
            params.pop(key, None)
        else:
            params[key] = value
    return params


def _keyframe_request(params: dict[str, Any]) -> dict[str, Any]:
    return create_job_request_message("h3-keyframes", params, model_options("video"))["keyFrames"][
        0
    ]


def _flags(keyframe: dict[str, Any], prefix: str) -> list[str]:
    return [key for key in keyframe if key.startswith(prefix)]


def _keyframe_image_flags(count: int) -> list[str]:
    return [f"hasKeyframeImage{n}" for n in range(1, count + 1)]


def _assert_keyframe_error(params: dict[str, Any], message: str) -> None:
    with pytest.raises(ApiError) as caught:
        _keyframe_request(params)
    assert str(caught.value) == message


def _frame_index_error(
    index: int, frames: int, got: str, *, duration: str | None = None, hint: str | None = None
) -> str:
    """The frame error names the count a duration resolved to, and explains the
    edge frames only for frame 0 or the last frame."""

    video = (
        f"a {frames}-frame video"
        if duration is None
        else f"the {frames}-frame video that duration {duration} resolves to"
    )
    return (
        f"keyframes[{index}].frameIndex must be an integer between 1 and {frames - 2} for "
        f"{video} (got {got}){f'; {hint}' if hint else ''}."
    )


def test_minimax_h3_keyframe_models_are_every_workflow_except_t2v() -> None:
    assert sogni_client.MINIMAX_H3_MAX_KEYFRAMES == 8
    assert sogni_client.isMinimaxH3KeyframeModel is sogni_client.is_minimax_h3_keyframe_model
    assert len(_MINIMAX_H3_KEYFRAME_IDS) == 27
    every_id = (*_MINIMAX_H3_KEYFRAME_IDS, *_MINIMAX_H3_NON_KEYFRAME_IDS)
    assert len(every_id) == 32
    assert all(is_minimax_h3_model(model_id) for model_id in every_id)
    assert (
        tuple(filter(sogni_client.is_minimax_h3_keyframe_model, every_id))
        == _MINIMAX_H3_KEYFRAME_IDS
    )
    for model_id in (
        # Audio-guide workflow names on the wrong checkpoint are not audio-guide ids.
        "minimax-h3-fl2va-fp8_ia2v_turbo",
        "minimax-h3-fastvideo-int8_flfa2v_balanced",
        "ltx23-22b-fp8_i2v_distilled",
        "ltx23-22b-fp8_ia2v_distilled",
        "wan_v2.2-14b-fp8_i2v_lightx2v",
        "happyhorse-1.1-i2v",
        "happyhorse-1.1-r2v",
        "seedance-2-5",
        "not-a-model",
    ):
        assert not sogni_client.is_minimax_h3_keyframe_model(model_id), model_id


def test_minimax_h3_keyframes_reach_their_own_slots_in_caller_order() -> None:
    ids = _H3_KEYFRAME_WORKFLOW_IDS
    # i2v with only a first frame and one keyframe.
    i2v = _keyframe_request(
        _keyframe_params(ids["i2v"], keyframes=[{"image": True, "frameIndex": 96}])
    )
    assert i2v["frames"] == 243
    assert i2v["hasReferenceImage"] is True
    assert "hasReferenceImageEnd" not in i2v
    assert _flags(i2v, "hasKeyframeImage") == ["hasKeyframeImage1"]
    assert _flags(i2v, "hasContextImage") == []
    assert i2v["keyframeFrameIndices"] == [96]

    # flf2v with two keyframes: slots and indices keep the caller's order.
    flf2v = _keyframe_request(
        _keyframe_params(
            ids["flf2v"],
            keyframes=[
                {"image": b"late", "frameIndex": 180},
                {"image": b"early", "frameIndex": 60},
            ],
        )
    )
    assert flf2v["hasReferenceImage"] is True
    assert flf2v["hasReferenceImageEnd"] is True
    assert _flags(flf2v, "hasKeyframeImage") == _keyframe_image_flags(2)
    assert flf2v["keyframeFrameIndices"] == [180, 60]

    # Sound to Video keeps its audio and anchors; keyframes add their own slots.
    for workflow in ("ia2v", "flfa2v", "a2v"):
        keyframe = _keyframe_request(
            _keyframe_params(
                ids[workflow],
                duration=None,
                frames=192,
                keyframes=[{"image": True, "frameIndex": 48}, {"image": True, "frameIndex": 144}],
            )
        )
        assert keyframe["hasReferenceAudio"] is True, workflow
        assert keyframe.get("hasReferenceImage") is (None if workflow == "a2v" else True)
        assert keyframe.get("hasReferenceImageEnd") is (True if workflow == "flfa2v" else None)
        assert _flags(keyframe, "hasKeyframeImage") == _keyframe_image_flags(2), workflow
        assert _flags(keyframe, "hasContextImage") == [], workflow
        assert keyframe["keyframeFrameIndices"] == [48, 144], workflow

    # Ref2VA sends references and keyframes together: references keep their
    # contextImage slots (offset past referenceImage), keyframes take keyframeImage.
    r2v = _keyframe_request(
        _keyframe_params(
            ids["r2v"],
            contextImages=[True, True],
            keyframes=[{"image": True, "frameIndex": 60}, {"image": True, "frameIndex": 150}],
        )
    )
    assert r2v["hasReferenceImage"] is True
    assert _flags(r2v, "hasContextImage") == ["hasContextImage2", "hasContextImage3"]
    assert _flags(r2v, "hasKeyframeImage") == _keyframe_image_flags(2)
    assert r2v["keyframeFrameIndices"] == [60, 150]

    # The two-stage id takes the FastH3 request unchanged, keyframes included.
    two_stage_params = _keyframe_params(
        "minimax-h3-fastvideo-int8_flf2v_turbo_2stage",
        width=672,
        height=384,
        keyframes=[{"image": True, "frameIndex": 120}],
    )
    two_stage = _keyframe_request(two_stage_params)
    assert two_stage["modelID"] == "minimax-h3-fastvideo-int8_flf2v_turbo_2stage"
    assert two_stage["hasKeyframeImage1"] is True
    assert two_stage["keyframeFrameIndices"] == [120]
    base = _keyframe_request(
        {**two_stage_params, "modelId": "minimax-h3-fastvideo-int8_flf2v_turbo"}
    )
    assert {**two_stage, "modelID": "minimax-h3-fastvideo-int8_flf2v_turbo"} == base

    # Every keyframe id accepts the full eight, in keyframeImage1..8, and the
    # first and last pinnable frames (1 and frames - 2).
    eight = [{"image": True, "frameIndex": 10 + index * 20} for index in range(8)]
    for model_id in _MINIMAX_H3_KEYFRAME_IDS:
        keyframe = _keyframe_request(_keyframe_params(model_id, keyframes=eight))
        assert _flags(keyframe, "hasKeyframeImage") == _keyframe_image_flags(8), model_id
        assert keyframe["keyframeFrameIndices"] == [10, 30, 50, 70, 90, 110, 130, 150]
        edges = _keyframe_request(
            _keyframe_params(
                model_id,
                keyframes=[{"image": True, "frameIndex": 241}, {"image": True, "frameIndex": 1}],
            )
        )
        assert edges["keyframeFrameIndices"] == [241, 1], model_id


def test_minimax_h3_keyframes_check_frames_resolved_from_duration_or_frames() -> None:
    # 8 s resolves 192 frames, so the last keyframe frame is 190.
    by_duration = _keyframe_request(
        _keyframe_params(
            "minimax-h3-fl2va-fp8_i2v",
            duration=8,
            keyframes=[{"image": True, "frameIndex": 190}],
        )
    )
    assert by_duration["frames"] == 192
    assert by_duration["keyframeFrameIndices"] == [190]
    _assert_keyframe_error(
        _keyframe_params(
            "minimax-h3-fl2va-fp8_i2v", duration=8, keyframes=[{"image": True, "frameIndex": 191}]
        ),
        _frame_index_error(0, 192, "191", duration="8", hint=_BOTH_ANCHORS_HINT),
    )
    by_frames = _keyframe_request(
        _keyframe_params(
            "minimax-h3-fl2va-fp8_flf2v",
            duration=None,
            frames=124,
            keyframes=[{"image": True, "frameIndex": 122}],
        )
    )
    assert by_frames["frames"] == 124
    assert by_frames["keyframeFrameIndices"] == [122]
    _assert_keyframe_error(
        _keyframe_params(
            "minimax-h3-fl2va-fp8_i2v", duration=None, keyframes=[{"image": True, "frameIndex": 30}]
        ),
        "keyframes need the video length: pass frames or duration.",
    )


def test_minimax_h3_keyframe_errors_name_the_duration_snap_and_edge_frames() -> None:
    i2v = "minimax-h3-fl2va-fp8_i2v"
    # A duration snaps to the 124 + n*17 grid, so 6 s is 141 frames, not 144.
    for seconds, frames in ((124 / 24, 124), (6, 141), (6.5, 158), (8, 192), (10, 243)):
        assert calculate_video_frames(i2v, seconds, 24) == frames, seconds
        request = _keyframe_request(
            _keyframe_params(
                i2v, duration=seconds, keyframes=[{"image": True, "frameIndex": frames - 2}]
            )
        )
        assert request["frames"] == frames, seconds
    _assert_keyframe_error(
        _keyframe_params(i2v, duration=6, keyframes=[{"image": True, "frameIndex": 144}]),
        "keyframes[0].frameIndex must be an integer between 1 and 139 for the 141-frame video "
        "that duration 6 resolves to (got 144).",
    )
    # The duration prints as JavaScript's String(number) does: 6.0 is "6".
    for duration, text in ((6.0, "6"), ("6", "6"), (6.5, "6.5")):
        frames = calculate_video_frames(i2v, float(duration), 24)
        _assert_keyframe_error(
            _keyframe_params(
                i2v, duration=duration, keyframes=[{"image": True, "frameIndex": frames}]
            ),
            _frame_index_error(0, frames, str(frames), duration=text),
        )
    # The edge-frame hint follows each workflow's inputs, word for word.
    prefix = (
        "keyframes[0].frameIndex must be an integer between 1 and 139 for a 141-frame video "
        "(got 140); "
    )
    for workflow, hint in (
        ("i2v", "use referenceImage and referenceImageEnd for the first and last frames."),
        (
            "ia2v",
            "use referenceImage for the first frame, and the last frame (140) cannot be pinned.",
        ),
        ("a2v", "frames 0 and 140 cannot be pinned."),
        ("r2v", "frames 0 and 140 cannot be pinned."),
    ):
        _assert_keyframe_error(
            _keyframe_params(
                _H3_KEYFRAME_WORKFLOW_IDS[workflow],
                duration=None,
                frames=141,
                keyframes=[{"image": True, "frameIndex": 140}],
            ),
            prefix + hint,
        )
    # Frame 0 and the last frame carry the hint on every workflow; any other
    # out-of-range frame does not.
    for workflow in ("i2v", "flf2v", "ia2v", "flfa2v", "a2v", "r2v"):
        for frame_index, edge in ((0, True), (140, True), (141, False), (-1, False), (150, False)):
            _assert_keyframe_error(
                _keyframe_params(
                    _H3_KEYFRAME_WORKFLOW_IDS[workflow],
                    duration=None,
                    frames=141,
                    keyframes=[{"image": True, "frameIndex": frame_index}],
                ),
                _frame_index_error(
                    0,
                    141,
                    str(frame_index),
                    hint=_keyframe_edge_hint(workflow, 141) if edge else None,
                ),
            )


def test_minimax_h3_empty_keyframes_are_no_keyframes_on_any_model() -> None:
    for model_id in (
        "minimax-h3-fl2va-fp8_i2v",
        "minimax-h3-fl2va-fp8_t2v",
        "minimax-h3-fastvideo-int8_a2v_turbo",
        "minimax-h3-fastvideo-int8_flf2v_turbo_2stage",
    ):
        keyframe = _keyframe_request(_keyframe_params(model_id, keyframes=[]))
        assert _flags(keyframe, "hasKeyframeImage") == [], model_id
        assert "keyframeFrameIndices" not in keyframe, model_id


def test_minimax_h3_keyframes_are_refused_by_t2v_and_every_other_model() -> None:
    assert _keyframes_wrong_model("minimax-h3-fl2va-fp8_t2v") == (
        "keyframes is supported only by the MiniMax H3 image-to-video, first/last-frame, Sound "
        "to Video and Reference to Video workflows (i2v, flf2v, ia2v, flfa2v, a2v and r2v model "
        "ids); minimax-h3-fl2va-fp8_t2v does not accept keyframes."
    )
    for model_id in (
        *_MINIMAX_H3_NON_KEYFRAME_IDS,
        "ltx23-22b-fp8_i2v_distilled",
        "wan_v2.2-14b-fp8_i2v_lightx2v",
        "happyhorse-1.1-i2v",
        "seedance-2-5",
        "wan3.0-video",
    ):
        _assert_keyframe_error(
            {
                "type": "video",
                "modelId": model_id,
                "positivePrompt": "a kite",
                "numberOfMedia": 1,
                "duration": 10,
                "referenceImage": True,
                "keyframes": [{"image": True, "frameIndex": 60}],
            },
            _keyframes_wrong_model(model_id),
        )
    # The model check comes first, even for a malformed list.
    _assert_keyframe_error(
        _keyframe_params("minimax-h3-fl2va-fp8_t2v", keyframes={"image": True, "frameIndex": 60}),
        _keyframes_wrong_model("minimax-h3-fl2va-fp8_t2v"),
    )


def test_minimax_h3_keyframe_errors_match_sogni_client_word_for_word() -> None:
    i2v = "minimax-h3-fl2va-fp8_i2v"
    flf2v = "minimax-h3-fl2va-fp8_flf2v"
    eight = [{"image": True, "frameIndex": 10 + index * 20} for index in range(8)]
    _assert_keyframe_error(
        _keyframe_params(i2v, keyframes={"image": True, "frameIndex": 60}),
        "keyframes must be an array of { image, frameIndex } entries.",
    )
    _assert_keyframe_error(
        _keyframe_params(
            "minimax-h3-ref2va-fp8_r2v", keyframes=[*eight, {"image": True, "frameIndex": 200}]
        ),
        "keyframes accepts at most 8 entries (got 9).",
    )
    for keyframes, message in (
        ([{"frameIndex": 60}], "keyframes[0].image is required."),
        ([None], "keyframes[0].image is required."),
        ([True], "keyframes[0].image is required."),
        (
            [{"image": True, "frameIndex": 60}, {"image": False, "frameIndex": 61}],
            "keyframes[1].image is required.",
        ),
        # A missing image is reported before any frame problem.
        (
            [{"image": True, "frameIndex": 0}, {"image": None, "frameIndex": 61}],
            "keyframes[1].image is required.",
        ),
    ):
        _assert_keyframe_error(_keyframe_params(flf2v, keyframes=keyframes), message)
    # _keyframe_params asks for duration 10, which resolves 243 frames.
    for frame_index, got, edge in (
        (0, "0", True),
        (242, "242", True),
        (243, "243", False),
        (-5, "-5", False),
        (2.5, "2.5", False),
        (float("nan"), "NaN", False),
        ("60", '"60"', False),
        ("0", '"0"', False),
        (None, "nothing", False),
        (True, "true", False),
        # False == 0 in Python, but JavaScript's false is not frame 0.
        (False, "false", False),
        ([60], "an array", False),
        ({"at": 60}, "an object", False),
        # Python only: a float is never an integer frame, even a whole one.
        (60.0, "60.0", False),
    ):
        _assert_keyframe_error(
            _keyframe_params(i2v, keyframes=[{"image": True, "frameIndex": frame_index}]),
            _frame_index_error(
                0, 243, got, duration="10", hint=_BOTH_ANCHORS_HINT if edge else None
            ),
        )
    _assert_keyframe_error(
        _keyframe_params(i2v, keyframes=[{"image": True}]),
        _frame_index_error(0, 243, "nothing", duration="10"),
    )
    _assert_keyframe_error(
        _keyframe_params(
            "minimax-h3-fastvideo-int8_a2v_turbo",
            keyframes=[
                {"image": True, "frameIndex": 30},
                {"image": True, "frameIndex": 241},
                {"image": True, "frameIndex": 30},
            ],
        ),
        "keyframes must use different frames; frame 30 is used twice.",
    )
    _assert_keyframe_error(
        _keyframe_params(
            i2v,
            keyframes=[{"image": True, "frameIndex": 30}, {"image": True, "frameIndex": 300}],
        ),
        _frame_index_error(1, 243, "300", duration="10"),
    )


def test_minimax_h3_keyframes_keep_each_workflows_input_rules() -> None:
    ids = _H3_KEYFRAME_WORKFLOW_IDS
    keyframes = [{"image": True, "frameIndex": 30}]
    for workflow, changes, pattern in (
        ("i2v", {"referenceImage": None}, "i2v workflow requires at least one of referenceImage"),
        ("flf2v", {"referenceImageEnd": None}, "flf2v workflow requires referenceImageEnd"),
        ("i2v", {"contextImages": [True]}, "contextImages is supported only by MiniMax H3 r2v"),
        ("ia2v", {"contextImages": [True]}, "contextImages is supported only by MiniMax H3 r2v"),
        ("a2v", {"referenceAudio": None}, "a2v workflow requires referenceAudio"),
        ("r2v", {"referenceImageEnd": True}, "referenceImageEnd"),
    ):
        with pytest.raises(ApiError, match=pattern):
            _keyframe_request(_keyframe_params(ids[workflow], keyframes=keyframes, **changes))


async def _create_keyframe_project(
    responses: list[str], **params: Any
) -> tuple[FakeClient, dict[str, Any]]:
    client = FakeClient([{"data": {"uploadUrl": f"https://upload.example/{n}"}} for n in responses])
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("video"))
    await api.create(**params)
    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    return client, request["keyFrames"][0]


def _upload_types(client: FakeClient) -> list[str]:
    return [call["params"]["type"] for call in client.rest.calls if call["method"] == "GET"]


def _upload_bodies(client: FakeClient) -> list[bytes]:
    return [call["data"] for call in client.rest.calls if call["method"] == "PUT"]


async def test_minimax_h3_keyframes_upload_to_keyframe_slots_in_caller_order() -> None:
    # i2v: a placeholder keyframe keeps its slot and flag but uploads nothing.
    # Python names normalize the nested frame_index to the wire's frameIndex.
    client, keyframe = await _create_keyframe_project(
        ["first", "keyframe-1", "keyframe-3"],
        type="video",
        model_id="minimax-h3-fl2va-fp8_i2v",
        positive_prompt="One continuous shot through the record store.",
        number_of_media=1,
        duration=10,
        width=1344,
        height=768,
        steps=20,
        reference_image=PNG + b"first",
        keyframes=[
            {"image": PNG + b"at-180", "frame_index": 180},
            {"image": True, "frame_index": 90},
            {"image": PNG + b"at-30", "frameIndex": 30},
        ],
    )
    assert _upload_types(client) == ["referenceImage", "keyframeImage1", "keyframeImage3"]
    assert _upload_bodies(client) == [PNG + b"first", PNG + b"at-180", PNG + b"at-30"]
    assert _flags(keyframe, "hasKeyframeImage") == _keyframe_image_flags(3)
    assert _flags(keyframe, "hasContextImage") == []
    assert keyframe["keyframeFrameIndices"] == [180, 90, 30]

    # ia2v: the first frame and the driving audio upload as before.
    client, keyframe = await _create_keyframe_project(
        ["first", "keyframe-1", "keyframe-2", "song"],
        type="video",
        model_id="minimax-h3-fastvideo-int8_ia2v_turbo",
        positive_prompt="The singer performs the uploaded song under warm stage light.",
        number_of_media=1,
        frames=243,
        width=1344,
        height=768,
        steps=4,
        reference_image=PNG + b"first",
        reference_audio=MP3,
        keyframes=[
            {"image": PNG + b"at-72", "frame_index": 72},
            {"image": PNG + b"at-168", "frame_index": 168},
        ],
    )
    assert _upload_types(client) == [
        "referenceImage",
        "keyframeImage1",
        "keyframeImage2",
        "referenceAudio",
    ]
    assert _upload_bodies(client) == [PNG + b"first", PNG + b"at-72", PNG + b"at-168", MP3]
    assert keyframe["hasReferenceImage"] is True
    assert keyframe["hasReferenceAudio"] is True
    assert _flags(keyframe, "hasKeyframeImage") == _keyframe_image_flags(2)
    assert keyframe["keyframeFrameIndices"] == [72, 168]

    # r2v: references in referenceImage + contextImage2..3, keyframes in
    # keyframeImage1..2, in one request.
    client, keyframe = await _create_keyframe_project(
        ["reference-1", "reference-2", "reference-3", "keyframe-1", "keyframe-2"],
        type="video",
        model_id="minimax-h3-ref2va-fp8_r2v",
        positive_prompt="<Subject 1> walks across the rooftop.",
        number_of_media=1,
        duration=10,
        width=1344,
        height=768,
        steps=20,
        reference_image=PNG + b"reference-1",
        context_images=[PNG + b"reference-2", PNG + b"reference-3"],
        keyframes=[
            {"image": PNG + b"at-60", "frame_index": 60},
            {"image": PNG + b"at-150", "frame_index": 150},
        ],
    )
    assert _upload_types(client) == [
        "referenceImage",
        "contextImage2",
        "contextImage3",
        "keyframeImage1",
        "keyframeImage2",
    ]
    assert _upload_bodies(client) == [
        PNG + b"reference-1",
        PNG + b"reference-2",
        PNG + b"reference-3",
        PNG + b"at-60",
        PNG + b"at-150",
    ]
    assert keyframe["hasReferenceImage"] is True
    assert _flags(keyframe, "hasContextImage") == ["hasContextImage2", "hasContextImage3"]
    assert _flags(keyframe, "hasKeyframeImage") == _keyframe_image_flags(2)
    assert keyframe["keyframeFrameIndices"] == [60, 150]


async def test_minimax_h3_refused_keyframe_requests_upload_and_send_nothing() -> None:
    for params, message in (
        (
            {
                "model_id": "minimax-h3-fl2va-fp8_t2v",
                "keyframes": [{"image": PNG, "frame_index": 60}],
            },
            _keyframes_wrong_model("minimax-h3-fl2va-fp8_t2v"),
        ),
        (
            {
                "model_id": "minimax-h3-fl2va-fp8_i2v",
                "reference_image": PNG,
                "keyframes": [{"image": PNG, "frame_index": 243}],
            },
            _frame_index_error(0, 243, "243", duration="10"),
        ),
    ):
        client = FakeClient()
        api = ProjectsApi(client)
        api.get_model_options = AsyncMock(return_value=model_options("video"))
        with pytest.raises(ApiError) as caught:
            await api.create(
                type="video",
                positive_prompt="a kite",
                number_of_media=1,
                duration=10,
                **params,
            )
        assert str(caught.value) == message
        assert client.rest.calls == []
        assert client.socket.sent == []


@pytest.mark.parametrize("phase", ["options", "validation", "assets", "send", "cancel"])
async def test_failed_submission_disposes_unsubmitted_project(
    monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    captured: list[Project] = []
    timer_handles: list[asyncio.TimerHandle] = []
    initialize = Project.__init__

    def capture_project(self: Project, *args: Any, **kwargs: Any) -> None:
        initialize(self, *args, **kwargs)
        captured.append(self)
        assert self._timeout_handle is not None
        timer_handles.append(self._timeout_handle)

    monkeypatch.setattr(Project, "__init__", capture_project)
    api.get_model_options = AsyncMock(return_value=model_options("video"))  # type: ignore[method-assign]
    api._process_assets = AsyncMock()  # type: ignore[method-assign]
    client.socket.send = AsyncMock()  # type: ignore[method-assign]
    failure = RuntimeError("submission failed")
    if phase == "options":
        api.get_model_options.side_effect = failure
    elif phase == "assets":
        api._process_assets.side_effect = failure
    elif phase in {"send", "cancel"}:

        async def fail_send(*args: Any) -> None:
            assert captured[0].id in api._unadmitted_requests
            if phase == "cancel":
                raise asyncio.CancelledError
            raise failure

        client.socket.send.side_effect = fail_send

    params = _h3_params("minimax-h3-fastvideo-int8_t2v_turbo", 20 if phase == "validation" else 4)
    expected_error = (
        asyncio.CancelledError
        if phase == "cancel"
        else ApiError
        if phase == "validation"
        else RuntimeError
    )
    with pytest.raises(expected_error):
        await api.create(params)
    assert len(captured) == 1
    assert timer_handles[0].cancelled()
    assert captured[0]._timeout_handle is None
    assert captured[0]._completion.cancelled()
    assert api._projects == []
    assert api._unadmitted_requests == {}


async def test_minimax_h3_two_stage_estimates_use_the_model_id_and_refuse_output_scale() -> None:
    quote = {
        "quote": {
            "project": {
                "costInToken": "1",
                "costInUSD": "2",
                "costInSpark": "3",
                "costInSogni": "4",
            }
        }
    }

    class QuoteSocket(FakeSocket):
        async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
            self.get_calls.append((path, params))
            return quote

    client = FakeClient()
    client.socket = QuoteSocket()
    api = ProjectsApi(client)
    base = {
        "tokenType": "spark",
        "model": "minimax-h3-fastvideo-int8_t2v_turbo_2stage",
        "width": 1344,
        "height": 768,
        "duration": 6,
        "fps": 24,
        "steps": 4,
        "numberOfMedia": 1,
    }
    await api.estimate_video_cost(base)
    await api.estimate_video_cost(
        {**base, "model": "minimax-h3-fastvideo-int8_i2v_turbo_2stage", "width": 960, "height": 544}
    )
    await api.estimate_video_cost(
        {
            **base,
            "model": "minimax-h3-fastvideo-int8_flf2v_turbo_2stage",
            "width": 672,
            "height": 384,
        }
    )
    paths = [path for path, _query in client.socket.get_calls]
    assert paths == [
        "/api/v1/job-video/estimate/spark/minimax-h3-fastvideo-int8_t2v_turbo_2stage/1344/768/141/24/4/1",
        "/api/v1/job-video/estimate/spark/minimax-h3-fastvideo-int8_i2v_turbo_2stage/960/544/141/24/4/1",
        "/api/v1/job-video/estimate/spark/minimax-h3-fastvideo-int8_flf2v_turbo_2stage/672/384/141/24/4/1",
    ]
    sent = [
        {key: value for key, value in (query or {}).items() if value is not None}
        for _path, query in client.socket.get_calls
    ]
    assert sent == [{}, {}, {}]

    # The retired outputScale is refused with the socket's wording before any request.
    retired = {**base, "model": "minimax-h3-fastvideo-int8_t2v_turbo"}
    for changes in ({"output_scale": 2}, {"outputScale": 1}):
        with pytest.raises(ApiError, match=_RETIRED_OUTPUT_SCALE):
            await api.estimate_video_cost({**retired, **changes})
    assert len(client.socket.get_calls) == 3


async def test_video_estimate_sends_the_minimax_h3_keyframe_count() -> None:
    quote = {
        "quote": {
            "project": {
                "costInToken": "1",
                "costInUSD": "2",
                "costInSpark": "3",
                "costInSogni": "4",
            }
        }
    }

    class QuoteSocket(FakeSocket):
        async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
            self.get_calls.append((path, params))
            return quote

    client = FakeClient()
    client.socket = QuoteSocket()
    api = ProjectsApi(client)
    base = {
        "tokenType": "spark",
        "model": "minimax-h3-fastvideo-int8_ia2v_turbo",
        "width": 1344,
        "height": 768,
        "frames": 192,
        "fps": 24,
        "steps": 4,
        "numberOfMedia": 1,
    }
    await api.estimate_video_cost({**base, "keyframe_count": 8})
    await api.estimate_video_cost({**base, "keyframes": [{}, {}, {}]})
    await api.estimate_video_cost({**base, "keyframeCount": 0})
    await api.estimate_video_cost({**base, "keyframeCount": True})
    sent = [(query or {}).get("keyframeCount") for _path, query in client.socket.get_calls]
    assert sent == [8, 3, None, None]


# MiniMax H3 video extension, mirroring sogni-client's
# `scripts/check-minimax-h3-extend.cjs`: a text-to-video job that carries
# `referenceVideo` continues that video from its last 22 frames and their audio.
_H3_EXTEND_ID = "minimax-h3-fastvideo-int8_t2v_turbo"
# Each tier pins its own step count.
_H3_EXTEND_STEPS = {
    "minimax-h3-fl2va-fp8_t2v": 20,
    "minimax-h3-fl2va-fp8_t2v_balanced": 8,
    _H3_EXTEND_ID: 4,
    "minimax-h3-fastvideo-int8_t2v_turbo_2stage": 4,
}
_H3_LIGHTX2V_TURBO = "minimax-h3-fl2va-fp8_t2v_turbo"
_H3_EXTEND_ONLY = (
    "extendOutput applies only to a MiniMax H3 video extension: a referenceVideo on a "
    "model that extends (isMinimaxH3ExtendModel)."
)
_H3_EXTEND_VALUES = (
    "extendOutput must be 'extended' (the source and the new footage as one video) or "
    "'continuation' (the new footage alone)."
)
MP4 = b"\x00\x00\x00\x18ftypisom" + b"\0" * 16


def _h3_extend_frame(**changes: Any) -> dict[str, Any]:
    model_id = changes.get("modelId", _H3_EXTEND_ID)
    params = {
        "type": "video",
        "modelId": model_id,
        "numberOfMedia": 1,
        "positivePrompt": "The vendor laughs and hands her the bowl.",
        "frames": 141,
        "width": 1344,
        "height": 768,
        "steps": _H3_EXTEND_STEPS.get(model_id, 4),
        "guidance": 1,
        **changes,
    }
    return create_job_request_message("h3-extend", params, model_options("video"))["keyFrames"][0]


def test_minimax_h3_extend_models_accept_an_optional_source_video() -> None:
    for model_id in _H3_EXTEND_STEPS:
        assert is_minimax_h3_extend_model(model_id), model_id
        assert _video_asset_requirements(model_id) is _MINIMAX_H3_T2V_ASSETS, model_id
        frame = _h3_extend_frame(modelId=model_id, referenceVideo=b"v")
        assert frame["hasReferenceVideo"] is True, model_id
    for model_id in (
        "minimax-h3-fastvideo-int8_i2v_turbo_2stage",
        "minimax-h3-fastvideo-int8_a2v_turbo",
        "minimax-h3-ref2va-fp8_r2v_turbo",
    ):
        assert not is_minimax_h3_extend_model(model_id), model_id
    # LightX2V Turbo lost the source a few frames after the join in testing, so
    # it still refuses one.
    assert not is_minimax_h3_extend_model(_H3_LIGHTX2V_TURBO)
    assert _video_asset_requirements(_H3_LIGHTX2V_TURBO)["referenceVideo"] == "forbidden"
    with pytest.raises(ApiError, match="t2v workflow does not support referenceVideo"):
        _h3_extend_frame(modelId=_H3_LIGHTX2V_TURBO, referenceVideo=b"v")
    # Only referenceVideo differs from generic t2v.
    assert {
        **_MINIMAX_H3_T2V_ASSETS,
        "referenceVideo": VIDEO_WORKFLOW_ASSETS["t2v"]["referenceVideo"],
    } == VIDEO_WORKFLOW_ASSETS["t2v"]
    assert _MINIMAX_H3_T2V_ASSETS["referenceVideo"] == "optional"
    assert VIDEO_WORKFLOW_ASSETS["t2v"]["referenceVideo"] == "forbidden"
    assert _video_asset_requirements("wan_v2.2-14b-fp8_t2v")["referenceVideo"] == "forbidden"
    for model_id in ("minimax-h3-fastvideo-int8_i2v_turbo", "minimax-h3-fl2va-fp8_flf2v"):
        assert _video_asset_requirements(model_id)["referenceVideo"] == "forbidden", model_id


async def test_minimax_h3_extend_asset_config_reports_the_optional_source() -> None:
    api = ProjectsApi(FakeClient())
    config = await api.get_video_asset_config(_H3_EXTEND_ID)
    assert config == {"workflowType": "t2v", "assets": _MINIMAX_H3_T2V_ASSETS}
    lightx2v = await api.get_video_asset_config(_H3_LIGHTX2V_TURBO)
    assert lightx2v["assets"]["referenceVideo"] == "forbidden"


def test_minimax_h3_extension_source_rides_the_unnumbered_reference_video_upload() -> None:
    source = b"source video"
    extended = _h3_extend_frame(referenceVideo=source)
    assert extended["hasReferenceVideo"] is True
    assert [key for key in extended if re.match(r"^hasReferenceVideo\d", key)] == []
    # The job renders the full frame count; the worker trims the pinned head.
    assert extended["frames"] == 141
    # Without a source it is ordinary text-to-video.
    assert "hasReferenceVideo" not in _h3_extend_frame()
    # The worker needs a Sogni upload, so external video URLs stay refused.
    with pytest.raises(ApiError) as caught:
        _h3_extend_frame(referenceVideoUrls=["https://example.com/source.mp4"])
    assert (
        str(caught.value)
        == "External reference URLs are supported only by Seedance, Wan 3, HappyWan, and PixVerse models."
    )
    with pytest.raises(ApiError, match="i2v workflow does not support referenceVideo"):
        _h3_extend_frame(
            modelId="minimax-h3-fastvideo-int8_i2v_turbo",
            referenceImage=source,
            referenceVideo=source,
        )


def test_minimax_h3_extend_output_is_sent_only_when_asked_on_an_extension() -> None:
    source = b"source video"
    # Delivery: left to the default (the whole extended video) unless asked; the
    # new footage alone on request.
    assert "extendOutput" not in _h3_extend_frame(referenceVideo=source)
    assert "extendOutput" not in _h3_extend_frame(referenceVideo=source, extendOutput=None)
    for value in ("continuation", "extended"):
        frame = _h3_extend_frame(referenceVideo=source, extendOutput=value)
        assert frame["extendOutput"] == value
    for value in ("both", "", True):
        with pytest.raises(ApiError) as caught:
            _h3_extend_frame(referenceVideo=source, extendOutput=value)
        assert str(caught.value) == _H3_EXTEND_VALUES
    for changes in (
        {"extendOutput": "continuation"},
        {
            "modelId": "minimax-h3-fastvideo-int8_i2v_turbo",
            "referenceImage": b"i",
            "extendOutput": "continuation",
        },
        {"modelId": _H3_LIGHTX2V_TURBO, "extendOutput": "extended"},
    ):
        with pytest.raises(ApiError) as caught:
            _h3_extend_frame(**changes)
        assert str(caught.value) == _H3_EXTEND_ONLY


async def test_minimax_h3_extension_uploads_its_source_and_takes_python_names() -> None:
    client, keyframe = await _create_keyframe_project(
        ["source"],
        type="video",
        model_id=_H3_EXTEND_ID,
        positive_prompt="The vendor laughs and hands her the bowl.",
        number_of_media=1,
        frames=141,
        width=1344,
        height=768,
        steps=4,
        reference_video=MP4,
        extend_output="continuation",
    )
    assert _upload_types(client) == ["referenceVideo"]
    assert _upload_bodies(client) == [MP4]
    assert keyframe["hasReferenceVideo"] is True
    assert keyframe["referenceVideoContentType"] == "video/mp4"
    assert keyframe["extendOutput"] == "continuation"


async def test_minimax_h3_extension_estimate_carries_the_video_input_flag() -> None:
    quote = {
        "quote": {
            "project": {
                "costInToken": "1",
                "costInUSD": "0.01",
                "costInSpark": "2",
                "costInSogni": "3",
            }
        }
    }

    class QuoteSocket(FakeSocket):
        async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
            self.get_calls.append((path, params))
            return quote

    client = FakeClient()
    client.socket = QuoteSocket()
    api = ProjectsApi(client)
    base = {
        "tokenType": "spark",
        "model": _H3_EXTEND_ID,
        "width": 1344,
        "height": 768,
        "frames": 141,
        "fps": 24,
        "steps": 4,
        "numberOfMedia": 1,
    }
    # The estimate carries the flag the socket prices the extension on.
    await api.estimate_video_cost({**base, "reference_video": b"source video"})
    await api.estimate_video_cost(base)
    sent = [
        (path, {key: value for key, value in (query or {}).items() if value is not None})
        for path, query in client.socket.get_calls
    ]
    plain = f"/api/v1/job-video/estimate/spark/{_H3_EXTEND_ID}/1344/768/141/24/4/1"
    # A plain text-to-video quote is unchanged.
    assert sent == [(plain, {"hasVideoInput": 1}), (plain, {})]


_H3_PRISM_EXTEND_IDS = (
    "minimax-h3-prism-int8_r2v",
    "minimax-h3-prism-int8_r2v_2stage",
    "minimax-h3-singularity-v3-int8_r2v",
    "minimax-h3-singularity-v3-int8_r2v_2stage",
)
_H3_EXTEND_MODEL_LABELS = {
    "minimax-h3-prism-int8_r2v": "MiniMax H3 Prism",
    "minimax-h3-prism-int8_r2v_2stage": "MiniMax H3 Prism",
    "minimax-h3-singularity-v3-int8_r2v": "MiniMax H3 Singularity V3",
    "minimax-h3-singularity-v3-int8_r2v_2stage": "MiniMax H3 Singularity V3",
}


def _h3_prism_extend_frame(model_id: str, **changes: Any) -> dict[str, Any]:
    return _h3_extend_frame(
        modelId=model_id,
        steps=8,
        disableNSFWFilter=True,
        **changes,
    )


def test_minimax_h3_prism_extend_wire_shape_and_validation() -> None:
    wav = b"RIFF$\x00\x00\x00WAVEfmt "
    # Non-Prism R2V models still do not extend.
    for model_id in (
        "minimax-h3-ref2va-fp8_r2v_balanced",
        "minimax-h3-ref2va-fp8_r2v_turbo",
        "minimax-h3-fastvideo-omni-int8_r2v_turbo",
    ):
        assert not is_minimax_h3_extend_model(model_id), model_id

    # T2V extend continues refusing other uploads alongside referenceVideo.
    with pytest.raises(ApiError, match="contextImages is supported only by MiniMax H3 r2v"):
        _h3_extend_frame(referenceVideo=MP4, contextImages=[PNG])
    with pytest.raises(ApiError, match="t2v workflow does not support referenceAudio"):
        _h3_extend_frame(referenceVideo=MP4, referenceAudio=MP3)
    with pytest.raises(ApiError, match="t2v workflow does not support referenceImage"):
        _h3_extend_frame(referenceVideo=MP4, referenceImage=PNG)

    for model_id in _H3_PRISM_EXTEND_IDS:
        assert is_minimax_h3_extend_model(model_id), model_id
        assert _video_asset_requirements(model_id)["referenceVideo"] == "optional"

        # Source-only Prism extend in both delivery modes.
        for extend_output in ("extended", "continuation"):
            frame = _h3_prism_extend_frame(model_id, referenceVideo=MP4, extendOutput=extend_output)
            assert frame["hasReferenceVideo"] is True
            assert frame["extendOutput"] == extend_output
            assert [k for k in frame if re.match(r"^hasReferenceVideo\d", k)] == []

        # Prism extend with contextImages (1..9), referenceAudio/referenceAudios (1..3), and loras.
        rich = _h3_prism_extend_frame(
            model_id,
            referenceVideo=MP4,
            extendOutput="continuation",
            contextImages=[PNG] * 9,
            referenceAudio=MP3,
            referenceAudios=[wav, MP3],
            loras=["h3-realism-people-t2v-i2v-r2v"],
            loraStrengths=[0.8],
            referenceVideoCompression="none",
            keyframes=[],
            referenceVideos=[],
        )
        assert rich["hasReferenceVideo"] is True
        assert rich["extendOutput"] == "continuation"
        assert "hasReferenceImage" not in rich
        assert "hasReferenceAudio" not in rich
        assert [k for k in rich if re.match(r"^hasReferenceVideo\d", k)] == []
        for idx in range(1, 10):
            assert rich[f"hasContextImage{idx}"] is True
        for idx in range(1, 4):
            assert rich[f"hasReferenceAudio{idx}"] is True
        assert rich["loras"] == ["h3-realism-people-t2v-i2v-r2v"]
        assert rich["loraStrengths"] == [0.8]

        # Refusals on Prism extend.
        for missing_source in (
            {"extendOutput": "continuation"},
            {"referenceImage": PNG, "extendOutput": "extended"},
            {"referenceVideos": [MP4], "extendOutput": "extended"},
        ):
            with pytest.raises(ApiError) as caught:
                _h3_prism_extend_frame(model_id, **missing_source)
            assert str(caught.value) == _H3_EXTEND_ONLY

        with pytest.raises(ApiError) as caught:
            _h3_prism_extend_frame(model_id, referenceVideo=MP4, extendOutput="both")
        assert str(caught.value) == _H3_EXTEND_VALUES

        model_label = _H3_EXTEND_MODEL_LABELS[model_id]
        for bad_params, pattern in (
            (
                {"referenceImage": PNG},
                rf"^{model_label} video extension does not support referenceImage",
            ),
            (
                {"referenceImageEnd": PNG},
                rf"^{model_label} video extension does not support referenceImageEnd",
            ),
            (
                {"referenceVideos": [MP4]},
                rf"^{model_label} video extension does not support numbered referenceVideos",
            ),
            (
                {"referenceVideoDurations": [5]},
                rf"^{model_label} video extension does not support referenceVideoDurations",
            ),
            (
                {"keyframes": [{"image": PNG, "frameIndex": 72}]},
                rf"^{model_label} video extension does not support keyframes",
            ),
            (
                {"keyframeImages": [PNG]},
                rf"^{model_label} video extension does not support keyframes",
            ),
            (
                {"keyframeFrameIndices": [72]},
                rf"^{model_label} video extension does not support keyframes",
            ),
            (
                {"contextImages": [PNG] * 10},
                "at most 9 uploaded reference images",
            ),
            (
                {"referenceAudio": MP3, "referenceAudios": [wav, MP3, wav]},
                "at most 3 uploaded reference audios",
            ),
            (
                {"referenceImageUrls": ["https://example.com/a.png"]},
                "MiniMax H3 r2v does not accept referenceImageUrls",
            ),
            (
                {"referenceAudioIdentity": MP3},
                "r2v workflow does not support referenceAudioIdentity",
            ),
        ):
            with pytest.raises(ApiError, match=pattern):
                _h3_prism_extend_frame(
                    model_id,
                    referenceVideo=MP4,
                    extendOutput="extended",
                    **bad_params,
                )

        with pytest.raises(ValueError, match="VPack requires an uploaded reference video"):
            _h3_prism_extend_frame(
                model_id,
                referenceVideo=MP4,
                extendOutput="extended",
                referenceVideoCompression="vpack",
            )

        with pytest.raises(
            ApiError,
            match="alignReferenceVideoAudio requires an uploaded MiniMax H3 r2v reference video",
        ):
            _h3_prism_extend_frame(
                model_id,
                referenceVideo=MP4,
                extendOutput="extended",
                alignReferenceVideoAudio=True,
            )
        assert "alignReferenceVideoAudio" not in _h3_prism_extend_frame(
            model_id,
            referenceVideo=MP4,
            extendOutput="extended",
            alignReferenceVideoAudio=False,
        )
        with pytest.raises(ApiError, match="alignReferenceVideoAudio must be a boolean"):
            _h3_prism_extend_frame(
                model_id,
                referenceVideo=MP4,
                alignReferenceVideoAudio="yes",
            )
        with pytest.raises(
            ApiError,
            match="alignReferenceVideoAudio requires an uploaded MiniMax H3 r2v reference video",
        ):
            _h3_prism_extend_frame(
                model_id,
                referenceImage=PNG,
                alignReferenceVideoAudio=True,
            )

        # Non-extend Prism/Singularity V3 R2V (extendOutput omitted) stays 100% unchanged.
        is_one_stage = model_id in (
            "minimax-h3-prism-int8_r2v",
            "minimax-h3-singularity-v3-int8_r2v",
        )
        r2v_plain = _h3_prism_extend_frame(
            model_id,
            referenceVideo=MP4,
            referenceImage=PNG,
            contextImages=[PNG],
            referenceVideos=[MP4],
            referenceVideoDurations=[5, 4],
            alignReferenceVideoAudio=True,
            keyframes=[{"image": PNG, "frameIndex": 72}],
            **({"referenceVideoCompression": "vpack"} if is_one_stage else {}),
        )
        assert "hasReferenceVideo" not in r2v_plain
        assert r2v_plain["alignReferenceVideoAudio"] is True
        assert r2v_plain["hasReferenceVideo1"] is True
        assert r2v_plain["hasReferenceVideo2"] is True
        assert r2v_plain["referenceVideo1DurationSeconds"] == 5
        assert r2v_plain["referenceVideo2DurationSeconds"] == 4
        assert r2v_plain["hasReferenceImage"] is True
        assert r2v_plain["hasContextImage2"] is True
        assert r2v_plain["hasKeyframeImage1"] is True
        assert r2v_plain["keyframeFrameIndices"] == [72]
        assert "extendOutput" not in r2v_plain
        if is_one_stage:
            assert r2v_plain["referenceVideoCompression"] == "vpack"


@pytest.mark.parametrize(
    "model_id",
    ("minimax-h3-prism-int8_r2v", "minimax-h3-singularity-v3-int8_r2v"),
)
async def test_minimax_h3_prism_extend_uploads_unnumbered_video_alongside_context_and_audio(
    model_id: str,
) -> None:
    wav = b"RIFF$\x00\x00\x00WAVEfmt "
    client, keyframe = await _create_keyframe_project(
        ["ctx1", "ctx2", "aud1", "aud2", "src"],
        type="video",
        model_id=model_id,
        positive_prompt="The scene continues smoothly.",
        number_of_media=1,
        frames=141,
        width=1344,
        height=768,
        steps=8,
        disable_nsfw_filter=True,
        reference_video=MP4,
        extend_output="continuation",
        context_images=[PNG + b"1", PNG + b"2"],
        reference_audio=MP3,
        reference_audios=[wav],
    )
    assert [
        (call["path"], call["params"]["type"], call["params"].get("id"))
        for call in client.rest.calls
        if call["method"] == "GET"
    ] == [
        ("/v1/image/uploadUrl", "contextImage1", None),
        ("/v1/image/uploadUrl", "contextImage2", None),
        ("/v1/media/uploadUrl", "referenceAudio", "referenceAudio1"),
        ("/v1/media/uploadUrl", "referenceAudio", "referenceAudio2"),
        ("/v1/media/uploadUrl", "referenceVideo", None),
    ]
    unnumbered_video_call = next(
        call
        for call in client.rest.calls
        if call["method"] == "GET" and call["params"]["type"] == "referenceVideo"
    )
    assert "id" not in unnumbered_video_call["params"]
    assert _upload_bodies(client) == [PNG + b"1", PNG + b"2", MP3, wav, MP4]
    assert keyframe["hasReferenceVideo"] is True
    assert "hasReferenceVideo1" not in keyframe
    assert keyframe["referenceVideoContentType"] == "video/mp4"
    assert "referenceVideo1ContentType" not in keyframe
    assert keyframe["hasContextImage1"] is True
    assert keyframe["hasContextImage2"] is True
    assert keyframe["hasReferenceAudio1"] is True
    assert keyframe["hasReferenceAudio2"] is True
    assert keyframe["referenceAudio1ContentType"] == "audio/mpeg"
    assert keyframe["referenceAudio2ContentType"] == "audio/wav"
    assert keyframe["extendOutput"] == "continuation"

    # Non-extend R2V (no extend_output) continues uploading numbered referenceVideo1.
    r2v_client, r2v_keyframe = await _create_keyframe_project(
        ["refvid1"],
        type="video",
        model_id=model_id,
        positive_prompt="Follow <Video 1>.",
        number_of_media=1,
        frames=141,
        width=1344,
        height=768,
        steps=8,
        disable_nsfw_filter=True,
        reference_video=MP4,
    )
    assert [
        (call["path"], call["params"]) for call in r2v_client.rest.calls if call["method"] == "GET"
    ] == [
        (
            "/v1/media/uploadUrl",
            {
                "jobId": ANY,
                "type": "referenceVideo",
                "id": "referenceVideo1",
                "contentType": "video/mp4",
            },
        )
    ]
    assert r2v_keyframe["hasReferenceVideo1"] is True
    assert "hasReferenceVideo" not in r2v_keyframe
    assert r2v_keyframe["referenceVideo1ContentType"] == "video/mp4"
    assert "referenceVideoContentType" not in r2v_keyframe


@pytest.mark.asyncio
async def test_media_upload_url_maps_numbered_roles_and_preserves_unnumbered_roles() -> None:
    client = FakeClient(
        [
            {"data": {"uploadUrl": f"https://upload.example/{name}"}}
            for name in (
                "video-unnumbered",
                "audio-unnumbered",
                "subtitle-unnumbered",
                "video-1",
                "video-2",
                "video-10",
                "audio-1",
                "audio-10",
            )
        ]
    )
    api = ProjectsApi(client)

    await api._upload_asset("job-1", "referenceVideo", MP4, media=True)
    await api._upload_asset("job-1", "referenceAudio", MP3, media=True)
    await api._upload_asset(
        "job-1", "referenceSubtitle", b"1\n00:00:00,000 --> 00:00:01,000\nHi\n", media=True
    )
    await api._upload_asset("job-1", "referenceVideo1", MP4, media=True)
    await api._upload_asset("job-1", "referenceVideo2", MP4, media=True)
    await api._upload_asset("job-1", "referenceVideo10", MP4, media=True)
    await api._upload_asset("job-1", "referenceAudio1", MP3, media=True)
    await api._upload_asset("job-1", "referenceAudio10", MP3, media=True)

    gets = [(call["path"], call["params"]) for call in client.rest.calls if call["method"] == "GET"]
    assert gets == [
        (
            "/v1/media/uploadUrl",
            {"jobId": "job-1", "type": "referenceVideo", "contentType": "video/mp4"},
        ),
        (
            "/v1/media/uploadUrl",
            {"jobId": "job-1", "type": "referenceAudio", "contentType": "audio/mpeg"},
        ),
        (
            "/v1/media/uploadUrl",
            {"jobId": "job-1", "type": "referenceSubtitle", "contentType": None},
        ),
        (
            "/v1/media/uploadUrl",
            {
                "jobId": "job-1",
                "type": "referenceVideo",
                "id": "referenceVideo1",
                "contentType": "video/mp4",
            },
        ),
        (
            "/v1/media/uploadUrl",
            {
                "jobId": "job-1",
                "type": "referenceVideo",
                "id": "referenceVideo2",
                "contentType": "video/mp4",
            },
        ),
        (
            "/v1/media/uploadUrl",
            {
                "jobId": "job-1",
                "type": "referenceVideo",
                "id": "referenceVideo10",
                "contentType": "video/mp4",
            },
        ),
        (
            "/v1/media/uploadUrl",
            {
                "jobId": "job-1",
                "type": "referenceAudio",
                "id": "referenceAudio1",
                "contentType": "audio/mpeg",
            },
        ),
        (
            "/v1/media/uploadUrl",
            {
                "jobId": "job-1",
                "type": "referenceAudio",
                "id": "referenceAudio10",
                "contentType": "audio/mpeg",
            },
        ),
    ]


@pytest.mark.parametrize(
    ("base_model", "two_stage_model"),
    (
        ("minimax-h3-prism-int8_r2v", "minimax-h3-prism-int8_r2v_2stage"),
        (
            "minimax-h3-singularity-v3-int8_r2v",
            "minimax-h3-singularity-v3-int8_r2v_2stage",
        ),
    ),
)
async def test_minimax_h3_prism_extend_estimate_carries_video_input_without_double_counting(
    base_model: str,
    two_stage_model: str,
) -> None:
    quote = {
        "quote": {
            "project": {
                "costInToken": "1",
                "costInUSD": "0.01",
                "costInSpark": "2",
                "costInSogni": "3",
            }
        }
    }

    class QuoteSocket(FakeSocket):
        async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
            self.get_calls.append((path, params))
            return quote

    client = FakeClient()
    client.socket = QuoteSocket()
    api = ProjectsApi(client)
    base = {
        "tokenType": "spark",
        "width": 1344,
        "height": 768,
        "frames": 141,
        "fps": 24,
        "steps": 8,
        "numberOfMedia": 1,
    }
    await api.estimate_video_cost(
        {
            **base,
            "model": base_model,
            "reference_video": MP4,
            "extend_output": "extended",
            "reference_image_count": 3,
        }
    )
    await api.estimate_video_cost(
        {
            **base,
            "model": two_stage_model,
            "reference_video": MP4,
            "extend_output": "continuation",
            "reference_image_count": 2,
        }
    )
    await api.estimate_video_cost(
        {
            **base,
            "model": base_model,
            "has_video_input": True,
            "reference_image_count": 2,
        }
    )
    # Non-extend R2V quote (no extend_output) must not set hasVideoInput=1.
    await api.estimate_video_cost(
        {
            **base,
            "model": base_model,
            "reference_video": MP4,
            "reference_image_count": 2,
            "reference_video_count": 1,
            "reference_video_duration_seconds": 5,
        }
    )
    sent = [
        (path, {key: value for key, value in (query or {}).items() if value is not None})
        for path, query in client.socket.get_calls
    ]
    base_path = f"/api/v1/job-video/estimate/spark/{base_model}/1344/768/141/24/8/1"
    two_stage_path = f"/api/v1/job-video/estimate/spark/{two_stage_model}/1344/768/141/24/8/1"
    assert sent == [
        (base_path, {"hasVideoInput": 1, "referenceImageCount": 3}),
        (two_stage_path, {"hasVideoInput": 1, "referenceImageCount": 2}),
        (base_path, {"hasVideoInput": 1, "referenceImageCount": 2}),
        (
            base_path,
            {
                "referenceImageCount": 2,
                "referenceVideoCount": 1,
                "referenceVideoDurationSeconds": 5,
            },
        ),
    ]


def test_minimax_h3_forecast_cache_models_and_request_validation() -> None:
    supported = (
        "minimax-h3-fl2va-fp8_t2v",
        "minimax-h3-fl2va-fp8_i2v",
        "minimax-h3-fl2va-fp8_flf2v",
        "minimax-h3-ref2va-fp8_r2v",
        "minimax-h3-ref2va-fp8_r2v_2stage",
        "minimax-h3-ref2va-fp8_v2v_controlnet",
    )
    unsupported = (
        "minimax-h3-fl2va-fp8_t2v_balanced",
        "minimax-h3-fl2va-fp8_t2v_turbo",
        "minimax-h3-fastvideo-int8_t2v_turbo",
        "minimax-h3-prism-int8_r2v",
        "minimax-h3-prism-int8_r2v_2stage",
        "minimax-h3-singularity-v3-int8_r2v",
        "minimax-h3-singularity-v3-int8_r2v_2stage",
        "minimax-h3-fastvideo-omni-int8_r2v_turbo",
        "ltx25-22b-int8_t2v_distilled",
    )
    for model_id in supported:
        assert is_minimax_h3_forecast_cache_model(model_id) is True, model_id
        assert sogni_client.isMinimaxH3ForecastCacheModel(model_id) is True, model_id
    for model_id in unsupported:
        assert is_minimax_h3_forecast_cache_model(model_id) is False, model_id
        assert sogni_client.isMinimaxH3ForecastCacheModel(model_id) is False, model_id

    def h3_options(steps: int = 20) -> dict[str, Any]:
        return {
            "type": "video",
            "width": {"min": 480, "max": 1344, "step": 32, "default": 1344},
            "height": {"min": 480, "max": 1344, "step": 32, "default": 768},
            "steps": {"min": steps, "max": steps, "step": 1, "default": steps},
            "guidance": {"min": 1, "max": 1, "step": 1, "default": 1},
            "fps": {"allowed": [24], "default": 24},
            "sampler": {"allowed": ["res_multistep", "euler"], "default": "res_multistep"},
            "scheduler": {"allowed": ["simple"], "default": "simple"},
        }

    base_params: dict[str, Any] = {
        "type": "video",
        "modelId": "minimax-h3-fl2va-fp8_t2v",
        "positivePrompt": "A red fox walking through snow",
        "width": 1344,
        "height": 768,
        "duration": 6,
        "fps": 24,
        "steps": 20,
        "numberOfMedia": 1,
    }
    omitted = create_job_request_message("fc-1", base_params, h3_options(20))
    assert "forecastCache" not in omitted["keyFrames"][0]

    for mode in ("conservative", "standard", "off"):
        msg = create_job_request_message(
            f"fc-{mode}",
            {**base_params, "forecastCache": mode},
            h3_options(20),
        )
        assert msg["keyFrames"][0]["forecastCache"] == mode

    # ControlNet (40-step) also supports conservative and standard presets.
    control_msg = create_job_request_message(
        "fc-control",
        {
            **base_params,
            "modelId": "minimax-h3-ref2va-fp8_v2v_controlnet",
            "steps": 40,
            "referenceVideo": MP4,
            "controlNet": {"name": "depth"},
            "forecastCache": "standard",
        },
        h3_options(40),
    )
    assert control_msg["keyFrames"][0]["forecastCache"] == "standard"

    # Explicit 'off' is accepted on every model, including Balanced, Prism V2, and Singularity V3.
    for model_id, extra in (
        ("minimax-h3-fl2va-fp8_t2v_balanced", {"steps": 8}),
        (
            "minimax-h3-prism-int8_r2v",
            {"steps": 8, "referenceImage": PNG, "disableNSFWFilter": True},
        ),
        (
            "minimax-h3-prism-int8_r2v_2stage",
            {"steps": 8, "referenceImage": PNG, "disableNSFWFilter": True},
        ),
        (
            "minimax-h3-singularity-v3-int8_r2v",
            {"steps": 8, "referenceImage": PNG, "disableNSFWFilter": True},
        ),
        (
            "minimax-h3-singularity-v3-int8_r2v_2stage",
            {"steps": 8, "referenceImage": PNG, "disableNSFWFilter": True},
        ),
    ):
        off_msg = create_job_request_message(
            f"fc-off-{model_id}",
            {**base_params, "modelId": model_id, **extra, "forecastCache": "off"},
            h3_options(extra["steps"]),
        )
        assert off_msg["keyFrames"][0]["forecastCache"] == "off"

        for rejected_mode in ("conservative", "standard"):
            with pytest.raises(
                ApiError,
                match=(
                    f"forecastCache '{rejected_mode}' is only supported on MiniMax H3 Standard "
                    r"\(20-step\) and MiniMax H3 Control \(40-step\) models"
                ),
            ):
                create_job_request_message(
                    f"fc-bad-{model_id}-{rejected_mode}",
                    {**base_params, "modelId": model_id, **extra, "forecastCache": rejected_mode},
                    h3_options(extra["steps"]),
                )

    for bad_value in ("medium", "", True, 1):
        with pytest.raises(
            ApiError,
            match="forecastCache must be 'off', 'conservative', or 'standard'",
        ):
            create_job_request_message(
                "fc-invalid",
                {**base_params, "forecastCache": bad_value},
                h3_options(20),
            )


@pytest.mark.asyncio
async def test_minimax_h3_forecast_cache_estimate_and_model_options() -> None:
    quote = {
        "quote": {
            "project": {
                "costInToken": "1",
                "costInUSD": "0.01",
                "costInSpark": "2",
                "costInSogni": "3",
            }
        }
    }

    class QuoteSocket(FakeSocket):
        async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
            self.get_calls.append((path, params))
            return quote

    client = FakeClient()
    client.socket = QuoteSocket()
    api = ProjectsApi(client)
    base_estimate: dict[str, Any] = {
        "tokenType": "spark",
        "model": "minimax-h3-fl2va-fp8_t2v",
        "width": 1344,
        "height": 768,
        "duration": 6,
        "fps": 24,
        "steps": 20,
        "numberOfMedia": 1,
    }

    await api.estimate_video_cost(base_estimate)
    assert "forecastCache" not in (client.socket.get_calls[-1][1] or {})

    await api.estimate_video_cost({**base_estimate, "forecast_cache": "conservative"})
    assert (client.socket.get_calls[-1][1] or {}).get("forecastCache") == "conservative"

    await api.estimate_video_cost({**base_estimate, "forecastCache": "standard"})
    assert (client.socket.get_calls[-1][1] or {}).get("forecastCache") == "standard"

    await api.estimate_video_cost({**base_estimate, "forecastCache": "off"})
    assert (client.socket.get_calls[-1][1] or {}).get("forecastCache") == "off"

    calls_before = len(client.socket.get_calls)
    for model_id, steps in (
        ("minimax-h3-fl2va-fp8_t2v_turbo", 4),
        ("minimax-h3-prism-int8_r2v", 8),
        ("minimax-h3-prism-int8_r2v_2stage", 8),
        ("minimax-h3-singularity-v3-int8_r2v", 8),
        ("minimax-h3-singularity-v3-int8_r2v_2stage", 8),
    ):
        with pytest.raises(ApiError, match="only supported on MiniMax H3 Standard"):
            await api.estimate_video_cost(
                {**base_estimate, "model": model_id, "steps": steps, "forecastCache": "standard"}
            )
    with pytest.raises(
        ApiError, match="forecastCache must be 'off', 'conservative', or 'standard'"
    ):
        await api.estimate_video_cost({**base_estimate, "forecastCache": "medium"})
    assert len(client.socket.get_calls) == calls_before

    # get_model_options forwards optional forecastCache tier metadata unchanged.
    forecast_cache_meta = {
        "allowed": ["off", "conservative", "standard"],
        "default": "off",
        "presets": {
            "off": {"costMultiplier": 1},
            "conservative": {
                "costMultiplier": 0.88,
                "reuseThreshold": 0.12,
                "speedBoost": "~10-15% faster",
            },
            "standard": {
                "costMultiplier": 0.75,
                "reuseThreshold": 0.2,
                "speedBoost": "~20-35% faster",
            },
        },
    }
    api.get_supported_models = AsyncMock(
        return_value=[
            {"id": "minimax-h3-fl2va-fp8_t2v", "tier": "h3-standard"},
            {"id": "minimax-h3-fl2va-fp8_t2v_turbo", "tier": "h3-turbo"},
        ]
    )
    api._get_model_tiers = AsyncMock(
        return_value={
            "h3-standard": {
                "type": "video",
                "width": {"min": 480, "max": 1344, "step": 32, "default": 1344},
                "height": {"min": 480, "max": 1344, "step": 32, "default": 768},
                "steps": {"min": 20, "max": 20, "default": 20},
                "comfySampler": {"allowed": ["res_multistep"], "default": "res_multistep"},
                "comfyScheduler": {"allowed": ["simple"], "default": "simple"},
                "forecastCache": forecast_cache_meta,
            },
            "h3-turbo": {
                "type": "video",
                "width": {"min": 480, "max": 1344, "step": 32, "default": 1344},
                "height": {"min": 480, "max": 1344, "step": 32, "default": 768},
                "steps": {"min": 4, "max": 4, "default": 4},
                "comfySampler": {"allowed": ["euler"], "default": "euler"},
                "comfyScheduler": {"allowed": ["simple"], "default": "simple"},
            },
        }
    )
    standard_options = await api.get_model_options("minimax-h3-fl2va-fp8_t2v")
    assert standard_options["forecastCache"] == forecast_cache_meta
    turbo_options = await api.get_model_options("minimax-h3-fl2va-fp8_t2v_turbo")
    assert "forecastCache" not in turbo_options

    # ProjectsApi.create normalizes snake_case forecast_cache onto the wire keyFrame.
    _client, keyframe = await _create_keyframe_project(
        [],
        type="video",
        model_id="minimax-h3-fl2va-fp8_t2v",
        positive_prompt="A red fox walking through snow",
        number_of_media=1,
        frames=141,
        width=1344,
        height=768,
        steps=20,
        forecast_cache="conservative",
    )
    assert keyframe["forecastCache"] == "conservative"


def test_cost_estimates_carry_live_benchmark_seconds_only_when_the_server_has_samples() -> None:
    quote = {
        "quote": {
            "project": {
                "costInToken": "1",
                "costInUSD": "2",
                "costInSpark": "3",
                "costInSogni": "4",
            }
        }
    }
    assert ProjectsApi._cost(quote) == {
        "token": "1",
        "usd": "2",
        "spark": "3",
        "sogni": "4",
    }

    benchmarked = ProjectsApi._cost(
        {
            **quote,
            "benchmark": {
                "estimatedRenderTimeSec": 91.5,
                "medianRenderTimeSec": 88,
                "sampleCount": 42,
                "confidence": 0.8,
                "estimatedWaitTimeSec": 30,
                "estimatedTotalTimeSec": 121.5,
            },
        }
    )
    assert benchmarked["estimatedRenderSeconds"] == 91.5
    assert benchmarked["estimatedTotalSeconds"] == 121.5

    # A render-time-only benchmark omits the total rather than guessing one.
    render_only = ProjectsApi._cost({**quote, "benchmark": {"estimatedRenderTimeSec": 10}})
    assert render_only["estimatedRenderSeconds"] == 10
    assert "estimatedTotalSeconds" not in render_only


async def test_labelled_sensitive_media_is_delivered_while_withheld_media_is_not() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project(
        {"type": "image", "modelId": "flux1-schnell-fp8", "numberOfMedia": 2},
        api,
    )
    api._projects.append(project)

    # Filter OFF: the signal fired but the media was delivered and merely labelled.
    await api._apply_job_result(
        {
            "jobID": project.id,
            "imgID": "JOB-LABELLED",
            "resultUrl": "https://cdn.example/labelled.png",
            "nsfwDetected": True,
            "nsfwSources": ["image"],
        }
    )
    labelled = project.job("JOB-LABELLED")
    assert labelled is not None
    # isNSFW keeps its historical meaning so upgrading changes nothing.
    assert labelled.is_nsfw is False
    assert labelled.nsfw_detected is True
    assert labelled.nsfw_sources == ["image"]
    assert labelled.is_withheld is False
    assert labelled.has_result_media is True
    assert labelled.result_url == "https://cdn.example/labelled.png"

    # Filter ON: the server withheld the media and there is nothing to fetch.
    await api._apply_job_result(
        {
            "jobID": project.id,
            "imgID": "JOB-WITHHELD",
            "triggeredNSFWFilter": True,
        }
    )
    withheld = project.job("JOB-WITHHELD")
    assert withheld is not None
    assert withheld.is_nsfw is True
    assert withheld.nsfw_detected is False
    assert withheld.is_withheld is True
    assert withheld.has_result_media is False
    assert withheld.result_url is None
    with pytest.raises(RuntimeError, match="did not pass NSFW filter"):
        await withheld.enhance("light")


def sam3_params(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "type": "image",
        "modelId": "sam3_image_segment_bf16",
        "positivePrompt": "",
        "numberOfMedia": 4,
        "numberOfPreviews": 5,
        "outputFormat": "jpg",
        "startingImage": True,
        "sam3Prompt": {"points": [{"x": 0.42, "y": 0.61, "label": "positive"}]},
    }
    params.update(overrides)
    return params


def pixal3d_params(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "type": "image",
        "modelId": "pixal3d_int8_i23d",
        "positivePrompt": "the red ceramic teapot",
        "numberOfMedia": 1,
        "startingImage": True,
    }
    params.update(overrides)
    return params


def test_sam3_segmentation_pins_its_single_mask_request_shape() -> None:
    message = create_job_request_message("sam3-wire", sam3_params(), model_options("image"))

    # One source image produces exactly one lossless mask PNG, whatever the
    # caller asked for.
    assert message["numberOfImages"] == 1
    assert message["previews"] == 0
    assert message["outputFormat"] == "png"
    keyframe = message["keyFrames"][0]
    assert keyframe["hasStartingImage"] is True
    assert keyframe["sam3Prompt"] == {
        "points": [{"x": 0.42, "y": 0.61, "label": "positive"}],
        "boxes": [],
        "threshold": 0.5,
        "multimask": True,
        # An omitted applyMask must serialize as an explicit false, not absence.
        "applyMask": False,
    }
    # An omitted cap stays off the wire entirely rather than being defaulted.
    assert "maxInstances" not in keyframe["sam3Prompt"]


def test_sam3_prompt_accepts_apply_mask_and_max_instances() -> None:
    """The JS SDK's root-level key gate rejected both names in 5.32.0 and 5.33.0.

    They were validated and serialized a hundred lines further down, so the
    whole feature was unreachable. This pins the fixed end state.
    """

    cutout = create_job_request_message(
        "sam3-apply-mask",
        sam3_params(sam3Prompt={"text": "the teapot", "applyMask": True}),
        model_options("image"),
    )
    assert cutout["keyFrames"][0]["sam3Prompt"] == {
        "points": [],
        "boxes": [],
        "text": "the teapot",
        "threshold": 0.5,
        "applyMask": True,
    }

    capped = create_job_request_message(
        "sam3-max-instances",
        sam3_params(sam3Prompt={"text": "the teapots", "maxInstances": 4}),
        model_options("image"),
    )
    assert capped["keyFrames"][0]["sam3Prompt"]["maxInstances"] == 4
    assert capped["keyFrames"][0]["sam3Prompt"]["applyMask"] is False

    for max_instances in (0, 17):
        with pytest.raises(
            ValueError, match="sam3Prompt.maxInstances must be an integer from 1 to 16"
        ):
            create_job_request_message(
                "sam3-max-instances-range",
                sam3_params(sam3Prompt={"text": "the teapots", "maxInstances": max_instances}),
                model_options("image"),
            )
    # A boolean is not an integer on the wire even though bool subclasses int.
    with pytest.raises(ValueError, match="sam3Prompt.maxInstances must be an integer from 1 to 16"):
        create_job_request_message(
            "sam3-max-instances-bool",
            sam3_params(sam3Prompt={"text": "the teapots", "maxInstances": True}),
            model_options("image"),
        )
    with pytest.raises(ValueError, match="sam3Prompt.applyMask must be a boolean"):
        create_job_request_message(
            "sam3-apply-mask-type",
            sam3_params(sam3Prompt={"text": "the teapot", "applyMask": "yes"}),
            model_options("image"),
        )


def test_sam3_prompt_still_rejects_a_name_the_contract_has_no_field_for() -> None:
    with pytest.raises(ValueError, match="sam3Prompt contains unsupported fields: bogus"):
        create_job_request_message(
            "sam3-unknown-root-key",
            sam3_params(sam3Prompt={"text": "the teapot", "bogus": 1}),
            model_options("image"),
        )


def test_sam3_negative_box_excludes_one_instance_of_a_text_concept() -> None:
    excluded = create_job_request_message(
        "sam3-negative-box",
        sam3_params(
            sam3Prompt={
                "text": "the teapots",
                "boxes": [{"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "label": "negative"}],
            }
        ),
        model_options("image"),
    )
    assert excluded["keyFrames"][0]["sam3Prompt"]["boxes"] == [
        {"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "label": "negative"}
    ]

    # An absent label leaves every existing caller on its current behavior.
    positive = create_job_request_message(
        "sam3-default-box-label",
        sam3_params(
            sam3Prompt={
                "text": "the teapots",
                "boxes": [{"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4}],
            }
        ),
        model_options("image"),
    )
    assert positive["keyFrames"][0]["sam3Prompt"]["boxes"][0]["label"] == "positive"

    with pytest.raises(ValueError, match="sam3Prompt negative boxes require a text prompt"):
        create_job_request_message(
            "sam3-negative-box-without-text",
            sam3_params(
                sam3Prompt={
                    "points": [{"x": 0.4, "y": 0.4, "label": "positive"}],
                    "boxes": [{"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "label": "negative"}],
                }
            ),
            model_options("image"),
        )


def test_sam3_multimask_is_a_point_only_control() -> None:
    """multimask picks among SAM's whole/part/subpart candidates for one click.

    It never meant anything for a text prompt. The socket drops it silently
    because older SDKs sent it unconditionally, so the SDK boundary is the only
    place that can tell a caller they asked for something meaningless.
    """

    with pytest.raises(ValueError, match="sam3Prompt.multimask requires point prompts"):
        create_job_request_message(
            "sam3-multimask-with-text",
            sam3_params(sam3Prompt={"text": "the teapot", "multimask": True}),
            model_options("image"),
        )
    with pytest.raises(ValueError, match="sam3Prompt.multimask must be a boolean"):
        create_job_request_message(
            "sam3-multimask-type",
            sam3_params(
                sam3Prompt={"points": [{"x": 0.4, "y": 0.4, "label": "positive"}], "multimask": 1}
            ),
            model_options("image"),
        )
    explicit = create_job_request_message(
        "sam3-multimask-off",
        sam3_params(
            sam3Prompt={
                "points": [{"x": 0.4, "y": 0.4, "label": "positive"}],
                "multimask": False,
            }
        ),
        model_options("image"),
    )
    assert explicit["keyFrames"][0]["sam3Prompt"]["multimask"] is False

    declined_for_text = create_job_request_message(
        "sam3-text-with-multimask-off",
        sam3_params(sam3Prompt={"text": "the teapot", "multimask": False}),
        model_options("image"),
    )
    assert "multimask" not in declined_for_text["keyFrames"][0]["sam3Prompt"]


def test_sam3_prompt_validates_points_boxes_text_and_threshold() -> None:
    cases = [
        (
            {"points": [{"x": 0.4, "y": 0.4, "label": "maybe"}]},
            'sam3Prompt.points\\[0\\].label must be "positive" or "negative"',
        ),
        (
            {"points": [{"x": 1.4, "y": 0.4, "label": "positive"}]},
            "sam3Prompt.points\\[0\\].x must be a finite normalized coordinate from 0 to 1",
        ),
        (
            {"points": [{"x": 0.4, "y": 0.4, "label": "positive", "z": 1}]},
            "sam3Prompt.points\\[0\\] contains unsupported fields",
        ),
        ({"points": ["nope"]}, "sam3Prompt.points\\[0\\] must be an object"),
        (
            {"points": [{"x": 0.4, "y": 0.4, "label": "positive"}] * 33},
            "sam3Prompt.points must contain at most 32 entries",
        ),
        (
            {"boxes": [{"x0": 0.5, "y0": 0.2, "x1": 0.3, "y1": 0.4}]},
            "sam3Prompt.boxes\\[0\\] must have x0 < x1 and y0 < y1",
        ),
        (
            {"boxes": [{"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "nope": 1}]},
            "sam3Prompt.boxes\\[0\\] contains unsupported fields",
        ),
        (
            {"boxes": [{"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "label": "sideways"}]},
            'sam3Prompt.boxes\\[0\\].label must be "positive" or "negative"',
        ),
        (
            {"boxes": [{"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4}] * 17},
            "sam3Prompt.boxes must contain at most 16 entries",
        ),
        ({"text": 7}, "sam3Prompt.text must be a string"),
        ({"text": "   "}, "sam3Prompt.text must contain 1 to 240 characters"),
        ({"text": "a" * 241}, "sam3Prompt.text must contain 1 to 240 characters"),
        ({}, "sam3Prompt requires at least one point, box, or text prompt"),
        (
            {"text": "the teapot", "points": [{"x": 0.4, "y": 0.4, "label": "positive"}]},
            "sam3Prompt cannot combine text and point prompts",
        ),
        (
            {
                "points": [{"x": 0.4, "y": 0.4, "label": "positive"}],
                "boxes": [
                    {"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4},
                    {"x0": 0.5, "y0": 0.6, "x1": 0.7, "y1": 0.8},
                ],
            },
            "sam3Prompt supports at most one box when point prompts are present",
        ),
        (
            {"text": "the teapot", "threshold": 1.5},
            "sam3Prompt.threshold must be a finite number from 0 to 1",
        ),
    ]
    for prompt, message in cases:
        with pytest.raises(ValueError, match=message):
            create_job_request_message(
                "sam3-invalid", sam3_params(sam3Prompt=prompt), model_options("image")
            )

    with pytest.raises(ValueError, match="sam3Prompt must be an object"):
        create_job_request_message(
            "sam3-not-an-object", sam3_params(sam3Prompt=["nope"]), model_options("image")
        )
    with pytest.raises(ValueError, match="SAM3 image segmentation requires startingImage"):
        create_job_request_message(
            "sam3-missing-source", sam3_params(startingImage=None), model_options("image")
        )
    with pytest.raises(ValueError, match="SAM3 image segmentation requires sam3Prompt"):
        create_job_request_message(
            "sam3-missing-prompt", sam3_params(sam3Prompt=None), model_options("image")
        )
    with pytest.raises(ValueError, match="sam3Prompt is only supported by sam3_image_segment_bf16"):
        create_job_request_message(
            "sam3-wrong-model",
            sam3_params(modelId="krea2_turbo_fp8_scaled"),
            model_options("image"),
        )


def test_pixal3d_pins_the_glb_output_and_reduce_only_options() -> None:
    message = create_job_request_message("pixal3d-wire", pixal3d_params(), model_options("image"))
    assert message["outputFormat"] == "glb"
    keyframe = message["keyFrames"][0]
    assert keyframe["hasStartingImage"] is True
    assert keyframe["positivePrompt"] == "the red ceramic teapot"

    # Every option may only reduce work: each maximum is the shipped default,
    # so the flat price stays an upper bound.
    reduced = create_job_request_message(
        "pixal3d-options",
        pixal3d_params(
            textureSize=2048,
            meshTargetFaces=60000,
            normalMapSize=1024,
            ambientOcclusionSize=512,
            shapeResolution=1024,
        ),
        model_options("image"),
    )["keyFrames"][0]
    assert reduced["textureSize"] == 2048
    assert reduced["meshTargetFaces"] == 60000
    assert reduced["normalMapSize"] == 1024
    assert reduced["ambientOcclusionSize"] == 512
    assert reduced["shapeResolution"] == 1024

    with pytest.raises(ValueError, match="Pixal3D reconstruction requires startingImage"):
        create_job_request_message(
            "pixal3d-missing-source",
            pixal3d_params(startingImage=None),
            model_options("image"),
        )
    with pytest.raises(ValueError, match="meshTargetFaces must be an integer from 5000 to 700000"):
        create_job_request_message(
            "pixal3d-out-of-range",
            pixal3d_params(meshTargetFaces=700001),
            model_options("image"),
        )
    with pytest.raises(ValueError, match="textureSize is only supported by pixal3d_int8_i23d"):
        create_job_request_message(
            "pixal3d-wrong-model",
            pixal3d_params(modelId="flux1-schnell-fp8", textureSize=2048),
            model_options("image"),
        )


def birefnet_params(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "type": "image",
        "modelId": "birefnet_image_background_removal_fp16",
        # BiRefNet takes no prompt: it finds the salient foreground on its own.
        "positivePrompt": "",
        "numberOfMedia": 4,
        "numberOfPreviews": 5,
        "outputFormat": "jpg",
        "startingImage": True,
    }
    params.update(overrides)
    return params


def test_birefnet_pins_its_single_matte_request_shape() -> None:
    message = create_job_request_message("birefnet-wire", birefnet_params(), model_options("image"))

    # The graph is deterministic and takes no seed, so four copies of one source
    # are four identical mattes at four times the price.
    assert message["numberOfImages"] == 1
    # There is no diffusion to preview.
    assert message["previews"] == 0
    # A soft matte, and a cutout whose alpha IS that matte: jpg would quantize
    # the first and flatten the second away.
    assert message["outputFormat"] == "png"
    keyframe = message["keyFrames"][0]
    assert keyframe["hasStartingImage"] is True
    # Omitting applyMask serializes as an explicit false, not absence: which
    # artifact the job returns is decided by the request, not by whichever
    # worker build picked it up.
    assert keyframe["applyMask"] is False


def test_birefnet_apply_mask_selects_the_cutout_branch() -> None:
    cutout = create_job_request_message(
        "birefnet-apply-mask", birefnet_params(applyMask=True), model_options("image")
    )
    assert cutout["keyFrames"][0]["applyMask"] is True

    explicit = create_job_request_message(
        "birefnet-explicit-false", birefnet_params(applyMask=False), model_options("image")
    )
    assert explicit["keyFrames"][0]["applyMask"] is False

    with pytest.raises(ValueError, match="applyMask must be a boolean"):
        create_job_request_message(
            "birefnet-non-boolean", birefnet_params(applyMask="yes"), model_options("image")
        )
    with pytest.raises(ValueError, match="BiRefNet background removal requires startingImage"):
        create_job_request_message(
            "birefnet-missing-source",
            birefnet_params(startingImage=None),
            model_options("image"),
        )


def test_birefnet_apply_mask_belongs_to_exactly_one_model() -> None:
    """SAM 3 has its own applyMask, nested inside sam3Prompt.

    They are different fields on different models with different graphs, and the
    top-level one must not silently do nothing anywhere else. Each case below is
    otherwise a valid request for its model, so the rejection is the applyMask
    gate rather than some earlier requirement.
    """

    wrong_model_cases = [
        {"modelId": "flux1-schnell-fp8", "positivePrompt": "a teapot"},
        {"modelId": "sam3_image_segment_bf16", "sam3Prompt": {"text": "the teapot"}},
        {"modelId": "pixal3d_int8_i23d", "positivePrompt": "the red ceramic teapot"},
    ]
    for overrides in wrong_model_cases:
        with pytest.raises(
            ValueError,
            match="applyMask is only supported by birefnet_image_background_removal_fp16",
        ):
            create_job_request_message(
                "birefnet-wrong-model",
                birefnet_params(applyMask=True, **overrides),
                model_options("image"),
            )

    # And a SAM 3 request still carries its own nested applyMask untouched.
    sam3 = create_job_request_message(
        "sam3-nested-apply-mask",
        sam3_params(sam3Prompt={"text": "the teapot", "applyMask": True}),
        model_options("image"),
    )
    assert sam3["keyFrames"][0]["sam3Prompt"]["applyMask"] is True
    assert "applyMask" not in sam3["keyFrames"][0]


def test_pixal3d_template_variant_selects_the_reconstruction_graph() -> None:
    """ComfyUI registers one prompt-free BiRefNet Pixal3D graph."""

    unnamed = create_job_request_message(
        "pixal3d-default-variant", pixal3d_params(), model_options("image")
    )
    # An unnamed request must let each worker run its own default graph: a
    # worker resolves only the variants its own manifest declares.
    assert "templateVariant" not in unnamed["keyFrames"][0]

    named = create_job_request_message(
        "pixal3d-variant-i23d-birefnet",
        pixal3d_params(templateVariant="i23d-birefnet"),
        model_options("image"),
    )
    assert named["keyFrames"][0]["templateVariant"] == "i23d-birefnet"

    # The prompt-free graph does not need one.
    birefnet = create_job_request_message(
        "pixal3d-birefnet-no-prompt",
        pixal3d_params(templateVariant="i23d-birefnet", positivePrompt=""),
        model_options("image"),
    )
    assert birefnet["keyFrames"][0]["templateVariant"] == "i23d-birefnet"

    # The retired prompted graph is no longer accepted.
    with pytest.raises(ValueError, match="templateVariant must be one of: i23d-birefnet"):
        create_job_request_message(
            "pixal3d-retired-variant",
            pixal3d_params(templateVariant="i23d", positivePrompt="the subject"),
            model_options("image"),
        )
    # A closed list, not a passthrough.
    with pytest.raises(ValueError, match="templateVariant must be one of: i23d-birefnet"):
        create_job_request_message(
            "pixal3d-unknown-variant",
            pixal3d_params(templateVariant="i23d-experimental"),
            model_options("image"),
        )
    with pytest.raises(ValueError, match="templateVariant is only supported by pixal3d_int8_i23d"):
        create_job_request_message(
            "pixal3d-variant-wrong-model",
            pixal3d_params(modelId="flux1-schnell-fp8", templateVariant="i23d-birefnet"),
            model_options("image"),
        )


def pixal3d_multiview_params(**overrides: Any) -> dict[str, Any]:
    return pixal3d_params(modelId="pixal3d_multiview_int8_i23d", positivePrompt="", **overrides)


def context_flags(message: dict[str, Any]) -> list[bool]:
    keyframe = message["keyFrames"][0]
    return [keyframe[f"hasContextImage{slot}"] for slot in (1, 2, 3, 4)]


def test_pixal3d_multiview_sends_front_and_orbit_views_in_fixed_slots() -> None:
    views = {"leftViewImage": PNG, "backViewImage": PNG, "rightViewImage": PNG}
    full = create_job_request_message(
        "pixal3d-mv-full",
        pixal3d_multiview_params(
            **views, numberOfPreviews=4, meshTargetFaces=200000, shapeResolution=1536, seed=7
        ),
        model_options("image"),
    )
    keyframe = full["keyFrames"][0]
    assert keyframe["modelID"] == "pixal3d_multiview_int8_i23d"
    assert full["outputFormat"] == "glb"
    assert full["previews"] == 0
    assert keyframe["hasStartingImage"] is True
    assert context_flags(full) == [True, True, True, False]
    assert keyframe["meshTargetFaces"] == 200000
    assert keyframe["shapeResolution"] == 1536
    assert "templateVariant" not in keyframe

    front_only = create_job_request_message(
        "pixal3d-mv-front", pixal3d_multiview_params(), model_options("image")
    )
    assert context_flags(front_only) == [False, False, False, False]

    # Any subset keeps each view in its own slot rather than renumbering.
    for view, slot in {"leftViewImage": 1, "backViewImage": 2, "rightViewImage": 3}.items():
        message = create_job_request_message(
            f"pixal3d-mv-{view}", pixal3d_multiview_params(**{view: PNG}), model_options("image")
        )
        assert context_flags(message) == [index == slot for index in (1, 2, 3, 4)], view
    assert context_flags(
        create_job_request_message(
            "pixal3d-mv-left-right",
            pixal3d_multiview_params(leftViewImage=PNG, rightViewImage=True, backViewImage=None),
            model_options("image"),
        )
    ) == [True, False, True, False]


def test_pixal3d_multiview_refuses_invalid_views_before_upload() -> None:
    def build(params: dict[str, Any]) -> dict[str, Any]:
        return create_job_request_message("pixal3d-refusal", params, model_options("image"))

    with pytest.raises(
        ValueError,
        match=r"Pixal3D multi-view reconstruction requires startingImage \(the front view\)",
    ):
        build(pixal3d_multiview_params(startingImage=None, leftViewImage=PNG))
    for bad in (False, b"", ""):
        with pytest.raises(
            ValueError, match="backViewImage must be an image; leave it unset to omit that view"
        ):
            build(pixal3d_multiview_params(backViewImage=bad))
    with pytest.raises(
        ValueError,
        match="pixal3d_multiview_int8_i23d takes its orbit views as leftViewImage, "
        "backViewImage and rightViewImage, not contextImages",
    ):
        build(pixal3d_multiview_params(contextImages=[PNG]))
    with pytest.raises(ValueError, match="templateVariant is only supported by pixal3d_int8_i23d"):
        build(pixal3d_multiview_params(templateVariant="i23d-birefnet"))
    with pytest.raises(ValueError, match="textureSize must be an integer from 1024 to 4096"):
        build(pixal3d_multiview_params(textureSize=8192))

    # The single-view graph would ignore orbit views; refuse them before billing.
    for view in ("leftViewImage", "backViewImage", "rightViewImage"):
        with pytest.raises(
            ValueError,
            match=f"pixal3d_int8_i23d reconstructs from startingImage alone and ignores {view}",
        ):
            build(pixal3d_params(**{view: PNG}))
        with pytest.raises(
            ValueError, match=f"{view} is only supported by pixal3d_multiview_int8_i23d"
        ):
            build(pixal3d_params(modelId="krea2_turbo_fp8_scaled", **{view: PNG}))
    with pytest.raises(
        ValueError,
        match="pixal3d_int8_i23d reconstructs from startingImage alone and does not support "
        "contextImages",
    ):
        build(pixal3d_params(contextImages=[PNG]))
    unset = build(pixal3d_params(leftViewImage=None, backViewImage=None, rightViewImage=None))
    assert context_flags(unset) == [False, False, False, False]
    with pytest.raises(
        ValueError,
        match="meshTargetFaces is only supported by pixal3d_int8_i23d and "
        "pixal3d_multiview_int8_i23d",
    ):
        build(pixal3d_params(modelId="krea2_turbo_fp8_scaled", meshTargetFaces=5000))


@pytest.mark.asyncio
async def test_pixal3d_multiview_uploads_each_view_to_its_context_slot() -> None:
    client = FakeClient(
        [
            {"data": {"uploadUrl": "https://upload.example/front"}},
            {"data": {"uploadUrl": "https://upload.example/back"}},
            {"data": {"uploadUrl": "https://upload.example/right"}},
        ]
    )
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("image"))

    project = await api.create(
        type="image",
        model_id="pixal3d_multiview_int8_i23d",
        positive_prompt="",
        number_of_media=1,
        starting_image=PNG,
        back_view_image=PNG,
        right_view_image=PNG,
    )

    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    assert request["outputFormat"] == "glb"
    assert context_flags(request) == [False, True, True, False]
    uploads = [call["params"]["type"] for call in client.rest.calls if call["method"] == "GET"]
    assert uploads == ["startingImage", "contextImage2", "contextImage3"]
    assert all(
        call["params"]["jobId"] == project.id
        for call in client.rest.calls
        if call["method"] == "GET"
    )

    # A refused single-view request uploads nothing and sends nothing.
    refused_client = FakeClient()
    refused = ProjectsApi(refused_client)
    refused.get_model_options = AsyncMock(return_value=model_options("image"))
    with pytest.raises(ValueError, match="ignores leftViewImage"):
        await refused.create(
            type="image",
            model_id="pixal3d_int8_i23d",
            positive_prompt="",
            number_of_media=1,
            starting_image=PNG,
            left_view_image=PNG,
        )
    assert refused_client.rest.calls == []
    assert refused_client.socket.sent == []


def test_world_generation_receipt_binds_its_stage_model_and_hashes() -> None:
    source = "a" * 64
    selection = "b" * 64
    target = create_job_request_message(
        "world-target-still",
        {
            "type": "image",
            "modelId": "krea2_identity_edit_sogni_v0_3_alpha",
            "positivePrompt": "swap the sky",
            "numberOfMedia": 1,
            "appSource": "sogni-world",
            "worldGenerationReceipt": {
                "stage": "target_still",
                "sourceImageSha256": source.upper(),
                "selectionHash": selection,
            },
        },
        model_options("image"),
    )
    assert target["keyFrames"][0]["worldGenerationReceipt"] == {
        "stage": "target_still",
        "sourceImageSha256": source,
        "selectionHash": selection,
    }

    transition = create_job_request_message(
        "world-transition",
        {
            "type": "video",
            "modelId": "minimax-h3-fastvideo-int8_flf2v_turbo",
            "positivePrompt": "walk through the doorway",
            "numberOfMedia": 1,
            "appSource": "sogni-world",
            "referenceImage": True,
            "referenceImageEnd": True,
            "worldGenerationReceipt": {
                "stage": "transition",
                "firstFrameSha256": source,
                "lastFrameSha256": selection,
            },
        },
        model_options("video"),
    )
    assert transition["keyFrames"][0]["worldGenerationReceipt"] == {
        "stage": "transition",
        "firstFrameSha256": source,
        "lastFrameSha256": selection,
    }

    # The serializer carries the receipt for any application and any model: the
    # service, not the SDK, decides which requests are eligible (JS SDK 5.44.1+,
    # scripts/check-generation-receipt-transport.cjs).
    for app_source in (None, "receipt-transport-test"):
        params: dict[str, Any] = {
            "type": "image",
            "modelId": "model-from-service-plan",
            "positivePrompt": "A garden",
            "numberOfMedia": 1,
            "worldGenerationReceipt": {
                "stage": "target_still",
                "sourceImageSha256": source.upper(),
                "selectionHash": selection.upper(),
            },
        }
        if app_source is not None:
            params["appSource"] = app_source
        receipt_request = create_job_request_message(
            "receipt-transport", params, model_options("image")
        )
        assert receipt_request["keyFrames"][0]["worldGenerationReceipt"] == {
            "stage": "target_still",
            "sourceImageSha256": source.lower(),
            "selectionHash": selection.lower(),
        }
    with pytest.raises(
        ApiError, match="worldGenerationReceipt.selectionHash must be a SHA-256 hex digest."
    ):
        create_job_request_message(
            "world-bad-hash",
            {
                "type": "image",
                "modelId": "krea2_identity_edit_sogni_v0_3_alpha",
                "positivePrompt": "swap the sky",
                "numberOfMedia": 1,
                "appSource": "sogni-world",
                "worldGenerationReceipt": {
                    "stage": "target_still",
                    "sourceImageSha256": source,
                    "selectionHash": "nope",
                },
            },
            model_options("image"),
        )
    with pytest.raises(
        ApiError, match="worldGenerationReceipt.stage must be target_still or transition."
    ):
        create_job_request_message(
            "world-bad-stage",
            {
                "type": "image",
                "modelId": "krea2_identity_edit_sogni_v0_3_alpha",
                "positivePrompt": "swap the sky",
                "numberOfMedia": 1,
                "appSource": "sogni-world",
                "worldGenerationReceipt": {"stage": "teleport"},
            },
            model_options("image"),
        )


@pytest.mark.asyncio
async def test_sam3_create_normalizes_the_project_and_surfaces_worker_provenance() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("image"))

    project = await api.create(
        type="image",
        model_id="sam3_image_segment_bf16",
        positive_prompt="",
        number_of_media=4,
        number_of_previews=5,
        output_format="jpg",
        starting_image=True,
        sam3_prompt={"text": "the teapot", "apply_mask": True, "max_instances": 2},
    )

    assert project.params["numberOfMedia"] == 1
    assert project.params["numberOfPreviews"] == 0
    assert project.params["outputFormat"] == "png"
    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    assert request["numberOfImages"] == 1
    assert request["outputFormat"] == "png"
    # Python names normalize to the camelCase wire spellings the socket expects.
    assert request["keyFrames"][0]["sam3Prompt"] == {
        "points": [],
        "boxes": [],
        "text": "the teapot",
        "threshold": 0.5,
        "applyMask": True,
        "maxInstances": 2,
    }

    api._handle_job_state(
        {
            "type": "jobStarted",
            "jobID": project.id,
            "imgID": "mask-result-1",
            "workerName": "receipt-test-worker",
        }
    )
    await api._apply_job_result(
        {
            "jobID": project.id,
            "imgID": "mask-result-1",
            "resultUrl": "https://cdn.example/mask.png",
            "performedStepCount": 1,
            "lastSeed": "42",
            "triggeredNSFWFilter": False,
            "userCanceled": False,
            "sha256": "c" * 64,
            "sourceImageSha256": "A" * 64,
            "samPromptSha256": "d" * 64,
            "maskRleSha256": "b" * 64,
            "maskWidth": 1024,
            "maskHeight": 576,
            "maskBox": [0.1, 0.2, 0.6, 0.7],
            "maskCoverage": 0.25,
            "maskDetectedCount": 3,
            "maskReturnedCount": 1,
            "maskSelections": [
                {"score": 0.9, "box": [0.1, 0.2, 0.6, 0.7], "coverage": 0.25, "included": True},
                {"score": None, "box": None, "coverage": 0.05, "included": False},
                # Malformed entries are dropped rather than surfaced half-valid.
                {"score": 0.4, "coverage": "lots", "included": True},
                "not-a-selection",
            ],
            # Rejected by their own format checks, so they never reach a caller.
            "selectionHash": "too-short",
            "samVersion": "not a version!",
        }
    )

    job = project.job("mask-result-1")
    assert job is not None
    assert job.provenance == {
        "sha256": "c" * 64,
        "sourceImageSha256": "a" * 64,
        "samPromptSha256": "d" * 64,
        "maskRleSha256": "b" * 64,
        "maskWidth": 1024,
        "maskHeight": 576,
        "maskBox": [0.1, 0.2, 0.6, 0.7],
        "maskCoverage": 0.25,
        "maskDetectedCount": 3,
        "maskReturnedCount": 1,
        "maskSelections": [
            {"score": 0.9, "box": [0.1, 0.2, 0.6, 0.7], "coverage": 0.25, "included": True},
            {"score": None, "box": None, "coverage": 0.05, "included": False},
        ],
    }


@pytest.mark.asyncio
async def test_pixal3d_job_downloads_a_gltf_artifact_and_refuses_enhancement() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("image"))
    api.media_download_url = AsyncMock(return_value="https://cdn.example/object.glb")
    api.download_url = AsyncMock(side_effect=AssertionError("Pixal3D must not use /v1/image"))

    project = await api.create(
        type="image",
        model_id="pixal3d_int8_i23d",
        positive_prompt="the red ceramic teapot",
        number_of_media=1,
        starting_image=True,
        # Python names normalize to the camelCase spellings the worker reads.
        texture_size=2048,
        mesh_target_faces=60000,
    )
    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    assert request["outputFormat"] == "glb"
    assert request["keyFrames"][0]["textureSize"] == 2048
    assert request["keyFrames"][0]["meshTargetFaces"] == 60000

    api._handle_job_state({"type": "jobStarted", "jobID": project.id, "imgID": "model-result-1"})
    await api._apply_job_result(
        {
            "jobID": project.id,
            "imgID": "model-result-1",
            "performedStepCount": 56,
            "lastSeed": "42",
            "triggeredNSFWFilter": False,
            "userCanceled": False,
        }
    )

    job = project.job("model-result-1")
    assert job is not None
    assert job.type == "model"
    assert job.result_url == "https://cdn.example/object.glb"
    api.media_download_url.assert_awaited_once_with(
        {
            "jobId": project.id,
            "id": "model-result-1",
            "type": "complete",
            "contentType": "model/gltf-binary",
        }
    )
    # A Pixal3D project's params say type 'image', so the params check alone
    # would have let a GLB job be sent for image enhancement.
    with pytest.raises(RuntimeError, match="Enhancement is only available for images"):
        await job.enhance("subtle")


@pytest.mark.asyncio
async def test_model_artifact_predicate_survives_a_catalog_that_says_image() -> None:
    api = ProjectsApi(FakeClient())
    assert api.is_model_artifact_model_id("pixal3d_int8_i23d") is True
    assert api.is_model_artifact_model_id("flux1-schnell-fp8") is False
    # The live /models/list route regressed to media 'image' for Pixal3D, which
    # routed every GLB to the image download endpoint. The pixal3d_ prefix is a
    # positive override precisely so that cannot happen: the prefix is
    # structural, and the image endpoint cannot serve a binary glTF.
    api._supported_models = [
        {"id": "future_i23d", "media": "model"},
        {"id": "pixal3d_int8_i23d", "media": "image"},
    ]
    assert api.is_model_artifact_model_id("pixal3d_int8_i23d") is True
    # The catalog stays authoritative for ids the SDK has no prefix knowledge of.
    assert api.is_model_artifact_model_id("future_i23d") is True
    assert api.is_model_artifact_model_id("flux1-schnell-fp8") is False


def _pixal3d_params(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "type": "image",
        "modelId": "pixal3d_int8_i23d",
        "positivePrompt": "the red ceramic teapot",
        "numberOfMedia": 1,
        "startingImage": True,
        "steps": 56,
    }
    params.update(overrides)
    return params


def test_pixal3d_never_requests_image_previews() -> None:
    # A 3D reconstruction has no intermediate images to preview.
    message = create_job_request_message(
        "pixal3d-previews", _pixal3d_params(numberOfPreviews=6), model_options("image")
    )
    assert message["previews"] == 0


@pytest.mark.asyncio
async def test_pixal3d_create_pins_previews_in_params_and_on_the_wire() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("image"))

    project = await api.create(_pixal3d_params(numberOfPreviews=6))

    assert project.params["numberOfPreviews"] == 0
    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    assert request["previews"] == 0


@pytest.mark.asyncio
async def test_pixal3d_job_found_only_by_rest_sync_still_gets_a_result_url() -> None:
    # Parity with the TS SDK: a job learned about for the first time through the
    # REST snapshot must have its download URL minted. A GLB carries none of the
    # legacy *Url aliases the raw record can inline, so nothing else would.
    client = FakeClient()
    api = ProjectsApi(client)
    api.media_download_url = AsyncMock(return_value="https://cdn.example/rest-synced.glb")
    api.download_url = AsyncMock(
        side_effect=AssertionError("Pixal3D must not use the image endpoint")
    )
    project = Project(_pixal3d_params(), api)
    api._projects.append(project)
    api.get = AsyncMock(
        return_value={
            "status": "completed",
            "imageCount": 1,
            "stepCount": 56,
            "previewCount": 0,
            "completedWorkerJobs": [
                {
                    "imgID": "rest-only-1",
                    "status": "jobCompleted",
                    "performedSteps": 56,
                    "worker": {"name": "pixal3d-test-worker"},
                    "seedUsed": 42,
                    "triggeredNSFWFilter": False,
                }
            ],
        }
    )

    waiting = asyncio.create_task(project.wait_for_completion())
    await project._sync_to_server()

    assert await waiting == ["https://cdn.example/rest-synced.glb"]
    job = project.job("rest-only-1")
    assert job is not None
    assert job.type == "model"
    assert job.result_url == "https://cdn.example/rest-synced.glb"
    api.media_download_url.assert_awaited_once_with(
        {
            "jobId": project.id,
            "id": "rest-only-1",
            "type": "complete",
            "contentType": "model/gltf-binary",
        }
    )


def _tracked_job(api: ProjectsApi, **overrides: Any) -> tuple[Project, Any]:
    project = Project(
        {
            "type": "image",
            "modelId": "flux1-schnell-fp8",
            "positivePrompt": "a glass bird",
            "numberOfMedia": 1,
            "steps": 4,
        },
        api,
    )
    data: dict[str, Any] = {
        "id": "job-1",
        "projectId": project.id,
        "status": "processing",
        "step": 0,
        "stepCount": 4,
    }
    data.update(overrides)
    return project, project._add_job(data)


_REST_COMPLETION = {
    "imgID": "job-1",
    "status": "jobCompleted",
    "performedSteps": 4,
    "worker": {"name": "worker-one"},
    "seedUsed": 7,
    "triggeredNSFWFilter": False,
}


@pytest.mark.asyncio
async def test_rest_sync_emits_completed_once_carrying_the_minted_url() -> None:
    # The URL must be minted into the same delta as the status change. Minting
    # after `_update` emitted `completed` with None, and the follow-up update
    # carried no `status` key so it never emitted again.
    api = ProjectsApi(FakeClient())
    api.download_url = AsyncMock(return_value="https://cdn.example/minted.png")
    _project, job = _tracked_job(api)
    seen: list[Any] = []
    job.on("completed", seen.append)

    await job._sync_with_rest_data(dict(_REST_COMPLETION))

    assert seen == ["https://cdn.example/minted.png"]
    assert job.result_url == "https://cdn.example/minted.png"


@pytest.mark.asyncio
async def test_rest_sync_logs_a_failed_result_url_mint(
    caplog: pytest.LogCaptureFixture,
) -> None:
    api = ProjectsApi(FakeClient())
    api.download_url = AsyncMock(side_effect=RuntimeError("signing service down"))
    _project, job = _tracked_job(api)

    with caplog.at_level("ERROR", logger="sogni_client"):
        await job._sync_with_rest_data(dict(_REST_COMPLETION))

    # The job still settles; the failure is reported rather than swallowed.
    assert job.status == "completed"
    assert job.result_url is None
    assert any("Failed to mint result URL" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_sam3_mask_is_not_enhanceable_and_spends_nothing() -> None:
    # A segmentation job reports type 'image' on an image project, so the media
    # guard alone lets it through: enhance() would download the mask PNG and
    # submit it as the starting image of a paid Flux render.
    client = FakeClient()
    api = ProjectsApi(client)
    api.create = AsyncMock(
        side_effect=AssertionError("a rejected enhancement must not create a project")
    )
    project = Project(
        {
            "type": "image",
            "modelId": "sam3_image_segment_bf16",
            "positivePrompt": "",
            "numberOfMedia": 1,
            "steps": 1,
        },
        api,
    )
    job = project._add_job(
        {
            "id": "mask-result-1",
            "projectId": project.id,
            "status": "completed",
            "step": 1,
            "stepCount": 1,
            "resultUrl": "https://cdn.example/mask.png",
        }
    )
    assert job.type == "image"

    with pytest.raises(RuntimeError, match="Enhancement is not available for segmentation masks"):
        await job.enhance("medium")

    api.create.assert_not_awaited()
    assert client.socket.sent == []


@pytest.mark.asyncio
async def test_birefnet_create_normalizes_the_project_and_refuses_enhancement() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("image"))

    project = await api.create(birefnet_params(applyMask=True))

    # The Project's own params must agree with the request that was sent.
    assert project.params["numberOfMedia"] == 1
    assert project.params["numberOfPreviews"] == 0
    assert project.params["outputFormat"] == "png"
    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    assert request["numberOfImages"] == 1
    assert request["previews"] == 0
    assert request["outputFormat"] == "png"
    assert request["keyFrames"][0]["applyMask"] is True

    api.create = AsyncMock(
        side_effect=AssertionError("a rejected enhancement must not create a project")
    )
    job = project._add_job(
        {
            "id": "birefnet-result-1",
            "projectId": project.id,
            "status": "completed",
            "step": 1,
            "stepCount": 1,
            "resultUrl": "https://cdn.example/cutout.png",
        }
    )
    assert job.type == "image"
    # A matte reports type 'image' on an image project, so the media guard alone
    # lets it through: enhance() would download it and submit it as the starting
    # image of a paid render.
    sent_before = len(client.socket.sent)
    with pytest.raises(RuntimeError, match="Enhancement is not available for segmentation masks"):
        await job.enhance("medium")
    api.create.assert_not_awaited()
    assert len(client.socket.sent) == sent_before


@pytest.mark.asyncio
async def test_create_accepts_an_explicit_control_net_of_none() -> None:
    # The `{}` default only applies when the key is absent, so an explicit None
    # used to raise AttributeError out of create().
    client = FakeClient()
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("image"))

    project = await api.create(
        {
            "type": "image",
            "modelId": "flux1-schnell-fp8",
            "positivePrompt": "a glass bird",
            "numberOfMedia": 1,
            "controlNet": None,
        }
    )

    assert project.params["controlNet"] is None
    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    assert "cnImage" not in request["keyFrames"][0]


def test_video_request_accepts_an_explicit_control_net_of_none() -> None:
    message = create_job_request_message(
        "video-control-net-none",
        {
            "type": "video",
            "modelId": "ltx23-22b-fp8_v2v_distilled",
            "positivePrompt": "a kite over the sea",
            "numberOfMedia": 1,
            "controlNet": None,
            "referenceVideo": True,
            "referenceMask": True,
        },
        model_options("video"),
    )
    assert "hasReferenceMask" not in message["keyFrames"][0]


async def test_estimates_return_daily_fair_use_share_and_quote_the_render_network() -> None:
    quote = {
        "quote": {
            "project": {
                "costInToken": "1",
                "costInUSD": "0.1",
                "costInSpark": "2",
                "costInSogni": "4",
            }
        },
        "dailyFairUse": {"pct": 0.4},
    }

    class QuoteSocket(FakeSocket):
        async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
            self.get_calls.append((path, params))
            return quote

    client = FakeClient()
    client.socket = QuoteSocket()
    api = ProjectsApi(client)
    api._current_network_type = "fast"

    video = await api.estimate_video_cost(
        {
            "tokenType": "spark",
            "model": "minimax-h3-fastvideo-int8_t2v_turbo_2stage",
            "width": 1344,
            "height": 768,
            "duration": 6,
            "fps": 24,
            "steps": 4,
            "numberOfMedia": 1,
            "billingMode": "tokens",
        }
    )
    audio = await api.estimate_audio_cost(
        {
            "tokenType": "spark",
            "model": "ace_step_1.5_turbo",
            "duration": 30,
            "steps": 8,
            "numberOfMedia": 1,
            "network": "relaxed",
        }
    )
    assert video["dailyFairUsePct"] == 0.4 and audio["dailyFairUsePct"] == 0.4
    sent = [
        {key: value for key, value in (query or {}).items() if value is not None}
        for _path, query in client.socket.get_calls
    ]
    assert sent == [{"network": "fast", "billingMode": "tokens"}, {"network": "relaxed"}]

    del quote["dailyFairUse"]
    plain = await api.estimate_audio_cost(
        {
            "tokenType": "spark",
            "model": "ace_step_1.5_turbo",
            "duration": 30,
            "steps": 8,
            "numberOfMedia": 1,
        }
    )
    assert "dailyFairUsePct" not in plain


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
async def test_monthly_capacity_estimate_is_optional(kind: str) -> None:
    client = FakeClient()
    client.socket.get = AsyncMock(
        return_value={
            "quote": {
                "project": {
                    "costInToken": "1",
                    "costInUSD": "0.1",
                    "costInSpark": "2",
                    "costInSogni": "4",
                }
            },
            "monthlyFairUse": {"pct": 0.15},
        }
    )
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=model_options("image"))
    params = {
        "tokenType": "spark",
        "model": "test-model",
        "imageCount": 1,
        "stepCount": 8,
        "previewCount": 0,
        "width": 1024,
        "height": 1024,
        "duration": 6,
        "fps": 24,
        "steps": 8,
        "numberOfMedia": 1,
    }
    estimate = {
        "image": api.estimate_cost,
        "video": api.estimate_video_cost,
        "audio": api.estimate_audio_cost,
    }[kind]
    result = await estimate({**params, "include_monthly_fair_use": True})
    assert result["monthlyFairUsePct"] == 0.15
    assert client.socket.get.call_args.args[1]["includeMonthlyFairUse"] == "true"
    client.socket.get.return_value = {
        "quote": {
            "project": {
                "costInToken": "1",
                "costInUSD": "0.1",
                "costInSpark": "2",
                "costInSogni": "4",
            }
        }
    }
    for opt_in in [None, False, "true", 1]:
        result = await estimate({**params, "includeMonthlyFairUse": opt_in})
        assert "monthlyFairUsePct" not in result
        assert "includeMonthlyFairUse" not in client.socket.get.call_args.args[1]


@pytest.mark.asyncio
async def test_project_routes_percent_encode_slashes_in_path_segments() -> None:
    client = FakeClient(
        [
            {"data": {"project": {"id": "a/b"}}},
            {"data": {"project": {"id": "a/b", "status": "completed", "finished": True}}},
        ]
    )
    quote_body = {
        "quote": {
            "project": {
                "costInToken": "1",
                "costInUSD": "0.1",
                "costInSpark": "2",
                "costInSogni": "4",
            }
        }
    }
    socket_paths: list[str] = []

    async def fake_socket_get(path: str, _params: dict[str, Any] | None = None) -> Any:
        socket_paths.append(path)
        if "/size-presets/" in path:
            return [{"id": "square", "width": 512, "height": 512}]
        if path.endswith("/models"):
            return {}
        return quote_body

    client.socket.get = fake_socket_get  # type: ignore[method-assign]
    api = ProjectsApi(client)
    api.get_supported_models = AsyncMock(return_value=[])
    api.get_model_options = AsyncMock(return_value=model_options("image"))

    assert await api.get("a/b") == {"id": "a/b"}
    assert (await api.get_status("a/b"))["id"] == "a/b"
    assert [call["path"] for call in client.rest.calls] == [
        "/v1/projects/a%2Fb",
        "/v2/projects/a%2Fb",
    ]

    await api.get_size_presets("fast/tier", "org/model")
    await api.get_available_models("fast/tier")
    await api.estimate_cost(
        token_type="spark/bonus",
        network="fast/tier",
        model="org/model",
        image_count=1,
        step_count=8,
        preview_count=0,
        width=512,
        height=512,
        sampler="euler/a",
    )
    await api.estimate_video_cost(
        token_type="spark/bonus",
        model="org/video-model",
        width=512,
        height=512,
        frames=49,
        fps=24,
        network="fast",
    )
    await api.estimate_audio_cost(
        token_type="spark/bonus",
        model="org/audio-model",
        duration=30,
        steps=8,
        number_of_media=1,
        network="fast",
    )

    assert socket_paths == [
        "/api/v1/size-presets/network/fast%2Ftier/model/org%2Fmodel",
        "/api/v1/status/network/fast%2Ftier/models",
        "/api/v3/job/estimate/spark%2Fbonus/fast%2Ftier/org%2Fmodel/1/8/0/0/0/512/512/0/euler%2Fa/0",
        "/api/v1/job-video/estimate/spark%2Fbonus/org%2Fvideo-model/512/512/49/24",
        "/api/v1/job-audio/estimate/spark%2Fbonus/org%2Faudio-model/30/8/1",
    ]
