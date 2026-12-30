from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from sogni_client.utils import (
    PIXAL3D_IMAGE_TO_3D_MODEL_ID,
    SAM3_IMAGE_SEGMENT_MODEL_ID,
    b64_json_decode,
    b64_json_encode,
    calculate_video_frames,
    camel_to_snake,
    detect_content_type,
    drop_none,
    get_video_workflow_type,
    is_audio_model,
    is_external_video_model,
    is_happyhorse_model,
    is_ltx_model,
    is_model_artifact_model,
    is_seedance25_model,
    is_seedance26_model,
    is_seedance_model,
    is_segmentation_model,
    is_video_model,
    is_wan_model,
    new_id,
    normalize_params,
    parse_sse_chunk,
    read_media,
    requires_starting_image,
    snake_to_camel,
)


def test_base64_json_codec_round_trips_unicode_and_compact_data() -> None:
    payload = {
        "jobID": "ABC",
        "prompt": "a café on 🌙",
        "nested": [1, True, None, {"value": "λ"}],
    }

    encoded = b64_json_encode(payload)

    assert "\n" not in encoded
    assert b64_json_decode(encoded) == payload


@pytest.mark.parametrize("encoded", ["not base64", "e30", "////"])
def test_base64_json_decode_rejects_malformed_payloads(encoded: str) -> None:
    with pytest.raises((ValueError, UnicodeDecodeError, json.JSONDecodeError)):
        b64_json_decode(encoded)


def test_case_conversion_and_param_normalization_accepts_both_styles() -> None:
    assert snake_to_camel("number_of_media") == "numberOfMedia"
    assert camel_to_snake("numberOfMedia") == "number_of_media"
    assert normalize_params(
        {"modelId": "wan-model", "number_of_media": 2},
        positive_prompt="hello",
        number_of_media=3,
    ) == {
        "modelId": "wan-model",
        "numberOfMedia": 3,
        "positivePrompt": "hello",
    }


def test_drop_none_is_recursive_but_preserves_false_zero_and_list_positions() -> None:
    assert drop_none(
        {
            "missing": None,
            "false": False,
            "zero": 0,
            "nested": {"drop": None, "keep": ""},
            "items": [None, {"drop": None, "keep": 1}],
        }
    ) == {
        "false": False,
        "zero": 0,
        "nested": {"keep": ""},
        "items": [None, {"keep": 1}],
    }


def test_new_id_returns_uppercase_uuid_strings() -> None:
    first = new_id()
    second = new_id()

    assert first == first.upper()
    assert len(first) == 36
    assert first != second


@pytest.mark.parametrize(
    ("model", "duration", "fps", "expected"),
    [
        # WAN always generates at 16 fps; the requested output fps only controls
        # interpolation after generation.
        ("wan_v2.2-14b-fp8_t2v", 5, 16, 81),
        ("wan_v2.2-14b-fp8_t2v", 5, 32, 81),
        # LTX generates at the requested fps and snaps to the 1 + n*8 lattice.
        ("ltx23-22b-fp8_t2v_dev", 5, 24, 121),
        ("ltx2-19b-fp8_t2v", 4, 24, 97),
        ("ltx23-22b-fp8_t2v_dev", 1, 25, 25),
        # Partner/external models use the ordinary duration * fps + 1 rule.
        ("seedance-2-0-fast", 5, 24, 121),
        ("happyhorse-1.1-t2v", 3, 24, 73),
        # Python's built-in round() would produce 2 here; JS Math.round() is 3.
        ("seedance-2-0-fast", 0.125, 20, 4),
    ],
)
def test_calculate_video_frames_matches_javascript_sdk(
    model: str, duration: float, fps: float, expected: int
) -> None:
    assert calculate_video_frames(model, duration, fps) == expected


def test_calculate_video_frames_applies_explicit_bounds_after_model_rules() -> None:
    assert calculate_video_frames("ltx23-22b-fp8_t2v_dev", 1, 8, min_frames=17) == 17
    assert calculate_video_frames("wan_v2.2-14b-fp8_t2v", 20, 32, max_frames=161) == 161


def test_seedance25_uncensored_is_seedance25_under_its_own_id() -> None:
    assert is_seedance25_model("seedance-2-5") is True
    assert is_seedance25_model("seedance-2-5-uncensored") is True
    for model_id in ("seedance-2-0", "seedance-2-5-spicy", "seedance2-5-uncensored"):
        assert is_seedance25_model(model_id) is False
    assert get_video_workflow_type("seedance-2-5-uncensored") == get_video_workflow_type(
        "seedance-2-5"
    )
    assert calculate_video_frames("seedance-2-5-uncensored", 30, 24) == 721


def test_seedance26_family_is_its_own_seedance_generation() -> None:
    for model_id in (
        "seedance-2-6",
        "seedance-2-6-uncensored",
        "seedance-2-6-flash",
        "seedance-2-6-flash-uncensored",
    ):
        assert is_seedance_model(model_id) is True
        assert is_seedance26_model(model_id) is True
        # Never classified as 2.5: 2.6 has no 480p tier or draft mode.
        assert is_seedance25_model(model_id) is False
        assert is_video_model(model_id) is True
        assert is_external_video_model(model_id) is True
        assert get_video_workflow_type(model_id) == get_video_workflow_type("seedance-2-5")
        assert calculate_video_frames(model_id, 30, 24) == 721
        assert calculate_video_frames(model_id, 10, 24) == 241
    for near_miss in ("seedance2-6", "seedance-2-6-ultra", "seedance-2-6-spicy"):
        assert is_seedance_model(near_miss) is False
        assert is_seedance26_model(near_miss) is False
        assert is_video_model(near_miss) is False
    assert is_seedance26_model("seedance-2-5") is False


def test_seedance_mini_uncensored_is_mini_under_its_own_id() -> None:
    assert is_seedance_model("seedance-2-0-mini-uncensored") is True
    assert is_seedance25_model("seedance-2-0-mini-uncensored") is False
    assert get_video_workflow_type("seedance-2-0-mini-uncensored") == get_video_workflow_type(
        "seedance-2-0-mini"
    )
    assert calculate_video_frames("seedance-2-0-mini-uncensored", 15, 24) == 361


def test_video_workflow_detection_rejects_family_invalid_suffixes() -> None:
    assert get_video_workflow_type("wan_v2.2-14b-fp8_v2v") is None
    assert get_video_workflow_type("seedance-2-0_a2v") is None


@pytest.mark.parametrize(
    ("model", "wan", "ltx", "seedance", "happyhorse", "video", "external", "audio"),
    [
        ("wan_v2.2-14b-fp8_i2v", True, False, False, False, True, False, False),
        ("ltx23-22b-fp8_t2v_dev", False, True, False, False, True, False, False),
        ("seedance-2-0-mini", False, False, True, False, True, True, False),
        ("seedance-2-5-uncensored", False, False, True, False, True, True, False),
        # Explicit-id registry: near-miss ids, including the old pre-rename
        # seedance-2-5-spicy id, are not Seedance 2.5 Uncensored.
        ("seedance2-5-uncensored", False, False, False, False, False, False, False),
        ("seedance-2-5-uncensored-v2", False, False, False, False, False, False, False),
        ("seedance-2-5-spicy", False, False, False, False, False, False, False),
        ("seedance-2-0-mini-uncensored", False, False, True, False, True, True, False),
        # Explicit-id registry: near-miss ids are not Seedance 2.0 Mini Uncensored.
        ("seedance2-mini-uncensored", False, False, False, False, False, False, False),
        ("seedance-2-0-mini-uncensored-v2", False, False, False, False, False, False, False),
        ("seedance-2-0-uncensored", False, False, False, False, False, False, False),
        ("happyhorse-1.1-r2v", False, False, False, True, True, True, False),
        ("ace_step_1.5_xl_turbo", False, False, False, False, False, False, True),
        (
            "qwen3_tts_1.7b_voice_clone_bf16",
            False,
            False,
            False,
            False,
            False,
            False,
            True,
        ),
        ("flux1-schnell-fp8", False, False, False, False, False, False, False),
    ],
)
def test_model_family_predicates(
    model: str,
    wan: bool,
    ltx: bool,
    seedance: bool,
    happyhorse: bool,
    video: bool,
    external: bool,
    audio: bool,
) -> None:
    assert is_wan_model(model) is wan
    assert is_ltx_model(model) is ltx
    assert is_seedance_model(model) is seedance
    assert is_happyhorse_model(model) is happyhorse
    assert is_video_model(model) is video
    assert is_external_video_model(model) is external
    assert is_audio_model(model) is audio


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("wan_v2.2-14b-fp8_i2v", "i2v"),
        ("wan_v2.2-14b-fp8_animate-move_lightx2v", "animate-move"),
        ("ltx23-22b-fp8_v2v_dev", "v2v"),
        ("happyhorse-1.1-r2v", "r2v"),
        ("happyhorse-1.1-t2v", "t2v"),
        ("flux1-schnell-fp8", None),
    ],
)
def test_get_video_workflow_type(model: str, expected: str | None) -> None:
    assert get_video_workflow_type(model) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"\xff\xd8\xffmore", "image/jpeg"),
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"GIF89a", "image/gif"),
        (b"RIFF\x00\x00\x00\x00WEBP", "image/webp"),
        (b"RIFF\x00\x00\x00\x00WAVE", "audio/wav"),
        (b"ID3music", "audio/mpeg"),
        (b"\x00\x00\x00\x18ftypM4A ", "audio/mp4"),
        (b"\x00\x00\x00\x18ftypqt  ", "video/quicktime"),
        (b"\x00\x00\x00\x18ftypisom", "video/mp4"),
        (b"fLaC\x00\x00\x00\x22", "audio/flac"),
    ],
)
def test_detect_content_type_by_signature(raw: bytes, expected: str) -> None:
    assert detect_content_type(raw) == expected


@pytest.mark.parametrize(
    ("raw", "slot", "expected"),
    [
        (b"OggS\x00\x02", "audio", "audio/ogg"),
        (b"OggS\x00\x02", None, "audio/ogg"),
        (b"OggS\x00\x02", "video", "video/ogg"),
        (b"\x1a\x45\xdf\xa3\x9f\x42", "audio", "audio/webm"),
        (b"\x1a\x45\xdf\xa3\x9f\x42", "video", "video/webm"),
        (b"\x1a\x45\xdf\xa3\x9f\x42", None, "video/webm"),
    ],
)
def test_detect_content_type_declares_ogg_and_webm_by_slot(
    raw: bytes, slot: str | None, expected: str
) -> None:
    assert detect_content_type(raw, slot) == expected


def test_detect_content_type_and_read_media_support_paths_and_binary_files(tmp_path) -> None:
    image = tmp_path / "input.webp"
    image.write_bytes(b"RIFF\x00\x00\x00\x00WEBP")

    assert detect_content_type(image) == "image/webp"
    assert read_media(image) == image.read_bytes()
    assert read_media(BytesIO(b"file object")) == b"file object"


def test_read_media_rejects_unsupported_values() -> None:
    with pytest.raises(TypeError, match="bytes, a path, or a binary file object"):
        read_media(object())


def test_parse_sse_chunk_handles_crlf_comments_multiline_json_and_text() -> None:
    chunk = (
        ": keep-alive\r\n"
        "id: 41\r\n"
        "event: workflow_event\r\n"
        'data: {"status":"running",\r\n'
        'data: "step":"image"}\r\n'
        "\r\n"
        "event:\n"
        "data: not-json\n"
        "\n"
    )

    assert parse_sse_chunk(chunk) == [
        {
            "id": "41",
            "event": "workflow_event",
            "data": {"status": "running", "step": "image"},
            "raw": (
                ": keep-alive\r\nid: 41\r\nevent: workflow_event\r\n"
                'data: {"status":"running",\r\ndata: "step":"image"}'
            ),
        },
        {"event": "message", "data": "not-json", "raw": "event:\ndata: not-json"},
    ]


def test_parse_sse_chunk_preserves_empty_data_and_ignores_unknown_fields() -> None:
    assert parse_sse_chunk("retry: 1000\ndata:\n\n") == [
        {"event": "message", "data": "", "raw": "retry: 1000\ndata:"}
    ]


def test_capability_predicates_describe_the_3d_and_segmentation_models() -> None:
    """The four consuming surfaces must be able to ask the SDK what a model does.

    Hardcoding ``pixal3d_int8_i23d`` and ``sam3_image_segment_bf16`` in
    sogni-api, sogni-chat, sogni-web and the creative-agent skill is four places
    to miss a rename.
    """

    assert PIXAL3D_IMAGE_TO_3D_MODEL_ID == "pixal3d_int8_i23d"
    assert SAM3_IMAGE_SEGMENT_MODEL_ID == "sam3_image_segment_bf16"

    assert is_model_artifact_model(PIXAL3D_IMAGE_TO_3D_MODEL_ID) is True
    assert is_model_artifact_model(SAM3_IMAGE_SEGMENT_MODEL_ID) is False
    assert is_segmentation_model(SAM3_IMAGE_SEGMENT_MODEL_ID) is True
    assert is_segmentation_model(PIXAL3D_IMAGE_TO_3D_MODEL_ID) is False

    # Both transform a source image, so neither can run from a prompt alone.
    assert requires_starting_image(PIXAL3D_IMAGE_TO_3D_MODEL_ID) is True
    assert requires_starting_image(SAM3_IMAGE_SEGMENT_MODEL_ID) is True
    assert requires_starting_image("z_image_turbo_bf16") is False

    # Segmentation is not a generated image and must not be classified as one.
    assert is_video_model(SAM3_IMAGE_SEGMENT_MODEL_ID) is False
    assert is_audio_model(SAM3_IMAGE_SEGMENT_MODEL_ID) is False


def test_pixal3d_multiview_capability_helpers() -> None:
    import sogni_client

    multiview = sogni_client.PIXAL3D_MULTIVIEW_IMAGE_TO_3D_MODEL_ID
    assert multiview == "pixal3d_multiview_int8_i23d"
    # Left, back and right are the worker's contextImage1/2/3 asset keys.
    assert sogni_client.PIXAL3D_ORBIT_VIEW_SLOTS == {
        "leftViewImage": 1,
        "backViewImage": 2,
        "rightViewImage": 3,
    }
    for model_id in (PIXAL3D_IMAGE_TO_3D_MODEL_ID, multiview):
        assert sogni_client.is_pixal3d_model(model_id) is True
        assert is_model_artifact_model(model_id) is True
        assert requires_starting_image(model_id) is True
        assert is_segmentation_model(model_id) is False
        assert is_video_model(model_id) is False
    assert sogni_client.is_pixal3d_multiview_model(multiview) is True
    assert sogni_client.is_pixal3d_multiview_model(PIXAL3D_IMAGE_TO_3D_MODEL_ID) is False
    assert sogni_client.is_pixal3d_model(SAM3_IMAGE_SEGMENT_MODEL_ID) is False
    assert sogni_client.get_pixal3d_orbit_view_slots(
        {"rightViewImage": True, "leftViewImage": None}
    ) == [("rightViewImage", 3, True)]
    assert sogni_client.isPixal3dModel is sogni_client.is_pixal3d_model
    assert sogni_client.isPixal3dMultiViewModel is sogni_client.is_pixal3d_multiview_model
    assert sogni_client.getPixal3dOrbitViewSlots is sogni_client.get_pixal3d_orbit_view_slots


def test_capability_surface_is_exported_from_the_package_root() -> None:
    import sogni_client

    for name in (
        "PIXAL3D_IMAGE_TO_3D_MODEL_ID",
        "PIXAL3D_MULTIVIEW_IMAGE_TO_3D_MODEL_ID",
        "PIXAL3D_ORBIT_VIEW_SLOTS",
        "SAM3_IMAGE_SEGMENT_MODEL_ID",
        "is_model_artifact_model",
        "is_pixal3d_model",
        "is_pixal3d_multiview_model",
        "get_pixal3d_orbit_view_slots",
        "isPixal3dModel",
        "isPixal3dMultiViewModel",
        "getPixal3dOrbitViewSlots",
        "is_segmentation_model",
        "requires_starting_image",
        "is_video_model",
        "is_audio_model",
        "isModelArtifactModel",
        "isSegmentationModel",
        "requiresStartingImage",
        "isVideoModel",
        "isAudioModel",
        "MINIMAX_H3_MAX_KEYFRAMES",
        "ForecastCacheMode",
        "is_minimax_h3_forecast_cache_model",
        "isMinimaxH3ForecastCacheModel",
        "is_minimax_h3_keyframe_model",
        "isMinimaxH3KeyframeModel",
    ):
        assert name in sogni_client.__all__, f"{name} is not exported from the package root"
        assert getattr(sogni_client, name) is not None

    # Pin the invariant, not the literal: `__version__` and pyproject must agree,
    # because .github/workflows/publish.yml verifies the tag against the packaged
    # version and a mismatch fails the PyPI release. Asserting a hard-coded
    # number here instead would break on every routine bump.
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert sogni_client.__version__ == pyproject["project"]["version"]
