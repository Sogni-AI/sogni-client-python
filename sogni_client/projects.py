"""Generation projects and jobs."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import json
import logging
import math
import re
import time
import weakref
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict
from urllib.parse import quote

from . import ming_layers
from .assets import ReusableUploads
from .attribution import workload_attribution_to_wire_fields
from .auth import ACCOUNT_CHANGED_MESSAGE, RequestSessionError, request_session_ended
from .errors import (
    MEDIA_ENCRYPTION_ERROR_CODES,
    MODEL_CONSENT_REQUIRED_ERROR_CODE,
    ApiError,
    MediaEncryptionError,
    ProjectError,
)
from .events import DataEntity, EventEmitter
from .ming_layers import MING_LAYER_MODEL_ID, MingLayerPlanRequest, MingLayerSet
from .minimax_h3_control import (
    control_uploads,
    is_minimax_h3_control_model,
    validate_minimax_h3_control,
)
from .pay_as_you_go import (
    PAY_AS_YOU_GO_REFUSALS_CLEARING_OFFER,
    normalize_pay_as_you_go_offer,
    normalize_pay_as_you_go_switch_result,
)
from .personal_loras import PersonalLoras
from .queue_state import normalize_job_waiting_reasons, normalize_waiting_reason
from .recovery import (
    PROJECT_LOST_ERROR,
    decode_client_request_data,
    is_llm_recovered_project,
    is_recovered_job_finished,
    project_params_from_recovered_project,
)
from .seed_speech import SeedSpeech
from .transport import ApiClient, WebSocketClient
from .utils import (
    BIREFNET_BACKGROUND_REMOVAL_MODEL_ID,
    KANDINSKY_IMAGESR2_DEFAULT_VARIANT,
    KANDINSKY_IMAGESR2_MAX_TILES,
    KANDINSKY_IMAGESR2_MIN_SOURCE_EDGE,
    KANDINSKY_IMAGESR2_MODEL_ID,
    KANDINSKY_IMAGESR2_VARIANTS,
    MING_IMAGE_DESIGN_MODEL_ID,
    MING_IMAGE_DESIGN_RECIPE,
    MINIMAX_H3_BASE_FRAMES,
    MINIMAX_H3_DIMENSION_STEP,
    MINIMAX_H3_FRAME_STEP,
    MINIMAX_H3_MAX_DIMENSION,
    MINIMAX_H3_MAX_DURATION,
    MINIMAX_H3_MAX_FRAMES,
    MINIMAX_H3_MAX_KEYFRAMES,
    MINIMAX_H3_MAX_PIXELS,
    MINIMAX_H3_MIN_DURATION,
    MINIMAX_H3_MIN_FRAMES,
    MOSS_IMAGE_STEPPE_2X_MODEL_ID,
    MOSS_IMAGE_STEPPE_2X_SIZES,
    PIXAL3D_IMAGE_TO_3D_MODEL_ID,
    PIXAL3D_MULTIVIEW_IMAGE_TO_3D_MODEL_ID,
    PIXAL3D_ORBIT_VIEW_SLOTS,
    SAM3_IMAGE_SEGMENT_MODEL_ID,
    SEED_AUDIO_MODELS,
    SEEDREAM_5_5_MODEL_ID,
    SEEDREAM_5_5_UNCENSORED_MODEL_ID,
    SEEDREAM_5_PRO_MODEL_ID,
    _is_finite_number,
    _is_safe_integer,
    as_result_media_kind,
    calculate_video_frames,
    detect_content_type,
    get_pixal3d_orbit_view_slots,
    get_video_workflow_type,
    is_audio_model,
    is_external_video_model,
    is_happyhorse_model,
    is_happywan_model,
    is_happywan_uncensored_model,
    is_ltx_model,
    is_minimax_h3_audio_guide_model,
    is_minimax_h3_balanced_model,
    is_minimax_h3_extend_model,
    is_minimax_h3_fasth3_reference_model,
    is_minimax_h3_forecast_cache_model,
    is_minimax_h3_keyframe_model,
    is_minimax_h3_model,
    is_minimax_h3_prism_model,
    is_minimax_h3_reference_model,
    is_minimax_h3_singularity_v3_model,
    is_minimax_h3_turbo_model,
    is_model_artifact_model,
    is_moss_image_model,
    is_pixal3d_model,
    is_pixal3d_multiview_model,
    is_pixverse_model,
    is_relay_vsr_model,
    is_seedance25_model,
    is_seedance26_model,
    is_seedance_model,
    is_seedream_model,
    is_segmentation_model,
    is_video_model,
    is_video_segmentation_model,
    is_video_upscale_model,
    is_wan3_enhanced_model,
    is_wan3_model,
    is_wan_model,
    kandinsky_tile_count,
    new_id,
    normalize_params,
    read_media,
    result_media_evidence,
)

if TYPE_CHECKING:
    from .media_encryption import MediaEncryptionApi

_LOGGER = logging.getLogger("sogni_client")

# How many results the image endpoint reported as media are remembered, so a
# later URL request for one goes straight to the media endpoint. Bounded so a
# long-lived client cannot grow it without limit.
_MEDIA_RESULT_MEMORY = 1000


def _is_media_result_refusal(error: BaseException) -> bool:
    """The image endpoint's answer for a result that is provably video or audio.

    404 "This result is media, not an image; request it from
    /v1/media/downloadUrl". Any other image failure is not this and must not be
    retried on the media endpoint.
    """

    if not isinstance(error, ApiError) or error.status != 404:
        return False
    message = error.payload.get("message") if isinstance(error.payload, dict) else None
    if not isinstance(message, str):
        message = str(error)
    return "/v1/media/downloadUrl" in message


def _audio_content_type_for(params: dict[str, Any]) -> str:
    return {"flac": "audio/flac", "wav": "audio/wav"}.get(params.get("outputFormat"), "audio/mpeg")


def _image_content_type_for(params: dict[str, Any]) -> str | None:
    return {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
        "png": "image/png",
    }.get(params.get("outputFormat"))


VIDEO_WORKFLOW_ASSETS: dict[str, dict[str, str]] = {
    "upscale": {
        "referenceImage": "forbidden",
        "referenceImageEnd": "forbidden",
        "referenceAudio": "forbidden",
        "referenceAudioIdentity": "forbidden",
        "referenceVideo": "required",
        "referenceMask": "forbidden",
    },
    "t2v": {
        "referenceImage": "forbidden",
        "referenceImageEnd": "forbidden",
        "referenceAudio": "forbidden",
        "referenceAudioIdentity": "optional",
        "referenceVideo": "forbidden",
        "referenceMask": "forbidden",
    },
    "i2v": {
        "referenceImage": "optional",
        "referenceImageEnd": "optional",
        "referenceAudio": "forbidden",
        "referenceAudioIdentity": "optional",
        "referenceVideo": "forbidden",
        "referenceMask": "forbidden",
    },
    "flf2v": {
        "referenceImage": "required",
        "referenceImageEnd": "required",
        "referenceAudio": "forbidden",
        "referenceAudioIdentity": "forbidden",
        "referenceVideo": "forbidden",
        "referenceMask": "forbidden",
    },
    "flfa2v": {
        # MiniMax H3 FastH3 first and last frame + uploaded audio.
        "referenceImage": "required",
        "referenceImageEnd": "required",
        "referenceAudio": "required",
        "referenceAudioIdentity": "forbidden",
        "referenceVideo": "forbidden",
        "referenceMask": "forbidden",
    },
    "s2v": {
        "referenceImage": "required",
        "referenceImageEnd": "forbidden",
        "referenceAudio": "required",
        "referenceAudioIdentity": "forbidden",
        "referenceVideo": "forbidden",
        "referenceMask": "forbidden",
    },
    "ia2v": {
        "referenceImage": "required",
        "referenceImageEnd": "forbidden",
        "referenceAudio": "required",
        "referenceAudioIdentity": "forbidden",
        "referenceVideo": "forbidden",
        "referenceMask": "forbidden",
    },
    "a2v": {
        "referenceImage": "forbidden",
        "referenceImageEnd": "forbidden",
        "referenceAudio": "required",
        "referenceAudioIdentity": "forbidden",
        "referenceVideo": "forbidden",
        "referenceMask": "forbidden",
    },
    "animate-move": {
        "referenceImage": "required",
        "referenceImageEnd": "forbidden",
        "referenceAudio": "forbidden",
        "referenceAudioIdentity": "forbidden",
        "referenceVideo": "required",
        "referenceMask": "forbidden",
    },
    "animate-replace": {
        "referenceImage": "required",
        "referenceImageEnd": "forbidden",
        "referenceAudio": "forbidden",
        "referenceAudioIdentity": "forbidden",
        "referenceVideo": "required",
        "referenceMask": "forbidden",
    },
    "v2v": {
        "referenceImage": "optional",
        "referenceImageEnd": "forbidden",
        "referenceAudio": "forbidden",
        "referenceAudioIdentity": "optional",
        "referenceVideo": "required",
        "referenceMask": "optional",
    },
    "r2v": {
        "referenceImage": "optional",
        "referenceImageEnd": "forbidden",
        "referenceAudio": "forbidden",
        "referenceAudioIdentity": "forbidden",
        "referenceVideo": "forbidden",
        "referenceMask": "forbidden",
    },
}

_MINIMAX_H3_R2V_ASSETS = {
    "referenceImage": "optional",
    "referenceImageEnd": "forbidden",
    "referenceAudio": "optional",
    "referenceAudioIdentity": "forbidden",
    "referenceVideo": "optional",
    "referenceMask": "forbidden",
}
_MINIMAX_H3_I2V_ASSETS = {
    "referenceImage": "optional",
    "referenceImageEnd": "optional",
    "referenceAudio": "forbidden",
    "referenceAudioIdentity": "forbidden",
    "referenceVideo": "forbidden",
    "referenceMask": "forbidden",
}
# MiniMax H3 text-to-video on the models that extend (`is_minimax_h3_extend_model`):
# with `referenceVideo` the worker continues the source from its last 22 frames
# (0.92 s at 24 fps) and their audio, and the new footage starts on the frame
# after the source's last frame (`frames - 22` long). Without a source it is
# ordinary text-to-video. Every other entry matches the generic `t2v` table.
_MINIMAX_H3_T2V_ASSETS = {
    **VIDEO_WORKFLOW_ASSETS["t2v"],
    "referenceVideo": "optional",
}
_MINIMAX_H3_EXTEND_OUTPUTS = ("extended", "continuation")
_MINIMAX_H3_MAX_REFERENCE_IMAGES = 9
_MINIMAX_H3_MAX_REFERENCE_VIDEOS = 3
_MINIMAX_H3_MAX_REFERENCE_AUDIOS = 3
_MINIMAX_H3_MAX_REFERENCE_FILES = 12
_SEEDANCE_REFERENCE_LIMITS = {
    "seedance-2-0": (9, 3, 3, 12),
    "seedance-2-0-mini": (9, 3, 3, 12),
    # Seedance 2.0 Mini Uncensored: the same model and limits as Seedance 2.0 Mini.
    "seedance-2-0-mini-uncensored": (9, 3, 3, 12),
    "seedance-2-0-fast": (9, 3, 3, 12),
    "seedance-2-5": (30, 10, 10, 50),
    "seedance-2-5-flash": (10, 5, 5, 20),
    "seedance-2-5-flash-uncensored": (10, 5, 5, 20),
    # Seedance 2.5 Uncensored: the same model and limits as Seedance 2.5.
    "seedance-2-5-uncensored": (30, 10, 10, 50),
    "seedance-2-6": (30, 10, 10, 50),
    "seedance-2-6-flash": (10, 5, 5, 20),
    "seedance-2-6-flash-uncensored": (10, 5, 5, 20),
    # Seedance 2.6 Uncensored: the same model and limits as Seedance 2.6.
    "seedance-2-6-uncensored": (30, 10, 10, 50),
}

_SAMPLER_ALIASES = {
    "Euler": "euler",
    "Euler a": "euler_a",
    "Euler Ancestral": "euler_ancestral",
    "Heun": "heun",
    "DPM++ 2M": "dpmpp_2m",
    "DPM++ 2M SDE": "dpmpp_2m_sde",
    "DPM++ SDE": "dpmpp_sde",
    "DPM++ 3M SDE": "dpmpp_3m_sde",
    "UniPC": "uni_pc",
    "LCM (Latent Consistency Model)": "lcm",
}
_SCHEDULER_ALIASES = {
    "Simple": "simple",
    "Normal": "normal",
    "Karras": "karras",
    "Exponential": "exponential",
    "SGM Uniform": "sgm_uniform",
    "DDIM Uniform": "ddim_uniform",
    "Beta": "beta",
    "Linear Quadratic": "linear_quadratic",
    "KL Optimal": "kl_optimal",
    "DDIM": "ddim",
    "Leading": "leading",
    "Linear": "linear",
}

_EXTENDED_IMAGE_SIZE_MODEL_IDS = {
    "z_image_bf16",
    "z_image_turbo_bf16",
    "krea2_turbo_fp8_scaled",
    "qwen_image_edit_2511_fp8",
    "qwen_image_edit_2511_fp8_lightning",
    "qwen_image_2512_fp8",
    "qwen_image_2512_fp8_lightning",
}
_KREA_EDIT_MODEL_IDS = {
    "krea2_identity_edit_v1_2",
    "dark_beast_krea2_identity_edit_v1_2",
    "krea2_identity_edit_v2",
    "krea2_general_edit_v2",
    "dark_beast_krea2_identity_edit_v2",
    "dark_beast_krea2_general_edit_v2",
}
_KREA_IDENTITY_EDIT_MODEL_IDS = _KREA_EDIT_MODEL_IDS


def _is_krea_edit_model(model_id: str) -> bool:
    return model_id in _KREA_EDIT_MODEL_IDS or "identity_edit" in model_id


# FLUX 3 Image Klein: text-to-image, start image and edits from 1-10 references, 256-4096px.
FLUX3_IMAGE_KLEIN_MODEL_ID = "flux3_image_klein_sd_int8_convrot"
_PROJECT_TIMEOUT_SECONDS = 2 * 60
_MAX_FAILED_SYNC_ATTEMPTS = 3
# How long after `connected` to wait for the server's `authenticated` frame
# before pulling the recovery snapshot over HTTP instead. The primary socket
# gets the frame within milliseconds; a client sharing that socket only ever
# sees a replayed `connected`.
_AUTHENTICATED_GRACE_SECONDS = 1.5
# A project this client created moments before a sync cannot be expected in the
# snapshot yet (the request may still be in flight), so it is not treated as
# missing.
_RECENTLY_CREATED_GRACE_SECONDS = 5.0
# Close code the socket also sends as a project `jobError` when a request reaches
# it while it is shutting down: the project was never admitted (nothing queued,
# nothing charged) and can be sent again after reconnect.
_SERVER_RESTARTING_ERROR_CODE = 1001
# How long a rejected-while-restarting project waits for a connection to resubmit on.
_RESUBMIT_RECONNECT_TIMEOUT_SECONDS = 60.0
# An opted-in request can still be in admission while every project lookup is
# empty. Its first confirmed absence waits this long before its connection is
# retired and the request retried.
_ADMISSION_CONFIRMATION_SECONDS = 180.0
# Slack added to a recheck so the project is safely past its grace when judged.
_RECHECK_PADDING_SECONDS = 0.25
# Retries for the REST lookup of a project the socket no longer lists.
_MISSING_PROJECT_ATTEMPTS = 4
_MISSING_PROJECT_RETRY_SECONDS = 2.5
_CANCELLATION_CONFIRMATION_TIMEOUT_SECONDS = 120
# A pay-as-you-go switch reply normally arrives within the server's 30 s
# payment authorization; the timer starts once the request is sent.
_PAY_AS_YOU_GO_SWITCH_TIMEOUT_SECONDS = 45.0
# Marks "leave the pay-as-you-go offer as it is" in Project._set_queue_state.
_KEEP_OFFER: Any = object()
_RUNTIME_LIMIT_FLOOR_SECONDS = {
    "fast": {"image": 30 * 60, "audio": 30 * 60, "video": 90 * 60},
    "relaxed": {"image": 2 * 60 * 60, "audio": 2 * 60 * 60, "video": 8 * 60 * 60},
}
_RUNTIME_LIMIT_ETA_MULTIPLIER = 6
_RUNTIME_LIMIT_MAX_SECONDS = 12 * 60 * 60
_DEFAULT_LORA_CONSTRAINTS = {
    "maxPerRequest": 8,
    "minStrength": -100,
    "maxStrength": 100,
}
_PROJECT_STATUS_MAP = {
    "pending": "pending",
    "active": "queued",
    "assigned": "processing",
    "progress": "processing",
    "completed": "completed",
    "errored": "failed",
    "cancelled": "canceled",
}
_JOB_STATUS_MAP = {
    "created": "pending",
    "queued": "pending",
    "assigned": "initiating",
    "initiatingModel": "initiating",
    "jobStarted": "processing",
    "jobProgress": "processing",
    "jobCompleted": "completed",
    "jobError": "failed",
}
# Enhancement re-renders a finished image with Krea 2 Turbo image-to-image at
# its tier's default 8 steps. FLUX.1 [schnell] was the enhancer until 2026-09:
# its Comfy workflow had no image input, so every enhancement ignored the source
# image, and the Supernet now refuses Schnell guide images.
_ENHANCEMENT_DEFAULTS: dict[str, Any] = {
    "network": "fast",
    "modelId": "krea2_turbo_fp8_scaled",
    "positivePrompt": "",
    "negativePrompt": "",
    "stylePrompt": "",
    "startingImageStrength": 0.5,
    "steps": 8,
    "guidance": 1,
    "numberOfMedia": 1,
    "numberOfPreviews": 0,
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _job_index(value: Any) -> int | None:
    """A frame's ``jobIndex`` when it is a number, else ``None``."""

    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _project_failure(value: Any) -> dict[str, str] | None:
    """A stored project's ``failure`` text fields, or ``None`` when it has none."""

    if not isinstance(value, dict):
        return None
    failure = {
        key: value[key]
        for key in ("code", "category", "message")
        if isinstance(value.get(key), str) and value[key]
    }
    return failure or None


def _recovered_error_message(reason: str, raw: dict[str, Any]) -> str:
    if reason == "4081":
        failure = _project_failure(raw.get("failure")) or {}
        return failure.get("message", reason)
    return reason


def _format_runtime_limit(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes % 60 == 0:
        hours = minutes // 60
        return f"{hours} hour{'s' if hours != 1 else ''}"
    return f"{minutes} minute{'s' if minutes != 1 else ''}"


def _api_error(message: str) -> ApiError:
    return ApiError(400, {"status": "error", "message": message, "errorCode": 0})


HAPPYHORSE_RETIRED_MESSAGE = "HappyHorse has been retired. Select an available video model."

RETIRED_OUTPUT_SCALE_MESSAGE = (
    "outputScale is no longer supported. For MiniMax H3 1080p or 2K output use the two-stage "
    "model ids minimax-h3-fastvideo-int8_t2v_turbo_2stage, "
    "minimax-h3-fastvideo-int8_i2v_turbo_2stage or minimax-h3-fastvideo-int8_flf2v_turbo_2stage."
)


def _reject_retired_output_scale(params: dict[str, Any]) -> None:
    """``outputScale`` is retired; MiniMax H3 1080p and 2K are the two-stage model ids.

    The socket refuses any request or estimate that carries the key. Refuse it
    here too, with the socket's wording and before any request, instead of
    silently delivering the standard size.
    """

    if "outputScale" in params or "output_scale" in params:
        raise _api_error(RETIRED_OUTPUT_SCALE_MESSAGE)


def _validate_option(value: str | None, options: dict[str, Any], key: str) -> str | None:
    allowed = options.get(key, {}).get("allowed", [])
    if not value or not allowed:
        return None
    if value not in allowed:
        raise _api_error(f'Invalid {key} {value}. Must be one of "' + '", "'.join(allowed) + '".')
    return value


def _validate_number(
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    property_name: str = "Value",
) -> int | float:
    """Match the JS SDK's finite numeric coercion and range checks."""

    if isinstance(value, bool):
        number = int(value)
    else:
        try:
            number = float(str(value).strip())
        except (TypeError, ValueError) as error:
            raise ValueError(f"{property_name} must be a number, got {value}") from error
    if not math.isfinite(number):
        raise ValueError(f"{property_name} must be a number, got {value}")
    if minimum is not None and number < minimum:
        raise ValueError(
            f"{property_name} must greater or equal {_js_number_string(minimum)}, "
            f"got {_js_number_string(number)}"
        )
    if maximum is not None and number > maximum:
        raise ValueError(
            f"{property_name} must be less or equal {_js_number_string(maximum)}, "
            f"got {_js_number_string(number)}"
        )
    return int(number) if number.is_integer() else number


def _js_number_string(number: float) -> str:
    """JavaScript ``String(number)`` for finite values between 1e-4 and 1e21.

    Both languages print the shortest round-trip digits; JavaScript drops the
    ``.0`` of an integral value. Outside that range the exponent formats differ.
    """

    return str(int(number)) if float(number).is_integer() else repr(float(number))


def _query_number(value: Any) -> Any:
    """A query value as JavaScript's ``String(value)`` sends it (1920.0 as "1920")."""

    if isinstance(value, float) and math.isfinite(value):
        return _js_number_string(value)
    return value


# ECMAScript WhiteSpace and LineTerminator code points, as String.prototype.trim
# strips them. Python's bare str.strip() also removes U+001C-U+001F and U+0085
# but keeps U+FEFF.
_JS_WHITESPACE = (
    "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007"
    "\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)
_JS_NUMERIC_STRING = re.compile(r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|Infinity)", re.ASCII)


def _js_number(value: Any) -> float:
    """JavaScript ``Number(value)`` for the primitives request params carry.

    ``None`` stands in for both ``undefined`` (NaN) and ``null`` (0); it maps to
    NaN, and every caller rejects either result the same way.
    """

    if isinstance(value, (bool, int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip(_JS_WHITESPACE)
        if not text:
            return 0.0
        if _JS_NUMERIC_STRING.fullmatch(text):
            return float(text.replace("Infinity", "inf"))
    return math.nan


def _js_truthy(value: Any) -> bool:
    """JavaScript truthiness: every list, dict, and object is truthy, NaN is not."""

    if value is None or value is False:
        return False
    if isinstance(value, (int, float)):
        return value != 0 and not math.isnan(value)
    if isinstance(value, str):
        return value != ""
    return True


def _js_length(value: Any) -> int:
    """JavaScript ``value?.length`` for strings and arrays, else 0."""

    return len(value) if isinstance(value, (str, list, tuple)) else 0


_GPT_IMAGE_MODEL_IDS = frozenset(
    {
        "gpt-image-2",
        "gpt-image-2.5-sunburst",
        "gpt-image-2.5-flare",
        "gpt-image-2.6-sunburst",
        "gpt-image-2.6-flare",
    }
)


def is_gpt_image_model(model_id: str | None) -> bool:
    return model_id in _GPT_IMAGE_MODEL_IDS


def _gif_frame_size(params: dict[str, Any]) -> dict[str, int]:
    count = params.get("gptImageFrameCount", 9)
    if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= 16:
        raise _api_error("GIF frame count must be 2–16")
    layouts = (
        [(4, 2), (2, 4)]
        if count <= 8
        else ([(3, 3)] if count == 9 else ([(4, 3), (3, 4)] if count <= 12 else [(4, 4)]))
    )
    cells = layouts[0][0] * layouts[0][1]
    side = min(896, int(math.sqrt(8294400 / cells) / 16) * 16)
    width = params.get("width", params.get("height", side))
    height = params.get("height", params.get("width", side))
    if (
        any(
            isinstance(n, bool) or not isinstance(n, int) or n <= 0 or n % 16
            for n in (width, height)
        )
        or max(width, height) / min(width, height) > 3
    ):
        raise _api_error("GIF frame dimensions must be positive multiples of 16 within 3:1")
    sheets = [(width * columns, height * rows) for columns, rows in layouts]
    if not any(
        max(w, h) <= 3840 and max(w, h) / min(w, h) <= 3 and 655360 <= w * h <= 8294400
        for w, h in sheets
    ):
        raise _api_error(
            "GIF frames cannot fit a supported sheet within the 655360–8294400 pixel budget and 3840 sheet edge limit"
        )
    return {"width": width, "height": height}


def _validate_gpt_image_options(params: dict[str, Any]) -> None:
    """Mirror sogni-client's validateGptImageOptions (5.41.0)."""
    model_id = params.get("modelId")
    is_26 = model_id in {"gpt-image-2.6-sunburst", "gpt-image-2.6-flare"}
    advanced_keys = (
        "gptImageComplexity",
        "gptImageFrameCount",
        "gptImageFrameDurationMs",
        "gptImageMarkupUrl",
    )
    if not is_26 and (
        params.get("outputFormat") == "gif" or any(params.get(k) is not None for k in advanced_keys)
    ):
        raise _api_error("GIF and advanced image options require GPT Image 2.6")
    if is_26:
        complexity = params.get("gptImageComplexity")
        if complexity is not None and complexity not in ("low", "medium", "high"):
            raise _api_error("Complexity must be low, medium or high")
        gif = params.get("outputFormat") == "gif"
        for key, minimum, maximum in (
            ("gptImageFrameCount", 2, 16),
            ("gptImageFrameDurationMs", 20, 2000),
        ):
            value = params.get(key)
            if value is not None and (
                not gif
                or isinstance(value, bool)
                or not isinstance(value, int)
                or not minimum <= value <= maximum
            ):
                raise _api_error(
                    f"{key} requires GIF output and an integer from {minimum} to {maximum}"
                )
        if gif and (
            params.get("gptImageMask")
            or params.get("gptImageMaskUrl")
            or params.get("gptImageMarkupUrl")
        ):
            raise _api_error("GIF output cannot combine with masks or markup")
        markup = params.get("gptImageMarkupUrl")
        if markup is not None and (
            not isinstance(markup, str)
            or not markup.strip()
            or not params.get("contextImages")
            or params.get("gptImageMask")
            or params.get("gptImageMaskUrl")
        ):
            raise _api_error("Markup requires a first reference and cannot combine with a mask")
        if gif and params.get("gptImageBackground") == "transparent":
            raise _api_error("Transparent output requires PNG or WebP")
    if not is_gpt_image_model(model_id):
        if params.get("gptImageMask") or params.get("gptImageMaskUrl"):
            raise _api_error("GPT Image masks require a GPT Image model")
        return
    contexts = params.get("contextImages")
    if params.get("gptImageMask") and params.get("gptImageMaskUrl"):
        raise _api_error("Provide one GPT Image mask")
    if params.get("gptImageMask") and not contexts:
        raise _api_error("GPT Image mask requires a first reference image")
    if contexts is not None and (
        not isinstance(contexts, list) or len(contexts) > 16 or any(not image for image in contexts)
    ):
        raise _api_error("GPT Image accepts up to 16 non-empty references in source order")
    mask_url = params.get("gptImageMaskUrl")
    if (
        "gptImageMaskUrl" in params
        and mask_url is not None
        and (not isinstance(mask_url, str) or not mask_url.strip() or not contexts)
    ):
        raise _api_error("GPT Image mask requires a mask URL and a first reference image")
    is_25 = model_id != "gpt-image-2"
    quality = params.get("gptImageQuality")
    if quality == "auto":
        raise _api_error(
            f"Unsupported quality for {model_id}: auto. "
            f"Choose low, medium or high{', xhigh or max' if is_25 else ''}."
        )
    if quality is not None:
        allowed = ["low", "medium", "high", "standard", "hd", *(["xhigh", "max"] if is_25 else [])]
        if quality not in allowed:
            raise _api_error(f"Unsupported quality for {model_id}: {quality}")
    background = params.get("gptImageBackground")
    if background is not None and background not in [
        "opaque",
        "auto",
        *(["transparent"] if is_25 else []),
    ]:
        raise _api_error(f"Unsupported background for {model_id}: {background}")
    if background == "transparent" and params.get("outputFormat") == "jpg":
        raise _api_error("Transparent GPT Image output requires PNG or WebP")
    compression = params.get("gptImageOutputCompression")
    if compression is not None:
        if (
            isinstance(compression, bool)
            or not isinstance(compression, int)
            or not 0 <= compression <= 100
        ):
            raise _api_error("GPT Image output compression must be an integer from 0 to 100")
        if params.get("outputFormat") not in ("jpg", "webp"):
            raise _api_error("GPT Image output compression requires JPEG or WebP")


_SEEDREAM_MAX_CONTEXT_IMAGES = 10
# Both 5.5 models can reach 11520x720 at the 16:1 aspect limit.
_SEEDREAM_MIN_PIXELS = 921_600
_SEEDREAM_MAX_PIXELS = 4_194_304
_SEEDREAM_5_5_MAX_PIXELS = 8_294_400
_SEEDREAM_5_5_MAX_EDGE = 11_520
_SEEDREAM_MAX_ASPECT_RATIO = 16
_SEEDREAM_LAYER_SIZES = ("1K", "1.5K", "2K")
_SEEDREAM_BACKGROUNDS = ("opaque", "transparent", "auto")
_SEEDREAM_LAYER_MAX_IMAGES = (2, 100)
_SEEDREAM_LAYER_OPTIONS = (
    "seedreamLayerDecomposition",
    "seedreamLayerSize",
    "seedreamLayerMaxImages",
    "seedreamLayerTextRecognition",
)
_SEEDREAM_5_5_MODELS = (SEEDREAM_5_5_MODEL_ID, SEEDREAM_5_5_UNCENSORED_MODEL_ID)
_SEEDREAM_5_5_ONLY_OPTIONS = (
    "seedreamBackground",
    "seedreamLayerMaxImages",
    "seedreamLayerTextRecognition",
)


def _validate_seedream_options(params: dict[str, Any]) -> None:
    """Mirror sogni-client's validateSeedreamOptions: at most 10 non-empty
    references in source order, a custom size inside the model's pixel and
    aspect-ratio limits, the one-reference rule of layer decomposition, and the
    Seedream 5.5 background and layer options. ``None`` is unset."""
    model_id = params.get("modelId")
    if not is_seedream_model(model_id):
        if any(params.get(option) is not None for option in _SEEDREAM_LAYER_OPTIONS):
            raise _api_error("Seedream layer options require a Seedream model")
        if params.get("seedreamBackground") is not None:
            raise _api_error(f"seedreamBackground requires {SEEDREAM_5_5_UNCENSORED_MODEL_ID}")
        return
    is_seedream_55 = model_id in _SEEDREAM_5_5_MODELS
    if not is_seedream_55:
        required_model = (
            SEEDREAM_5_5_MODEL_ID
            if model_id == SEEDREAM_5_PRO_MODEL_ID
            else SEEDREAM_5_5_UNCENSORED_MODEL_ID
        )
        for option in _SEEDREAM_5_5_ONLY_OPTIONS:
            if params.get(option) is not None:
                raise _api_error(f"{option} requires {required_model}")
    contexts = params.get("contextImages")
    if contexts is not None and (
        not isinstance(contexts, list)
        or len(contexts) > _SEEDREAM_MAX_CONTEXT_IMAGES
        or any(not image for image in contexts)
    ):
        raise _api_error(
            f"{model_id} accepts up to {_SEEDREAM_MAX_CONTEXT_IMAGES} non-empty "
            "reference images in source order"
        )
    decomposition = params.get("seedreamLayerDecomposition")
    if decomposition is not None and not isinstance(decomposition, bool):
        raise _api_error("seedreamLayerDecomposition must be a boolean")
    layer_size = params.get("seedreamLayerSize")
    if layer_size is not None and layer_size not in _SEEDREAM_LAYER_SIZES:
        raise _api_error("seedreamLayerSize must be 1K, 1.5K or 2K")
    if layer_size is not None and not decomposition:
        raise _api_error("seedreamLayerSize requires seedreamLayerDecomposition")
    max_images = params.get("seedreamLayerMaxImages")
    if max_images is not None:
        minimum, maximum = _SEEDREAM_LAYER_MAX_IMAGES
        if (
            isinstance(max_images, bool)
            or not isinstance(max_images, int)
            or not minimum <= max_images <= maximum
        ):
            raise _api_error("seedreamLayerMaxImages must be an integer from 2 to 100")
        if not decomposition:
            raise _api_error("seedreamLayerMaxImages requires seedreamLayerDecomposition")
    text_recognition = params.get("seedreamLayerTextRecognition")
    if text_recognition is not None:
        if not isinstance(text_recognition, bool):
            raise _api_error("seedreamLayerTextRecognition must be a boolean")
        if not decomposition:
            raise _api_error("seedreamLayerTextRecognition requires seedreamLayerDecomposition")
    if decomposition is True:
        if len(contexts or []) != 1:
            raise _api_error("Seedream layer decomposition splits exactly one reference image")
        count = params.get("numberOfMedia")
        if (1 if count is None else count) != 1:
            raise _api_error(
                "Seedream layer decomposition renders one result: set numberOfMedia to 1"
            )
    background = params.get("seedreamBackground")
    if background is not None:
        if background not in _SEEDREAM_BACKGROUNDS:
            raise _api_error("seedreamBackground must be opaque, transparent or auto")
        if decomposition:
            raise _api_error("seedreamBackground cannot combine with seedreamLayerDecomposition")
        if background != "opaque" and params.get("outputFormat") == "jpg":
            raise _api_error("Transparent or auto Seedream background requires PNG or WebP output")
    width, height = params.get("width"), params.get("height")
    if params.get("sizePreset") not in (None, "custom") or not width or not height:
        return
    width, height = float(width), float(height)
    pixels = width * height
    aspect_ratio = max(width, height) / min(width, height)
    max_pixels = _SEEDREAM_5_5_MAX_PIXELS if is_seedream_55 else _SEEDREAM_MAX_PIXELS
    if (
        pixels < _SEEDREAM_MIN_PIXELS
        or pixels > max_pixels
        or aspect_ratio > _SEEDREAM_MAX_ASPECT_RATIO
    ):
        raise _api_error(
            f"{model_id} renders 921,600 to {max_pixels:,} pixels at an aspect ratio "
            f"from 1:16 to 16:1; got {params.get('width')}x{params.get('height')}"
        )


# Every project param that can carry uploadable media.
_ENCRYPTABLE_MEDIA_FIELDS = (
    "startingImage",
    "controlNet.image",
    "contextImages",
    "gptImageMask",
    "leftViewImage",
    "backViewImage",
    "rightViewImage",
    "referenceImage",
    "referenceImageEnd",
    "referenceMask",
    "referenceAudio",
    "referenceAudios",
    "referenceAudioIdentity",
    "referenceVideo",
    "referenceVideos",
)
# Networks that take encrypted projects (Fast only, for now).
_MEDIA_ENCRYPTION_NETWORKS = frozenset({"fast"})


def _media_uploaded_elsewhere(data: dict[str, Any]) -> str | None:
    """The first media field set to ``True`` (uploaded outside the SDK), or ``None``."""

    for name in _ENCRYPTABLE_MEDIA_FIELDS:
        if name == "controlNet.image":
            control_net = data.get("controlNet")
            value = (
                control_net.get("image")
                if data.get("type") == "image" and isinstance(control_net, dict)
                else None
            )
        else:
            value = data.get(name)
        if value is True or (isinstance(value, list) and any(item is True for item in value)):
            return name
    if data.get("type") == "video" and any(
        image is True for _slot, image, _frame in _video_keyframe_slots(data)
    ):
        return "keyframes"
    return None


_NUMBERED_MEDIA_UPLOAD_SLOT = re.compile(r"(referenceAudio|referenceVideo)([1-9][0-9]*)")


def _media_upload_slot(role: str) -> tuple[str, str | None]:
    """Split a numbered media role into ``sogni-api``'s ``(type, id)`` pair.

    ``/v1/media/uploadUrl`` and ``/v1/assets/:id/bind`` only accept the base
    artist media types (``referenceAudio``, ``referenceVideo``) and carry a
    numbered slot like ``referenceVideo2`` or ``referenceAudio1`` in ``id``.
    Unnumbered roles keep ``id=None`` so existing callers' wire shape is
    unchanged.
    """
    slot = _NUMBERED_MEDIA_UPLOAD_SLOT.fullmatch(role)
    if slot:
        return slot.group(1), role
    return role, None


def _saved_upload_binding(project_id: str, role: str) -> dict[str, Any]:
    """Project input slot for a saved upload, in sogni-client's wire shape."""
    upload_type, upload_id = _media_upload_slot(role)
    if upload_id is not None:
        return {"projectId": project_id, "type": upload_type, "id": upload_id}
    return {"projectId": project_id, "type": upload_type}


# The label each image slot's refusal names, as in sogni-client's upload helpers.
_IMAGE_UPLOAD_SLOT_LABELS = {
    "startingImage": "Guide image",
    "cnImage": "ControlNet image",
    "referenceImage": "Reference image",
    "referenceMask": "Reference mask",
    "referenceImageEnd": "End reference image",
}
_NUMBERED_IMAGE_UPLOAD_SLOT = re.compile(r"(contextImage|keyframeImage)([0-9]+)")
# Enough leading bytes for an HTML doctype after a byte-order mark and some whitespace.
_IMAGE_UPLOAD_SNIFF_BYTES = 64
# JavaScript's \s over one byte per character: tab, LF, VT, FF, CR, space and NBSP.
_JS_BYTE_WHITESPACE = rb"[\t\n\v\f\r \xa0]"
_DATA_URL_HEAD = re.compile(rb"data:", re.IGNORECASE)
# The UTF-8 byte-order mark is optional. JavaScript's case-insensitive match also
# takes 0xCF for its first byte (one byte per character, "Ï" for "ï"), so this does.
_HTML_HEAD = re.compile(
    rb"(?:[\xcf\xef]\xbb\xbf)?"
    + _JS_BYTE_WHITESPACE
    + rb"*<(?:!doctype"
    + _JS_BYTE_WHITESPACE
    + rb"+html|html[\t\n\v\f\r \xa0>])",
    re.IGNORECASE,
)
# Sixteen base64 characters: no binary image header is made only of them.
_BASE64_HEAD = re.compile(rb"[A-Za-z0-9+/]{16}")


def _image_upload_slot_label(role: str) -> str | None:
    """The slot name an image upload's refusal uses, or ``None`` for audio and video."""

    numbered = _NUMBERED_IMAGE_UPLOAD_SLOT.fullmatch(role)
    if numbered:
        kind = "Context image" if numbered.group(1) == "contextImage" else "Keyframe image"
        return f"{kind} {numbered.group(2)}"
    return _IMAGE_UPLOAD_SLOT_LABELS.get(role)


def _assert_image_upload_body(body: bytes, slot: str) -> None:
    """Refuse an image-slot upload whose contents are text instead of image bytes.

    Port of sogni-client's ``assertImageUploadBody`` (5.84.2). Text in an image
    slot cannot be decoded, so the job would fail after it was submitted;
    checking the first 64 bytes turns that into a 400 ``ApiError`` naming the
    slot, before any upload URL, upload or job request. Only contents that
    cannot be an image are refused: a ``data:`` URL, an HTML page, or base64
    text. Image bytes, SVG markup and anything else upload as before.

    A ``str`` or ``Path`` is a file path in this client, so its file's bytes are
    checked here; the JavaScript SDK's refusal of a non-markup string body has no
    Python counterpart.
    """

    head = body[:_IMAGE_UPLOAD_SNIFF_BYTES]
    if _DATA_URL_HEAD.match(head):
        found = "its contents are a data: URL"
    elif _HTML_HEAD.match(head):
        found = "its contents are an HTML page"
    # GIF's signature is letters and digits, and its size bytes can be too.
    elif not head.startswith(b"GIF8") and _BASE64_HEAD.match(head):
        found = "its contents are base64 text"
    else:
        return
    raise _api_error(f"{slot} is not image data: {found}. Upload the image file itself.")


def _validate_ming_image_size(
    width: Any = None, height: Any = None, size_preset: Any = None
) -> None:
    if size_preset and size_preset != "custom":
        return
    if width is None and height is None and size_preset != "custom":
        return
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, (int, float))
        or not isinstance(height, (int, float))
        or not width
        or not height
        or width % 16 != 0
        or height % 16 != 0
        or width < 512
        or height < 512
        or width > 1536
        or height > 1536
        or width * height > 1024 * 1024
    ):
        raise ValueError(
            "Ming Image 0.2 Design needs both sides aligned to 16, 512 to 1536 pixels each "
            "and at most 1,048,576 pixels."
        )


def _validate_ming_image_options(params: dict[str, Any]) -> None:
    if params.get("startingImage") or params.get("controlNet"):
        raise ValueError(
            "Ming Image 0.2 Design does not support startingImage or controlNet; "
            "pass up to 1 contextImage to edit."
        )
    context_images = params.get("contextImages")
    if context_images is not None and (
        not isinstance(context_images, list)
        or len(context_images) > 1
        or any(not image for image in context_images)
    ):
        raise ValueError("Ming Image 0.2 Design accepts at most 1 non-empty context image.")
    if params.get("transparentBackground") is True and _js_length(context_images) > 0:
        raise ValueError(
            "Ming Image 0.2 Design edits are opaque; transparent background is text to image only"
        )
    if params.get("negativePrompt") or params.get("loras") or params.get("loraStrengths"):
        raise ValueError("Ming Image 0.2 Design does not support negative prompts or LoRAs.")
    if params.get("steps") is not None and params["steps"] != MING_IMAGE_DESIGN_RECIPE["steps"]:
        raise ValueError("Ming Image 0.2 Design uses exactly 12 steps.")
    if (
        params.get("guidance") is not None
        and params["guidance"] != MING_IMAGE_DESIGN_RECIPE["guidance"]
    ):
        raise ValueError("Ming Image 0.2 Design uses fixed guidance of 1.")
    if (
        params.get("sampler") is not None
        and params["sampler"] != MING_IMAGE_DESIGN_RECIPE["sampler"]
    ):
        raise ValueError("Ming Image 0.2 Design requires the euler sampler.")
    if (
        params.get("scheduler") is not None
        and params["scheduler"] != MING_IMAGE_DESIGN_RECIPE["scheduler"]
    ):
        raise ValueError("Ming Image 0.2 Design requires the simple scheduler.")
    _validate_ming_image_size(
        width=params.get("width"),
        height=params.get("height"),
        size_preset=params.get("sizePreset"),
    )


def _validate_moss_image_steppe_2x_size(width: Any, height: Any) -> None:
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, (int, float))
        or not isinstance(height, (int, float))
        or width != height
        or width not in MOSS_IMAGE_STEPPE_2X_SIZES
    ):
        raise ValueError(
            f"{MOSS_IMAGE_STEPPE_2X_MODEL_ID} delivers 1024x1024 or 2048x2048 "
            f"(got {width}x{height})"
        )


def _validate_kandinsky_imagesr2_source(variant: str, width: Any, height: Any) -> None:
    if (
        not _is_safe_integer(width)
        or not _is_safe_integer(height)
        or width < KANDINSKY_IMAGESR2_MIN_SOURCE_EDGE
        or height < KANDINSKY_IMAGESR2_MIN_SOURCE_EDGE
    ):
        raise ValueError(
            f"{KANDINSKY_IMAGESR2_MODEL_ID} needs the source image's width and height in whole "
            f"pixels, each at least {KANDINSKY_IMAGESR2_MIN_SOURCE_EDGE} (got {width}x{height})"
        )
    tiles = kandinsky_tile_count(variant, int(width), int(height))
    max_tiles = KANDINSKY_IMAGESR2_MAX_TILES[variant]
    if tiles > max_tiles:
        raise ValueError(
            f"{KANDINSKY_IMAGESR2_MODEL_ID} {variant} accepts sources up to {max_tiles} tiles "
            f"(timed up to 2048x2048 at x1, x2 and x4); a {int(width)}x{int(height)} source is "
            f"{tiles} tiles. Resize the source and try again"
        )


def _custom_image_size_bounds(model_id: str) -> tuple[int, int]:
    if model_id == KANDINSKY_IMAGESR2_MODEL_ID:
        return KANDINSKY_IMAGESR2_MIN_SOURCE_EDGE, 9007199254740991
    if is_moss_image_model(model_id):
        return 512, 2048
    if model_id == "rtx_vsr_pro":
        return 512, 15360
    if model_id in _KREA_IDENTITY_EDIT_MODEL_IDS:
        return 512, 2048
    if is_gpt_image_model(model_id):
        return 256, 3840
    if model_id in _SEEDREAM_5_5_MODELS:
        return 240, _SEEDREAM_5_5_MAX_EDGE
    if is_seedream_model(model_id):
        return 240, 8192
    if model_id == FLUX3_IMAGE_KLEIN_MODEL_ID:
        return 256, 4096
    if model_id in _EXTENDED_IMAGE_SIZE_MODEL_IDS:
        return 256, 2560
    return 256, 2048


def _enhancement_strength(value: str) -> float:
    return {"light": 0.15, "heavy": 0.49}.get(value, 0.35)


def _raw_result_url(data: dict[str, Any]) -> str | None:
    for key in ("resultUrl", "imageUrl", "imageFile", "videoUrl", "videoFile"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    return None


_VIDEO_EXPORT_FIELDS = ("lastFrameUrl", "lastFrameKey", "outputFormat")
_SEEDANCE_DRAFT_FIELDS = (
    "seedanceDraft",
    "seedanceDraftExpiresAt",
    "seedanceDraftJobId",
    "seedanceDraftFinalResolution",
)


def _video_export_fields(
    data: dict[str, Any], fields: tuple[str, ...] = _VIDEO_EXPORT_FIELDS
) -> dict[str, Any]:
    """Video export and Seedance draft fields a job record or result frame carries.

    Read from the record itself, falling back to its worker ``result`` receipt.
    Absent fields are left out so a later update never erases a known value.
    """

    result = data.get("result") if isinstance(data.get("result"), dict) else {}
    fields_found: dict[str, Any] = {}
    for field in fields:
        value = data.get(field)
        if not isinstance(value, str):
            value = result.get(field)
        if isinstance(value, str) and value:
            fields_found[field] = value
    # Match the SDK receipt allowlist: valid top-level values win and missing
    # values never clear previously learned draft metadata.
    for source in (result, data):
        if isinstance(source.get("hasSpeechCaptions"), bool):
            fields_found["hasSpeechCaptions"] = source["hasSpeechCaptions"]
        for field in _SEEDANCE_DRAFT_FIELDS:
            value = source.get(field)
            if (
                (field == "seedanceDraft" and value is True)
                or (field == "seedanceDraftFinalResolution" and value in ("1080p", "4k"))
                or (
                    field not in ("seedanceDraft", "seedanceDraftFinalResolution")
                    and isinstance(value, str)
                    and value
                )
            ):
                fields_found[field] = value
    return fields_found


def _nested_params(value: Any) -> Any:
    """Normalize Python names in nested public parameter records."""

    if isinstance(value, dict):
        normalized = normalize_params(value)
        return {key: _nested_params(item) for key, item in normalized.items()}
    if isinstance(value, list):
        return [_nested_params(item) for item in value]
    return value


def _template() -> dict[str, Any]:
    return {
        "selectedUpscalingModel": "OFF",
        "cnVideoFramesSketch": [],
        "cnVideoFramesSegmentedSubject": [],
        "cnVideoFramesFace": [],
        "doCanvasBlending": False,
        "animationIsOn": False,
        "cnVideoFramesBoth": [],
        "cnVideoFramesDepth": [],
        "keyFrames": [
            {
                "stepsIsEnabled": True,
                "siRotation": 0,
                "siDragOffsetIsEnabled": True,
                "strength": 0.5,
                "siZoomScaleIsEnabled": True,
                "isEnabled": True,
                "processing": "CPU, GPU",
                "useLastImageAsGuideImageInAnimation": True,
                "guidanceScaleIsEnabled": True,
                "siImageBackgroundColor": "black",
                "cnDragOffset": [0, 0],
                "scheduler": None,
                "timeStepSpacing": None,
                "steps": 20,
                "cnRotation": 0,
                "guidanceScale": 7.5,
                "siZoomScale": 1,
                "modelID": "",
                "cnRotationIsEnabled": True,
                "negativePrompt": "",
                "startingImageZoomPanIsOn": False,
                "seed": None,
                "siRotationIsEnabled": True,
                "cnImageBackgroundColor": "clear",
                "strengthIsEnabled": True,
                "siDragOffset": [0, 0],
                "useLastImageAsCNImageInAnimation": False,
                "positivePrompt": "",
                "controlNetZoomPanIsOn": False,
                "cnZoomScaleIsEnabled": True,
                "currentControlNets": None,
                "stylePrompt": "",
                "cnDragOffsetIsEnabled": True,
                "frameIndex": 0,
                "startingImage": None,
                "cnZoomScale": 1,
            }
        ],
        "previews": 5,
        "frameRate": 24,
        "generatedVideoSeconds": 10,
        "canvasIsOn": False,
        "cnVideoFrames": [],
        "disableSafety": False,
        "cnVideoFramesSegmentedBackground": [],
        "cnVideoFramesSegmented": [],
        "numberOfImages": 1,
        "cnVideoFramesPose": [],
        "jobID": "",
        "siVideoFrames": [],
    }


def _validate_reference_array(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise _api_error(f"{name} must contain only non-empty URL strings.")
    return [item for item in value if item.strip()]


_HAPPYWAN_ASSETS: dict[str, str] = {
    "referenceImage": "optional",
    "referenceImageEnd": "optional",
    "referenceAudio": "optional",
    "referenceAudioIdentity": "forbidden",
    "referenceVideo": "optional",
    "referenceMask": "forbidden",
}


_PIXVERSE_ASSETS: dict[str, str] = {
    "referenceImage": "optional",
    "referenceImageEnd": "forbidden",
    "referenceAudio": "optional",
    "referenceAudioIdentity": "forbidden",
    "referenceVideo": "optional",
    "referenceMask": "forbidden",
}


def _video_asset_requirements(model_id: str) -> dict[str, str] | None:
    workflow = get_video_workflow_type(model_id)
    if not workflow:
        return None
    if is_happywan_model(model_id):
        return _HAPPYWAN_ASSETS
    if is_pixverse_model(model_id):
        return _PIXVERSE_ASSETS
    if is_minimax_h3_control_model(model_id):
        return {
            **VIDEO_WORKFLOW_ASSETS["v2v"],
            "referenceVideo": "optional",
            "referenceAudioIdentity": "forbidden",
        }
    if workflow == "r2v" and is_minimax_h3_model(model_id):
        return _MINIMAX_H3_R2V_ASSETS
    if workflow == "i2v" and is_minimax_h3_model(model_id):
        return _MINIMAX_H3_I2V_ASSETS
    if workflow == "t2v" and is_minimax_h3_extend_model(model_id):
        return _MINIMAX_H3_T2V_ASSETS
    return VIDEO_WORKFLOW_ASSETS[workflow]


def _media_slots(single: Any, multiple: Any) -> list[tuple[int, Any]]:
    values = [single, *(multiple or [])]
    return [(index, value) for index, value in enumerate(values, 1) if value]


def _video_context_slots(params: dict[str, Any]) -> list[tuple[int, Any]]:
    contexts = params.get("contextImages") or []
    offset = 1 if params.get("referenceImage") else 0
    return [(offset + index, value) for index, value in enumerate(contexts, 1)]


def _video_keyframe_slots(params: dict[str, Any]) -> list[tuple[int, Any, Any]]:
    """MiniMax H3 ``keyframes`` as ``(slot, image, frameIndex)``.

    ``keyframes[i]`` travels in its own ``keyframeImage<i+1>`` slot (1-8), in
    caller order. The slots are separate from ``contextImage<n>``, so a Ref2VA
    request carries its references (``referenceImage`` plus ``contextImages``,
    see ``_video_context_slots``) and its keyframes together without renumbering
    either. The worker pairs ``keyframeImage<i+1>`` with
    ``keyframeFrameIndices[i]``.
    """

    keyframes = params.get("keyframes")
    if not isinstance(keyframes, list):
        return []
    return [
        (slot, entry.get("image"), entry.get("frameIndex"))
        for slot, entry in enumerate(keyframes, 1)
        if isinstance(entry, dict)
    ]


def _describe_keyframe_value(value: Any) -> str:
    """The offending value quoted in a keyframe error.

    Formatted the way sogni-client formats it, so both SDKs raise byte-identical
    messages for the same request.
    """

    if value is None:
        return "nothing"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "an array"
    return "an object"


def _is_minimax_h3_prism_extend_request(params: dict[str, Any]) -> bool:
    """True when a MiniMax H3 Prism or Singularity V3 request opts into video extension.

    Requires ``referenceVideo`` alongside an explicit ``extendOutput`` so
    existing Prism and Singularity V3 R2V callers passing bare ``referenceVideo``
    keep the numbered ``referenceVideo1`` slot unchanged. Mirrors the TypeScript
    ``isMinimaxH3PrismExtendRequest``.
    """

    return (
        (
            is_minimax_h3_prism_model(params["modelId"])
            or is_minimax_h3_singularity_v3_model(params["modelId"])
        )
        and bool(params.get("referenceVideo"))
        and params.get("extendOutput") is not None
    )


def _minimax_h3_extend_model_label(model_id: str) -> str:
    return (
        "MiniMax H3 Singularity V3"
        if is_minimax_h3_singularity_v3_model(model_id)
        else "MiniMax H3 Prism"
    )


def _validate_h3_extend_output(params: dict[str, Any]) -> None:
    extend_output = params.get("extendOutput")
    if extend_output is None:
        return
    if not params.get("referenceVideo") or not is_minimax_h3_extend_model(params["modelId"]):
        raise _api_error(
            "extendOutput applies only to a MiniMax H3 video extension: a referenceVideo on a model that extends (isMinimaxH3ExtendModel)."
        )
    if extend_output not in _MINIMAX_H3_EXTEND_OUTPUTS:
        raise _api_error(
            "extendOutput must be 'extended' (the source and the new footage as one video) or 'continuation' (the new footage alone)."
        )


def _validate_video_keyframes(params: dict[str, Any]) -> None:
    """MiniMax H3 intermediate ``keyframes`` shape check.

    Only the H3 i2v, flf2v, Sound to Video (ia2v, flfa2v, a2v) and Reference to
    Video (r2v) ids accept keyframes (``is_minimax_h3_keyframe_model``), and an
    empty list means none.
    Like the ``contextImages`` check, this runs before the external-API families
    return early, so no vendor model can carry keyframes past it. Frame indices
    are checked by ``_apply_h3_keyframes`` once the frame count is resolved.
    """

    keyframes = params.get("keyframes")
    if keyframes is None or (isinstance(keyframes, list) and not keyframes):
        return
    if _is_minimax_h3_prism_extend_request(params):
        raise _api_error(
            f"{_minimax_h3_extend_model_label(params['modelId'])} video extension does not support keyframes."
        )
    if not is_minimax_h3_keyframe_model(params["modelId"]):
        raise _api_error(
            "keyframes is supported only by the MiniMax H3 image-to-video, first/last-frame, "
            "Sound to Video and Reference to Video workflows (i2v, flf2v, ia2v, flfa2v, a2v "
            f"and r2v model ids); {params['modelId']} does not accept keyframes."
        )
    if not isinstance(keyframes, list):
        raise _api_error("keyframes must be an array of { image, frameIndex } entries.")
    if len(keyframes) > MINIMAX_H3_MAX_KEYFRAMES:
        raise _api_error(
            f"keyframes accepts at most {MINIMAX_H3_MAX_KEYFRAMES} entries (got {len(keyframes)})."
        )
    for index, entry in enumerate(keyframes):
        image = entry.get("image") if isinstance(entry, dict) else None
        if not image:
            raise _api_error(f"keyframes[{index}].image is required.")


def _keyframe_edge_hint(model_id: str, frames: int) -> str:
    """What a keyframe error suggests when a caller aims at frame 0 or the last
    frame. Only workflows with first/last-frame inputs can show those frames;
    ia2v has a first frame only, and a2v and r2v have neither.
    """

    workflow = get_video_workflow_type(model_id)
    if workflow in ("i2v", "flf2v", "flfa2v"):
        return "use referenceImage and referenceImageEnd for the first and last frames"
    if workflow == "ia2v":
        return (
            "use referenceImage for the first frame, and the last frame "
            f"({frames - 1}) cannot be pinned"
        )
    return f"frames 0 and {frames - 1} cannot be pinned"


def _apply_h3_keyframes(
    key_frame: dict[str, Any],
    params: dict[str, Any],
    frames_duration: float | None = None,
) -> None:
    """Check keyframe frame indices against the resolved frame count and write
    ``hasKeyframeImage<i+1>`` for every entry plus ``keyframeFrameIndices`` in the
    same order. ``_validate_video_keyframes`` has already checked the model and
    the entries.

    ``key_frame`` is the request's ``keyFrames[0]`` record, not a keyframe
    image. ``frames_duration`` is the caller's ``duration`` when the frame count
    was resolved from it, so a frame error can say which count that duration
    snapped to.
    """

    slots = _video_keyframe_slots(params)
    if not slots:
        return
    frames = key_frame.get("frames")
    if frames is None:
        raise _api_error("keyframes need the video length: pass frames or duration.")
    last_index = frames - 2
    video = (
        f"a {frames}-frame video"
        if frames_duration is None
        else f"the {frames}-frame video that duration "
        f"{_js_number_string(frames_duration)} resolves to"
    )
    used: set[int] = set()
    for slot, _image, frame_index in slots:
        if (
            isinstance(frame_index, bool)
            or not isinstance(frame_index, int)
            or not 1 <= frame_index <= last_index
        ):
            # Explain the edge frames only when the caller aimed at one of them.
            # A bool is never 0 on the JavaScript side.
            anchor_hint = (
                f"; {_keyframe_edge_hint(params['modelId'], frames)}"
                if not isinstance(frame_index, bool) and frame_index in (0, frames - 1)
                else ""
            )
            raise _api_error(
                f"keyframes[{slot - 1}].frameIndex must be an integer between 1 and {last_index} "
                f"for {video} (got {_describe_keyframe_value(frame_index)}){anchor_hint}."
            )
        if frame_index in used:
            raise _api_error(
                f"keyframes must use different frames; frame {frame_index} is used twice."
            )
        used.add(frame_index)
    for slot, _image, _frame_index in slots:
        key_frame[f"hasKeyframeImage{slot}"] = True
    key_frame["keyframeFrameIndices"] = [frame_index for _slot, _image, frame_index in slots]


def _validate_h3_params(params: dict[str, Any]) -> None:
    if not is_minimax_h3_model(params["modelId"]):
        return
    if params.get("fps") is not None and params["fps"] != 24:
        raise _api_error("MiniMax H3 fps is fixed at 24. Omit fps or set it to 24.")
    # FastH3 Reference ends in ``_turbo`` but is distilled to 8 steps, so it is
    # neither a 4-step Turbo id nor a Balanced one. Prism and Singularity V3
    # recipes are 8 steps too.
    is_fasth3_reference = is_minimax_h3_fasth3_reference_model(params["modelId"])
    is_prism = is_minimax_h3_prism_model(params["modelId"])
    is_singularity_v3 = is_minimax_h3_singularity_v3_model(params["modelId"])
    is_turbo = is_minimax_h3_turbo_model(params["modelId"])
    is_balanced = is_minimax_h3_balanced_model(params["modelId"])
    if is_minimax_h3_control_model(params["modelId"]):
        expected_steps = 40
    else:
        expected_steps = (
            8
            if is_fasth3_reference or is_prism or is_singularity_v3
            else 4
            if is_turbo
            else 8
            if is_balanced
            else 20
        )
    if params.get("steps") is not None and params["steps"] != expected_steps:
        suffix = (
            " FastH3 Reference"
            if is_fasth3_reference
            else " Singularity V3"
            if is_singularity_v3
            else " Prism"
            if is_prism
            else " Turbo"
            if is_turbo
            else " Balanced"
            if is_balanced
            else ""
        )
        raise _api_error(f"MiniMax H3{suffix} steps are fixed at {expected_steps}.")
    if params.get("guidance") is not None and params["guidance"] != 1:
        raise _api_error("MiniMax H3 guidance is fixed at 1.")
    if str(params.get("negativePrompt") or "").strip():
        raise _api_error(
            "MiniMax H3 has no negative-prompt input. Put requested exclusions in positivePrompt."
        )
    if params.get("frames") is not None:
        frames = params["frames"]
        if (
            isinstance(frames, bool)
            or not isinstance(frames, int)
            or not MINIMAX_H3_MIN_FRAMES <= frames <= MINIMAX_H3_MAX_FRAMES
            or (frames - MINIMAX_H3_BASE_FRAMES) % MINIMAX_H3_FRAME_STEP
        ):
            raise _api_error("MiniMax H3 frames must be 124 + n*17 in the inclusive range 124-362.")
    if (params.get("width") is None) != (params.get("height") is None):
        raise _api_error("MiniMax H3 width and height must be provided together.")
    if params.get("width") is not None:
        width, height = params["width"], params["height"]
        if (
            isinstance(width, bool)
            or isinstance(height, bool)
            or not isinstance(width, int)
            or not isinstance(height, int)
            or width < MINIMAX_H3_DIMENSION_STEP
            or height < MINIMAX_H3_DIMENSION_STEP
            or width > MINIMAX_H3_MAX_DIMENSION
            or height > MINIMAX_H3_MAX_DIMENSION
            or width % MINIMAX_H3_DIMENSION_STEP
            or height % MINIMAX_H3_DIMENSION_STEP
            or width * height > MINIMAX_H3_MAX_PIXELS
        ):
            raise _api_error(
                "MiniMax H3 dimensions must use a 32px grid, stay at or below 1344px per axis, and fit within 1,032,192 pixels."
            )
    # The worker derives the audio window from frames/24, so a caller-sent
    # audioDuration would be ignored.
    if params.get("audioDuration") is not None:
        raise _api_error(
            "MiniMax H3 has no audioDuration input. Set frames or duration; the uploaded audio is trimmed to the video length."
        )
    audio_start = params.get("audioStart")
    if is_minimax_h3_audio_guide_model(params["modelId"]):
        workflow = get_video_workflow_type(params["modelId"])
        if params.get("generateAudio") is False:
            raise _api_error(
                f"MiniMax H3 {workflow} output always carries the uploaded audio. Omit generateAudio or set it to true."
            )
        if audio_start is not None and (
            isinstance(audio_start, bool)
            or not isinstance(audio_start, (int, float))
            or not math.isfinite(audio_start)
            or audio_start < 0
        ):
            raise _api_error(
                f"MiniMax H3 {workflow} audioStart must be a number of seconds, 0 or greater."
            )
    elif audio_start is not None:
        raise _api_error(
            "audioStart is supported only by the MiniMax H3 FastH3 audio-guide workflows (minimax-h3-fastvideo-int8_ia2v_turbo, minimax-h3-fastvideo-int8_flfa2v_turbo, minimax-h3-fastvideo-int8_a2v_turbo and their _2stage ids)."
        )


_VIDEO_UPSCALE_RESOLUTIONS = (1080, 1440)
_RELAY_VSR_RESOLUTIONS = (1080, 1440, 2160)
_VIDEO_UPSCALE_TIMING_ERROR = (
    "Omit the source timing, or supply the source video’s exact frame count and frame rate."
)


def _validate_video_upscale_timing(params: dict[str, Any]) -> int | None:
    """Upscale source timing is optional, as in the JS SDK's ``validateVideoUpscaleTiming``.

    The server probes the uploaded video and adopts its exact frame count and
    frame rate when they are omitted (``None`` counts as omitted); values a
    caller does send must describe the source. Returns the frame count the
    caller supplied or implied through ``duration``, else ``None``. Unlike
    JavaScript's ``Number()``, a string or boolean fps is refused rather than
    coerced.

    These are sanity checks only. The client sets no maximum frame count or
    clip length: the server's admission check is the one place that limit
    lives, and it refuses a source that is too long with a clear error.
    """

    fps = params.get("fps")
    if fps is not None and not (_is_finite_number(fps) and 1 <= fps <= 60):
        raise ValueError(_VIDEO_UPSCALE_TIMING_ERROR)
    frames: Any = params.get("frames")
    if frames is None and params.get("duration") is not None:
        # A duration identifies the source's frames only together with its exact rate.
        if fps is None:
            raise ValueError(_VIDEO_UPSCALE_TIMING_ERROR)
        product = _js_number(params.get("duration")) * fps
        frames = math.floor(product + 0.5) if math.isfinite(product) else math.nan
    if frames is None:
        return None
    if not _is_finite_number(frames) or not float(frames).is_integer() or frames < 1:
        raise ValueError(_VIDEO_UPSCALE_TIMING_ERROR)
    return int(frames)


def _validate_video_upscale_params(params: dict[str, Any]) -> tuple[int, int | None]:
    """FlashVSR and RelayVSR request checks, in the JS SDK's order and with its messages.

    Returns the delivery resolution on the shorter edge and the source frame
    count, or ``None`` when the caller left the source timing to the server.
    The JS SDK throws a plain ``Error`` here, which this port raises as
    ``ValueError``.
    """

    relay_vsr = is_relay_vsr_model(params.get("modelId", ""))
    upscaler = "RelayVSR" if relay_vsr else "FlashVSR"
    if relay_vsr:
        for field in ("detailPreference", "processingSpeed", "seed"):
            if params.get(field) is not None:
                raise ValueError(f"RelayVSR has no {field}.")
    else:
        for field, allowed in (
            ("detailPreference", ("stable", "sharper")),
            ("processingSpeed", ("stable", "faster")),
        ):
            if params.get(field) is not None and params[field] not in allowed:
                raise ValueError(f"FlashVSR {field} must be {allowed[0]} or {allowed[1]}.")
        # -1 is the platform-wide random seed, which the worker resolves.
        seed = params.get("seed")
        if seed is not None and (
            not _is_finite_number(seed) or int(seed) != seed or not -1 <= seed <= 4294967295
        ):
            raise ValueError(
                "FlashVSR seed must be -1 (random) or an integer from 0 through 4294967295."
            )
    resolution: Any = params.get("upscaleResolution")
    if resolution is None:
        width, height = _js_number(params.get("width")), _js_number(params.get("height"))
        resolution = math.nan if math.isnan(width) or math.isnan(height) else min(width, height)
    if relay_vsr:
        if resolution not in _RELAY_VSR_RESOLUTIONS:
            raise ValueError("Choose 1080p, 1440p or 2160p for RelayVSR video upscaling.")
        # The source is unknown here, so only a size the caller sends can be checked.
        sizes = (_js_number(params.get("width")), _js_number(params.get("height")))
        if max((size for size in sizes if not math.isnan(size)), default=0) > 3840:
            raise ValueError("RelayVSR output can be at most 3840 pixels on its long edge.")
    elif resolution not in _VIDEO_UPSCALE_RESOLUTIONS:
        raise ValueError("Choose 1080p or 1440p for video upscaling.")
    if not params.get("referenceVideo"):
        raise ValueError(f"{upscaler} requires an uploaded referenceVideo.")
    frames = _validate_video_upscale_timing(params)
    if any(
        prompt is not None and str(prompt).strip(_JS_WHITESPACE)
        for prompt in (params.get("positivePrompt"), params.get("negativePrompt"))
    ):
        raise ValueError(f"{upscaler} is promptless.")
    if (
        params.get("teacacheThreshold") is not None
        or _js_truthy(params.get("trimEndFrame"))
        or _js_truthy(params.get("controlNet"))
        or params.get("videoStart") is not None
        or _js_length(params.get("referenceVideoUrls"))
        or _js_length(params.get("referenceImageUrls"))
        or _js_length(params.get("referenceAudioUrls"))
        or _js_truthy(params.get("referenceFileUrl"))
        or _js_truthy(params.get("referenceLinkUrl"))
        or params.get("generateAudio") is False
    ):
        raise ValueError(
            "Video upscaling preserves the complete source video and its audio; "
            "generation controls are unsupported."
        )
    number_of_media = params.get("numberOfMedia")
    if not (_is_finite_number(number_of_media) and number_of_media == 1):
        raise ValueError("Upscale one source video per project.")
    return int(resolution), frames


def _validate_h3_references(params: dict[str, Any]) -> None:
    for field in ("referenceImageUrls", "referenceVideoUrls", "referenceAudioUrls"):
        if params.get(field) is not None:
            raise _api_error(
                f"MiniMax H3 r2v does not accept {field}; pass files through the Sogni asset upload fields instead."
            )
    if _is_minimax_h3_prism_extend_request(params):
        model_label = _minimax_h3_extend_model_label(params["modelId"])
        if params.get("referenceImage"):
            raise _api_error(
                f"{model_label} video extension does not support referenceImage; pass reference images via contextImages instead."
            )
        if params.get("referenceImageEnd"):
            raise _api_error(f"{model_label} video extension does not support referenceImageEnd.")
        if params.get("referenceVideos"):
            raise _api_error(
                f"{model_label} video extension does not support numbered referenceVideos alongside the extension source video."
            )
        if params.get("referenceVideoDurations") is not None:
            raise _api_error(
                f"{model_label} video extension does not support referenceVideoDurations."
            )
        for keyframe_field in ("keyframes", "keyframeImages", "keyframeFrameIndices"):
            value = params.get(keyframe_field)
            has_keyframe_input = (
                len(value) > 0
                if isinstance(value, (list, tuple))
                else value is not None and value is not False
            )
            if has_keyframe_input:
                raise _api_error(f"{model_label} video extension does not support keyframes.")
        images = len(params.get("contextImages") or [])
        audios = len(_media_slots(params.get("referenceAudio"), params.get("referenceAudios")))
        if images > _MINIMAX_H3_MAX_REFERENCE_IMAGES:
            raise _api_error(
                f"MiniMax H3 r2v supports at most {_MINIMAX_H3_MAX_REFERENCE_IMAGES} uploaded reference images (got {images})."
            )
        if audios > _MINIMAX_H3_MAX_REFERENCE_AUDIOS:
            raise _api_error(
                f"MiniMax H3 r2v supports at most {_MINIMAX_H3_MAX_REFERENCE_AUDIOS} uploaded reference audios (got {audios})."
            )
        return
    images = bool(params.get("referenceImage")) + len(params.get("contextImages") or [])
    videos = len(_media_slots(params.get("referenceVideo"), params.get("referenceVideos")))
    audios = len(_media_slots(params.get("referenceAudio"), params.get("referenceAudios")))
    durations = params.get("referenceVideoDurations")
    # Duration hints are optional client-side preflight metadata. When present,
    # validate them early; when omitted, Socket probes the uploaded media and
    # overwrites any claimed values before pricing and admission.
    if durations is not None:
        if not isinstance(durations, list) or len(durations) != videos:
            raise _api_error(
                f"MiniMax H3 r2v referenceVideoDurations must contain one entry for each uploaded reference video (expected {videos})."
            )
        total = 0.0
        for index, duration in enumerate(durations):
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not math.isfinite(duration)
                or duration < 1.95
                or duration > 15.05
            ):
                raise _api_error(
                    f"MiniMax H3 r2v referenceVideoDurations[{index}] must be between 2 and 15 seconds."
                )
            total += duration
        if total > 15.05:
            raise _api_error(
                f"MiniMax H3 r2v reference videos may total at most 15 seconds (got {total:g})."
            )
    for count, maximum, label in (
        (images, _MINIMAX_H3_MAX_REFERENCE_IMAGES, "reference images"),
        (videos, _MINIMAX_H3_MAX_REFERENCE_VIDEOS, "reference videos"),
        (audios, _MINIMAX_H3_MAX_REFERENCE_AUDIOS, "reference audios"),
    ):
        if count > maximum:
            raise _api_error(
                f"MiniMax H3 r2v supports at most {maximum} uploaded {label} (got {count})."
            )
    if images + videos + audios > _MINIMAX_H3_MAX_REFERENCE_FILES:
        raise _api_error(
            f"MiniMax H3 r2v supports at most 12 reference files in total (got {images + videos + audios}: {images} image, {videos} video, {audios} audio)."
        )
    if images + videos < 1:
        raise _api_error(
            "MiniMax H3 r2v needs at least one uploaded visual reference. Attach an image through referenceImage/contextImages or a video through referenceVideo/referenceVideos."
        )


def _validate_seedance_flash_size(params: dict[str, Any]) -> None:
    model_id = params.get("modelId", params.get("model"))
    width, height = params.get("width"), params.get("height")
    if model_id in {
        "seedance-2-5-flash",
        "seedance-2-5-flash-uncensored",
    }:
        if width and height and float(width) * float(height) >= (1280 * 720 + 1920 * 1080) / 2:
            raise _api_error("Seedance 2.5 Flash supports 480p and 720p.")
        return
    # Seedance 2.6 has no 480p tier; 2.6 Flash renders 480p, 720p and 1080p
    # but no 4K. The bands are by area, at the same midpoints the server uses.
    if not is_seedance26_model(model_id) or not (width and height):
        return
    pixels = float(width) * float(height)
    is_sub_720p = pixels < (854 * 480 + 1280 * 720) / 2
    if model_id in {"seedance-2-6-flash", "seedance-2-6-flash-uncensored"}:
        if pixels >= (1920 * 1080 + 3840 * 2160) / 2:
            raise _api_error("Seedance 2.6 Flash supports 480p, 720p, and 1080p.")
    elif is_sub_720p:
        raise _api_error("Seedance 2.6 supports 720p, 1080p, and 4K.")


def _validate_seedance_draft_fields(params: dict[str, Any]) -> None:
    draft = params.get("seedanceDraft")
    job_id = params.get("seedanceDraftJobId")
    if "seedanceDraft" in params and not isinstance(draft, bool):
        raise _api_error("seedanceDraft must be a boolean.")
    if "seedanceDraftJobId" in params and (not isinstance(job_id, str) or not job_id.strip()):
        raise _api_error("seedanceDraftJobId must be the Sogni job id of a Seedance 2.5 draft.")
    if "seedanceDraftFinalResolution" in params:
        resolution = params["seedanceDraftFinalResolution"]
        if not isinstance(resolution, str) or resolution not in {"1080p", "4k"}:
            raise _api_error("seedanceDraftFinalResolution must be 1080p or 4k.")
        if "seedanceDraftJobId" not in params:
            raise _api_error("seedanceDraftFinalResolution requires seedanceDraftJobId.")
    if draft is not True and "seedanceDraftJobId" not in params:
        return
    draft_model = str(params.get("modelId", params.get("model", "")))
    if not is_seedance25_model(draft_model) or draft_model in {
        "seedance-2-5-flash",
        "seedance-2-5-flash-uncensored",
    }:
        raise _api_error("Seedance draft mode is supported only by Seedance 2.5.")
    if draft is True and "seedanceDraftJobId" in params:
        raise _api_error(
            "seedanceDraft and seedanceDraftJobId are mutually exclusive: create a draft, or finalize one."
        )


def _validate_seedance_draft_finalize(params: dict[str, Any]) -> None:
    if "seedanceDraftJobId" not in params:
        return
    inherited = [
        ("referenceImage", bool(params.get("referenceImage"))),
        ("referenceImageEnd", bool(params.get("referenceImageEnd"))),
        ("referenceImageUrls", bool(params.get("referenceImageUrls"))),
        ("referenceVideo", bool(params.get("referenceVideo"))),
        ("referenceVideoUrls", bool(params.get("referenceVideoUrls"))),
        ("referenceAudio", bool(params.get("referenceAudio"))),
        ("referenceAudioUrls", bool(params.get("referenceAudioUrls"))),
        ("referenceAudioIdentity", bool(params.get("referenceAudioIdentity"))),
        *[
            (field, field in params)
            for field in (
                "duration",
                "frames",
                "ratio",
                "seed",
                "generateAudio",
                "seedanceTaskType",
            )
        ],
    ]
    sent = [name for name, present in inherited if present]
    if sent:
        raise _api_error(
            "A Seedance 2.5 finalize reuses its draft's inputs and settings; remove "
            + ", ".join(sent)
            + "."
        )
    count = params.get("numberOfMedia")
    if count is not None and (isinstance(count, bool) or count != 1):
        raise _api_error("A Seedance 2.5 finalize renders its draft once; numberOfMedia must be 1.")


def _validate_seedance_task(params: dict[str, Any]) -> None:
    task = params.get("seedanceTaskType")
    is_26 = is_seedance26_model(params["modelId"])
    supports_task_type = is_seedance25_model(params["modelId"]) or is_26
    if task is not None and task not in {"reference", "edit", "extend"}:
        raise _api_error("seedanceTaskType must be reference, edit, or extend.")
    if task is not None and not supports_task_type:
        raise _api_error("seedanceTaskType is supported only by Seedance 2.5 and 2.6.")
    if not supports_task_type:
        return
    name = "Seedance 2.6" if is_26 else "Seedance 2.5"
    image_urls = _validate_reference_array(params.get("referenceImageUrls"), "referenceImageUrls")
    video_urls = _validate_reference_array(params.get("referenceVideoUrls"), "referenceVideoUrls")
    audio_urls = _validate_reference_array(params.get("referenceAudioUrls"), "referenceAudioUrls")
    has_frames = bool(params.get("referenceImage") or params.get("referenceImageEnd"))
    has_video = bool(params.get("referenceVideo") or video_urls)
    has_loose = bool(image_urls or has_video or params.get("referenceAudio") or audio_urls)
    if task is None and has_loose:
        raise _api_error(f"{name} loose-reference requests require seedanceTaskType.")
    if task is not None and has_frames:
        raise _api_error(
            f"seedanceTaskType is for {name} loose-reference, edit, or extend requests; omit it for first/last-frame generation."
        )
    if task in {"edit", "extend"} and not has_video:
        raise _api_error(f"{name} {task} requires at least one reference video.")
    if task == "reference" and not has_loose:
        raise _api_error(
            f"{name} reference requires at least one loose image, video, or audio reference."
        )


def _validate_wan3_references(params: dict[str, Any]) -> None:
    is_enhanced = is_wan3_enhanced_model(params["modelId"])
    images = _validate_reference_array(params.get("referenceImageUrls"), "referenceImageUrls")
    videos = _validate_reference_array(params.get("referenceVideoUrls"), "referenceVideoUrls")
    audios = _validate_reference_array(params.get("referenceAudioUrls"), "referenceAudioUrls")
    for field in ("referenceFileUrl", "referenceLinkUrl"):
        value = params.get(field)
        if value is not None and (
            not isinstance(value, str) or not value.strip().startswith("https://")
        ):
            raise _api_error(f"{field} must be a valid public HTTPS URL.")
    if params.get("referenceFileUrl") and params.get("referenceLinkUrl"):
        raise _api_error("Wan 3 accepts either one reference file or one reference link, not both.")
    if is_enhanced and (params.get("referenceFileUrl") or params.get("referenceLinkUrl")):
        raise _api_error("Wan 3.0 Enhanced does not accept document or webpage references.")
    # The legacy watermark parameter is deprecated and ignored for Wan.
    if params.get("promptExtend") is not None and not isinstance(params["promptExtend"], bool):
        raise _api_error("Wan 3 promptExtend must be a boolean.")
    # smartDuration is retired. It let Wan 3 choose 2-30s AFTER admission, so the
    # quote had to reserve the 30-second maximum for a render that usually came
    # back far shorter - and the Wan 3 Enhanced launch credit settled against that
    # reserved ceiling rather than the delivered video. Send an explicit duration,
    # which covers the identical range and is charged exactly as quoted.
    # The server rejects it too; this only fails faster and closer to the caller.
    if params.get("smartDuration") is not None:
        raise _api_error(
            "Wan 3 smartDuration has been retired. Send an explicit duration between 2 and 30 seconds instead."
        )
    if params.get("fps") is not None and params["fps"] != 30:
        raise _api_error("Wan 3 output is fixed at 30 fps.")
    if params.get("ratio") is not None and params["ratio"] not in {
        "adaptive",
        "16:9",
        "4:3",
        "1:1",
        "3:4",
        "9:16",
    }:
        raise _api_error("Wan 3 ratio must be adaptive, 16:9, 4:3, 1:1, 3:4, or 9:16.")
    if params.get("referenceAudioIdentity") or params.get("referenceMask"):
        raise _api_error("Wan 3 does not support audio-identity or mask inputs.")
    if params.get("seed") is not None and (
        isinstance(params["seed"], bool)
        or not isinstance(params["seed"], int)
        or not 0 <= params["seed"] <= 2_147_483_647
    ):
        raise _api_error("Wan 3 seed must be an integer from 0 through 2147483647.")
    video_count = bool(params.get("referenceVideo")) + len(videos)
    audio_count = bool(params.get("referenceAudio")) + len(audios)
    has_frames = bool(params.get("referenceImage") or params.get("referenceImageEnd"))
    has_document = bool(params.get("referenceFileUrl") or params.get("referenceLinkUrl"))
    has_loose = bool(images or video_count or audio_count or has_document)
    if not is_enhanced and params.get("referenceImageEnd") and not params.get("referenceImage"):
        raise _api_error("Wan 3 last-frame generation requires a first-frame referenceImage.")
    if has_frames and has_loose:
        raise _api_error(
            "Wan 3 first/last-frame anchors cannot be combined with loose media, file, or link references."
        )
    if len(images) > 10:
        raise _api_error("Wan 3 supports at most 10 reference images.")
    if video_count > 5:
        raise _api_error("Wan 3 supports at most 5 reference videos.")
    if audio_count > 5:
        raise _api_error("Wan 3 supports at most 5 reference audio clips.")
    if not str(params.get("positivePrompt") or "").strip() and not has_frames and not has_loose:
        raise _api_error("Wan 3 requires a prompt or at least one media, file, or link input.")


def _validate_happywan_references(params: dict[str, Any]) -> None:
    images = _validate_reference_array(params.get("referenceImageUrls"), "referenceImageUrls")
    videos = _validate_reference_array(params.get("referenceVideoUrls"), "referenceVideoUrls")
    audios = _validate_reference_array(params.get("referenceAudioUrls"), "referenceAudioUrls")
    if params.get("referenceFileUrl") is not None or params.get("referenceLinkUrl") is not None:
        raise _api_error("HappyWan does not support document or webpage references.")
    if params.get("seedanceTaskType") is not None:
        raise _api_error("Use referenceTaskType instead of seedanceTaskType for HappyWan.")
    if params.get("smartDuration") is not None:
        raise _api_error(
            "HappyWan does not support smartDuration. Send an explicit duration between 2 and 45 seconds instead."
        )
    if params.get("fps") is not None and params["fps"] != 24:
        raise _api_error("HappyWan output is fixed at 24 fps.")
    if params.get("ratio") is not None and params["ratio"] not in {
        "adaptive",
        "21:9",
        "16:9",
        "4:3",
        "1:1",
        "3:4",
        "9:16",
    }:
        raise _api_error("HappyWan ratio must be adaptive, 21:9, 16:9, 4:3, 1:1, 3:4, or 9:16.")
    if params.get("referenceAudioIdentity") or params.get("referenceMask"):
        raise _api_error("HappyWan does not support audio-identity or mask inputs.")
    if params.get("seed") is not None and (
        isinstance(params["seed"], bool)
        or not isinstance(params["seed"], int)
        or not 0 <= params["seed"] <= 2_147_483_647
    ):
        raise _api_error("HappyWan seed must be an integer from 0 through 2147483647.")
    task = params.get("referenceTaskType")
    if task is not None and task not in {"reference", "edit", "extend"}:
        raise _api_error("referenceTaskType must be reference, edit, or extend.")
    video_count = bool(params.get("referenceVideo")) + len(videos)
    audio_count = bool(params.get("referenceAudio")) + len(audios)
    has_frames = bool(params.get("referenceImage") or params.get("referenceImageEnd"))
    has_loose = bool(images or video_count or audio_count)
    total_loose = len(images) + video_count + audio_count
    if has_frames and has_loose:
        raise _api_error(
            "HappyWan first/last-frame anchors cannot be combined with loose image, video, or audio references."
        )
    if task is not None and has_frames:
        raise _api_error(
            "referenceTaskType is for HappyWan loose-reference, edit, or extend requests; omit it for first/last-frame generation."
        )
    if task in {"edit", "extend"} and video_count == 0:
        raise _api_error(f"HappyWan {task} requires at least one reference video.")
    if task == "reference" and not has_loose:
        raise _api_error(
            "HappyWan reference requires at least one loose image, video, or audio reference."
        )
    if len(images) > 50:
        raise _api_error("HappyWan supports at most 50 reference images.")
    if video_count > 10:
        raise _api_error("HappyWan supports at most 10 reference videos.")
    if audio_count > 10:
        raise _api_error("HappyWan supports at most 10 reference audio clips.")
    if total_loose > 70:
        raise _api_error("HappyWan supports at most 70 total reference assets.")
    if not str(params.get("positivePrompt") or "").strip() and not has_frames and not has_loose:
        raise _api_error("HappyWan requires a prompt or at least one media input.")


ForecastCacheMode = Literal["off", "conservative", "standard"]
FORECAST_CACHE_MODES: tuple[ForecastCacheMode, ...] = ("off", "conservative", "standard")


def _validate_forecast_cache(value: Any, model_id: str | None = None) -> ForecastCacheMode | None:
    """Validate optional MiniMax H3 ForecastCache preset (``'off' | 'conservative' | 'standard'``).

    Omitted (``None``) stays ``None`` so existing callers remain byte-for-byte compatible.
    ``'off'`` is accepted on every model; ``'conservative'`` and ``'standard'`` require a
    supported MiniMax H3 Standard (20-step) or ControlNet (40-step) model.
    """

    if value is None:
        return None
    if not isinstance(value, str) or value not in FORECAST_CACHE_MODES:
        raise _api_error("forecastCache must be 'off', 'conservative', or 'standard'")
    if value != "off" and model_id and not is_minimax_h3_forecast_cache_model(model_id):
        raise _api_error(
            f"forecastCache '{value}' is only supported on MiniMax H3 Standard (20-step) "
            "and MiniMax H3 Control (40-step) models"
        )
    return value  # type: ignore[return-value]


_PIXVERSE_RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "2:3", "3:2", "21:9")


def _validate_pixverse_references(params: dict[str, Any]) -> None:
    """Check PixVerse V7 inputs before uploading any assets."""

    def reference_urls(field: str) -> list[str]:
        # Match Socket's trim and blank filtering without rewriting the wire URLs.
        urls = _validate_reference_array(params.get(field), field)
        return [trimmed for url in urls if (trimmed := url.strip(_JS_WHITESPACE))]

    images = reference_urls("referenceImageUrls")
    videos = reference_urls("referenceVideoUrls")
    audios = reference_urls("referenceAudioUrls")
    if params.get("referenceImageEnd"):
        raise _api_error(
            "PixVerse V7 does not support referenceImageEnd (end-frame / first-last-frame)."
        )
    if params.get("referenceFileUrl") is not None or params.get("referenceLinkUrl") is not None:
        raise _api_error("PixVerse V7 does not support document or webpage references.")
    if params.get("seedanceTaskType") is not None:
        raise _api_error("PixVerse V7 does not support seedanceTaskType.")
    if params.get("smartDuration") is not None:
        raise _api_error(
            "PixVerse V7 does not support smartDuration. Send an explicit whole-integer duration between 3 and 60 seconds instead."
        )
    if params.get("fps") is not None and params["fps"] != 24:
        raise _api_error("PixVerse V7 output is fixed at 24 fps.")
    duration = params.get("duration")
    if duration is not None and (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not float(duration).is_integer()
        or not 3 <= duration <= 60
    ):
        raise _api_error("PixVerse V7 duration must be a whole integer between 3 and 60 seconds.")
    generate_audio = params.get("generateAudio")
    if generate_audio is not None and not isinstance(generate_audio, bool):
        raise _api_error("PixVerse V7 generateAudio must be a boolean.")
    if params.get("referenceAudioIdentity") or params.get("referenceMask"):
        raise _api_error("PixVerse V7 does not support audio-identity or mask inputs.")
    seed = params.get("seed")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int) or not -1 <= seed <= 2_147_483_647
    ):
        raise _api_error(
            "PixVerse V7 seed must be -1 (random) or an integer from 0 through 2147483647."
        )
    image_count = bool(params.get("referenceImage")) + len(images)
    video_count = bool(params.get("referenceVideo")) + len(videos)
    audio_count = bool(params.get("referenceAudio")) + len(audios)
    total = image_count + video_count + audio_count
    if image_count > 30:
        raise _api_error("PixVerse V7 supports at most 30 reference images.")
    if video_count > 5:
        raise _api_error("PixVerse V7 supports at most 5 reference videos.")
    if audio_count > 5:
        raise _api_error("PixVerse V7 supports at most 5 reference audio clips.")
    if total > 40:
        raise _api_error("PixVerse V7 supports at most 40 total reference assets.")
    if params.get("referenceImage") and (images or video_count or audio_count):
        raise _api_error("PixVerse V7 cannot combine a start-frame image with Fusion references.")
    if params.get("ratio") is not None and params["ratio"] not in _PIXVERSE_RATIOS:
        raise _api_error(f"PixVerse V7 ratio must be one of {', '.join(_PIXVERSE_RATIOS)}.")
    prompt = params.get("positivePrompt")
    if not isinstance(prompt, str):
        prompt = ""
    # Socket checks JavaScript string length (UTF-16 code units) before trimming.
    if len(prompt.encode("utf-16-le", "surrogatepass")) // 2 > 20_000:
        raise _api_error("PixVerse V7 prompt must be 20000 characters or fewer.")
    audio_only = audio_count > 0 and image_count == video_count == 0
    if not audio_only and not prompt.strip(_JS_WHITESPACE):
        raise _api_error(
            "PixVerse V7 requires a non-empty prompt unless audio-only Fusion is used."
        )
    for kind, urls in (("videos", videos), ("audio clips", audios)):
        if len(set(urls)) != len(urls):
            raise _api_error(f"PixVerse V7 reference {kind} must not contain duplicate URLs.")


def _validate_video_export_options(params: dict[str, Any]) -> None:
    """Video export options: a supported container and separate final-frame image."""

    output_format = params.get("outputFormat")
    return_last_frame = params.get("returnLastFrame")
    # Seedance 2.6 shares Seedance 2.5's MOV output and last-frame export.
    is_25 = is_seedance25_model(params["modelId"]) or is_seedance26_model(params["modelId"])
    is_happywan = is_happywan_model(params["modelId"])
    if output_format is not None and output_format not in {"mp4", "mov"}:
        raise _api_error("Video outputFormat must be mp4 or mov.")
    if output_format == "mov" and not (is_25 or is_happywan):
        raise _api_error("MOV output is supported only by Seedance 2.5 and 2.6, and HappyWan.")
    if return_last_frame is not None and not isinstance(return_last_frame, bool):
        raise _api_error("returnLastFrame must be a boolean.")
    if return_last_frame is True and not (
        is_25 or is_minimax_h3_model(params["modelId"]) or is_happywan
    ):
        raise _api_error(
            "Last-frame export is supported only by Seedance 2.5 and 2.6, MiniMax H3, and HappyWan."
        )


def _validate_video_assets(params: dict[str, Any]) -> None:
    model_id = params["modelId"]
    # Other models have always ignored this field here, so only PixVerse V7 checks and sends it.
    selector = params.get("promptExtendModel")
    if selector is not None and is_pixverse_model(model_id):
        if not isinstance(selector, str) or not selector.strip(_JS_WHITESPACE):
            raise _api_error("promptExtendModel must be a non-empty string when provided.")
        if selector.strip(_JS_WHITESPACE) == "vendor":
            raise _api_error(
                f'promptExtendModel: "vendor" is not supported for {model_id}. '
                'Use promptExtend: true with promptExtendModel: "sogni" (or omit promptExtendModel) '
                "for Sogni Screenwriter expansion."
            )
    _validate_video_export_options(params)
    if params.get("referenceTaskType") is not None and not is_happywan_model(model_id):
        raise _api_error("referenceTaskType is supported only by HappyWan and HappyWan Prime.")
    _validate_seedance_draft_fields(params)
    _validate_seedance_draft_finalize(params)
    _validate_h3_extend_output(params)
    for field in ("contextImages", "referenceVideos", "referenceAudios"):
        value = params.get(field)
        if value is not None and (not isinstance(value, list) or any(not item for item in value)):
            raise _api_error(f"{field} must be an array without empty entries.")
        if value is not None and not is_minimax_h3_reference_model(model_id):
            raise _api_error(f"{field} is supported only by MiniMax H3 r2v models.")
    _validate_video_keyframes(params)
    align_audio = params.get("alignReferenceVideoAudio")
    if align_audio is not None and not isinstance(align_audio, bool):
        raise _api_error("alignReferenceVideoAudio must be a boolean.")
    if align_audio and (
        not is_minimax_h3_reference_model(model_id)
        or _is_minimax_h3_prism_extend_request(params)
        or not _media_slots(params.get("referenceVideo"), params.get("referenceVideos"))
    ):
        raise _api_error(
            "alignReferenceVideoAudio requires an uploaded MiniMax H3 r2v reference video."
        )
    if params.get("referenceVideoDurations") is not None and not is_minimax_h3_reference_model(
        model_id
    ):
        raise _api_error("referenceVideoDurations is supported only by MiniMax H3 r2v models.")
    if is_happyhorse_model(model_id):
        raise _api_error(HAPPYHORSE_RETIRED_MESSAGE)
    if is_happywan_model(model_id):
        _validate_happywan_references(params)
        return
    if is_pixverse_model(model_id):
        _validate_pixverse_references(params)
        return
    images = _validate_reference_array(params.get("referenceImageUrls"), "referenceImageUrls")
    videos = _validate_reference_array(params.get("referenceVideoUrls"), "referenceVideoUrls")
    audios = _validate_reference_array(params.get("referenceAudioUrls"), "referenceAudioUrls")
    if is_wan3_model(model_id):
        _validate_wan3_references(params)
        return
    if is_seedance_model(model_id):
        _validate_seedance_flash_size(params)
        _validate_seedance_task(params)
        image_count = (
            bool(params.get("referenceImage")) + bool(params.get("referenceImageEnd")) + len(images)
        )
        video_count = bool(params.get("referenceVideo")) + len(videos)
        audio_count = bool(
            params.get("referenceAudio") or params.get("referenceAudioIdentity")
        ) + len(audios)
        try:
            image_max, video_max, audio_max, total_max = _SEEDANCE_REFERENCE_LIMITS[model_id]
        except KeyError as error:
            raise _api_error(
                f'Unknown Seedance model "{model_id}"; no reference-asset limits are defined for it.'
            ) from error
        if image_count > image_max:
            raise _api_error(f"{model_id} supports at most {image_max} image assets.")
        if video_count > video_max:
            raise _api_error(f"{model_id} supports at most {video_max} video assets.")
        if audio_count > audio_max:
            raise _api_error(f"{model_id} supports at most {audio_max} audio assets.")
        if image_count + video_count + audio_count > total_max:
            raise _api_error(f"{model_id} supports at most {total_max} total asset files.")
        if (
            not is_seedance25_model(model_id)
            and not is_seedance26_model(model_id)
            and audio_count
            and not image_count
            and not video_count
        ):
            raise _api_error(
                "Seedance audio references require at least one image or video reference."
            )
        return
    if is_minimax_h3_reference_model(model_id):
        _validate_h3_references(params)
    elif (
        # Any supplied array counts, an empty one included: `[]` is truthy in JS.
        any(
            params.get(field) is not None
            for field in ("referenceImageUrls", "referenceVideoUrls", "referenceAudioUrls")
        )
        or params.get("referenceFileUrl")
        or params.get("referenceLinkUrl")
    ):
        raise _api_error(
            "External reference URLs are supported only by Seedance, Wan 3, HappyWan, and PixVerse models."
        )
    workflow = get_video_workflow_type(model_id)
    if not workflow:
        return
    if workflow == "i2v" and not (params.get("referenceImage") or params.get("referenceImageEnd")):
        raise _api_error(
            "i2v workflow requires at least one of referenceImage or referenceImageEnd. Please provide this asset."
        )
    if params.get("sam2Coordinates") and workflow != "animate-replace":
        raise _api_error("sam2Coordinates is only supported for animate-replace workflows.")
    requirements = _video_asset_requirements(model_id)
    if not requirements:
        return
    for asset, requirement in requirements.items():
        present = bool(params.get(asset))
        if requirement == "required" and not present:
            raise _api_error(f"{workflow} workflow requires {asset}. Please provide this asset.")
        if requirement == "forbidden" and present:
            raise _api_error(
                f"{workflow} workflow does not support {asset}. Please remove this asset."
            )


# --- SAM 3 segmentation, Pixal3D image-to-3D, and world receipts ------------

_SAM3_IMAGE_SEGMENT_WORKFLOW_ID = SAM3_IMAGE_SEGMENT_MODEL_ID
_BIREFNET_BACKGROUND_REMOVAL_WORKFLOW_ID = BIREFNET_BACKGROUND_REMOVAL_MODEL_ID
_PIXAL3D_WORKFLOW_ID = PIXAL3D_IMAGE_TO_3D_MODEL_ID
_PIXAL3D_MULTIVIEW_WORKFLOW_ID = PIXAL3D_MULTIVIEW_IMAGE_TO_3D_MODEL_ID
_MAX_SAM3_POINTS = 32
_MAX_SAM3_BOXES = 16
_MAX_SAM3_TEXT_LENGTH = 240
_MAX_SAM3_INSTANCES = 16
# Wire contract mirror of sogni-socket `helpers/sam3Prompt.js`.
_SAM3_ROOT_KEYS = frozenset(
    {"points", "boxes", "text", "threshold", "multimask", "applyMask", "maxInstances"}
)
_SAM3_POINT_KEYS = frozenset({"x", "y", "label"})
_SAM3_BOX_KEYS = frozenset({"x0", "y0", "x1", "y1", "label"})
# Opt-in `sam3VideoPrompt` fields; a prompt without any of them is sent exactly
# as before. Mirrors `SAM3_VIDEO_OPT_IN_KEYS` in the JS SDK and `OPT_IN_KEYS` in
# sogni-socket `helpers/sam3Video.js`.
_SAM3_VIDEO_OPT_IN_KEYS = ("mask", "objects", "combine", "frames", "memory")

# Pixal3D generation options, shared by the single-view and multi-view
# workflows. Four are reduce-only because their maximum is the shipped default.
# `shapeResolution` is the exception: 1024 is the default and 1536 is the priced
# maximum-detail step. The socket and worker clamp again.
_PIXAL3D_OPTION_LIMITS: dict[str, tuple[int, int]] = {
    "textureSize": (1024, 4096),
    "meshTargetFaces": (5000, 700000),
    "normalMapSize": (512, 2048),
    "ambientOcclusionSize": (256, 1024),
    "shapeResolution": (1024, 1536),
}
# The sole graph ComfyUI's workflows/image/manifest.json registers under the
# single-view Pixal3D workflow id (the multi-view id has one graph and no
# selector). This is a closed list, not a passthrough:
# `templateVariant` is the worker's generic template selector, so
# an open one would let a caller aim a paid job at any graph a worker carries.
_PIXAL3D_DEFAULT_TEMPLATE_VARIANT = "i23d-birefnet"
_PIXAL3D_TEMPLATE_VARIANTS = (_PIXAL3D_DEFAULT_TEMPLATE_VARIANT,)
_SHA256_HEX_PATTERN = re.compile(r"^[a-f0-9]{64}$", re.IGNORECASE)
_SAM_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@+-]{0,79}$")
_JOB_PROVENANCE_HASH_FIELDS = (
    "sha256",
    "sourceImageSha256",
    "sourceVideoSha256",
    "samPromptSha256",
    "maskRleSha256",
    "selectionHash",
    "firstFrameSha256",
    "lastFrameSha256",
)


class Sam3PromptPoint(TypedDict):
    """One normalized click. ``x`` and ``y`` are 0 to 1 across the source."""

    x: float
    y: float
    label: Literal["positive", "negative"]


class _Sam3PromptBoxCorners(TypedDict):
    x0: float
    y0: float
    x1: float
    y1: float


class Sam3PromptBox(_Sam3PromptBoxCorners, total=False):
    """Normalized top-left (``x0``, ``y0``) and bottom-right (``x1``, ``y1``) corners.

    ``label`` ``"positive"`` (the default) is an example of the thing to
    select. ``"negative"`` excludes one instance of a text-prompted concept and
    requires ``text``.
    """

    label: Literal["positive", "negative"]


class Sam3PromptMask(TypedDict):
    """A selection made from a region instead of clicks, boxes or text.

    The tracker is seeded with this region on the prompt frame, and that
    frame's output is the tracker's own shape of it, so it matches the tracked
    frames around it (a looping clip does not jump where it starts).

    ``polygons`` holds 1 to 64 rings of ``(x, y)`` points, each 3 to 2048
    points and 4096 points in total; a whole prompt (all objects and frames)
    holds at most 4096 region points. Coordinates are normalized to the source
    frame (0 to 1, origin top left). Rings fill even-odd: a ring inside another
    ring is a hole.
    """

    polygons: list[list[tuple[float, float]]]


class Sam3VideoSelection(TypedDict, total=False):
    """One object to select in a video.

    Exactly one of ``points`` (with at most one box), ``boxes``, ``text`` (with
    optional signed boxes) or ``mask``. ``mask`` selects exactly that region and
    is not combinable with ``points``, ``boxes``, ``text``, ``threshold`` or
    ``multimask``; ``objectIndex`` must then be 0 or absent. ``objectIndex`` is
    the zero-based candidate in confidence order and defaults to the best match.
    """

    points: list[Sam3PromptPoint]
    boxes: list[Sam3PromptBox]
    text: str
    threshold: float
    multimask: bool
    mask: Sam3PromptMask
    objectIndex: int


class _Sam3FrameIndex(TypedDict):
    frameIndex: int


class Sam3VideoFramePrompt(Sam3VideoSelection, _Sam3FrameIndex):
    """One prompted frame of ``Sam3VideoPrompt.frames``.

    A selection plus ``frameIndex``, the zero-based source frame it refers to.
    Each entry names a different frame.
    """


class Sam3VideoPrompt(Sam3VideoSelection, total=False):
    """A bounded prompt for SAM 3 video selection.

    Output is one hard binary mask video. By default it selects one object
    (``points``, ``boxes`` or ``text``) on one frame and tracks it through the
    clip. ``frameIndex`` is the zero-based source frame the selection refers to
    (default 0; not used with ``frames``, where each entry carries its own).

    ``mask``, ``objects``, ``frames`` and ``memory`` are optional and absent by
    default; a prompt without them behaves exactly as before. A prompt with any
    of them is sent unchanged and validated by the server.

    - ``mask``: select a drawn region on the prompt frame instead of
      ``points``, ``boxes`` or ``text``. Not combinable with them, nor with
      ``threshold`` or ``multimask``; ``objectIndex`` must be 0 or absent.
    - ``objects``: track 2 to 16 objects together and merge them into one mask:
      a crowd, a figure plus the prop it holds, a monitor plus the webcam on it.
      Every object is selected on ``frameIndex`` and tracked jointly; every
      output frame is the union of their masks. Requires ``combine: "union"``.
      Put each object's selection inside its entry: the top-level ``points``,
      ``boxes``, ``text``, ``mask``, ``threshold``, ``multimask`` and
      ``objectIndex`` are rejected alongside ``objects``, and so is ``frames``.
    - ``combine``: how ``objects`` combine into the output. Required with
      ``objects``; ``"union"`` is the only value.
    - ``frames``: prompt the same object on 2 to 8 different source frames.
      Each output frame takes the track from the nearest prompted frame (ties
      go to the earlier one), so the whole clip is still tracked about once.
      Use it for a loop whose last frame repeats its first (prompt frame 0 and
      the last frame with the same selection), or to correct drift mid-clip.
      Rejected together with the top-level ``frameIndex``, the top-level
      selection fields and ``objects``.
    - ``memory``: how tracking carries from one 32-frame chunk to the next.
      ``"chunk"`` (the default, the original behaviour) seeds each chunk from
      the previous chunk's last mask; an object lost at the end of a chunk is
      not found again. ``"anchor"`` tracks every chunk from the prompt frame and
      its selection instead, so tracking errors do not carry from chunk to
      chunk and a lost object can be picked up again, but the mask can shift
      where a chunk starts.
    """

    frameIndex: int
    output: Literal["mask"]
    edges: Literal["hard"]
    objects: list[Sam3VideoSelection]
    combine: Literal["union"]
    frames: list[Sam3VideoFramePrompt]
    memory: Literal["chunk", "anchor"]


def _is_unit_interval(value: Any) -> bool:
    return _is_finite_number(value) and 0 <= value <= 1


def _normalized_bounds(value: Any) -> list[float] | None:
    """Accept normalized [x0, y0, x1, y1] bounds, rejecting inverted or empty ones."""

    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if not all(_is_unit_interval(item) for item in value):
        return None
    x0, y0, x1, y1 = value
    return [x0, y0, x1, y1] if x0 < x1 and y0 < y1 else None


#: Layers stack above the base image (z-index 0): Seedream returns at most 99.
_MAX_IMAGE_LAYER_Z_INDEX = 99
_TEXT_STYLE_FLAGS = ("bold", "italic", "underline", "strikethrough", "shadow", "translucent")


def _layer_box(value: Any) -> list[Any] | None:
    if (
        isinstance(value, list)
        and len(value) == 4
        and all(_is_finite_number(entry) for entry in value)
    ):
        return list(value)
    return None


def _layer_bounding_box(value: Any) -> dict[str, list[Any]] | None:
    if not isinstance(value, dict):
        return None
    absolute = _layer_box(value.get("absolute"))
    normalized = _layer_box(value.get("normalized"))
    return {"absolute": absolute, "normalized": normalized} if absolute and normalized else None


def _layer_text_style(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if not isinstance(value.get("similarFontFamily"), str) or not isinstance(
        value.get("foregroundColor"), str
    ):
        return None
    if any(not isinstance(value.get(flag), bool) for flag in _TEXT_STYLE_FLAGS):
        return None
    return {
        "similarFontFamily": value["similarFontFamily"],
        "foregroundColor": value["foregroundColor"],
        **{flag: value[flag] for flag in _TEXT_STYLE_FLAGS},
    }


def _layer_text_line(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    bounds = _layer_bounding_box(value.get("boundingBox"))
    if bounds is None or not isinstance(value.get("runs"), list):
        return None
    runs: list[dict[str, Any]] = []
    for entry in value["runs"]:
        style = _layer_text_style(entry.get("style")) if isinstance(entry, dict) else None
        if style is None or not isinstance(entry.get("text"), str):
            return None
        runs.append({"text": entry["text"], "style": style})
    return {"boundingBox": bounds, "runs": runs}


def _layer_text_recognition(value: Any) -> dict[str, Any] | None:
    """A layer's rich-text recognition, only when it is complete: a malformed
    result is left out rather than reported in part."""

    if not isinstance(value, dict):
        return None
    if not isinstance(value.get("text"), str) or not isinstance(value.get("lines"), list):
        return None
    lines: list[dict[str, Any]] = []
    for entry in value["lines"]:
        line = _layer_text_line(entry)
        if line is None:
            return None
        lines.append(line)
    return {"text": value["text"], "lines": lines}


def _image_layers_from_result(value: Any) -> list[dict[str, Any]] | None:
    """The layers of a Seedream layer decomposition, as a ``jobResult`` (or a
    recovered job's ``result``) carries them, ordered by ``zIndex``. Mirrors
    sogni-client's ``imageLayersFromResult``; ``None`` for every other result."""

    if not isinstance(value, list) or not value:
        return None
    layers: list[dict[str, Any]] = []
    for raw in value:
        if not isinstance(raw, dict):
            continue
        bounds = _layer_bounding_box(raw.get("boundingBox"))
        fields = [raw.get("width"), raw.get("height"), raw.get("zIndex")]
        if not isinstance(raw.get("url"), str) or not raw["url"] or bounds is None:
            continue
        if not all(_is_safe_integer(field) and field > 0 for field in fields):
            continue
        width, height, z_index = (int(field) for field in fields)
        if z_index > _MAX_IMAGE_LAYER_Z_INDEX:
            continue
        layer: dict[str, Any] = {
            "url": raw["url"],
            "width": width,
            "height": height,
            "zIndex": z_index,
            "boundingBox": bounds,
        }
        for field in ("name", "description"):
            if isinstance(raw.get(field), str):
                layer[field] = raw[field]
        recognition = _layer_text_recognition(raw.get("textRecognition"))
        if recognition is not None:
            layer["textRecognition"] = recognition
        layers.append(layer)
    return sorted(layers, key=lambda layer: layer["zIndex"]) or None


def _job_provenance_from_result(data: dict[str, Any]) -> dict[str, Any] | None:
    """Validate the worker-attested receipt a completed job may carry."""

    result: dict[str, Any] = {}
    for field in _JOB_PROVENANCE_HASH_FIELDS:
        value = data.get(field)
        if isinstance(value, str) and _SHA256_HEX_PATTERN.match(value):
            result[field] = value.lower()
    for field in ("maskWidth", "maskHeight", "maskFrames"):
        value = data.get(field)
        if _is_safe_integer(value) and value > 0:
            result[field] = int(value)
    if _is_finite_number(data.get("maskFps")) and data["maskFps"] > 0:
        result["maskFps"] = data["maskFps"]
    sam_version = data.get("samVersion")
    if isinstance(sam_version, str) and _SAM_VERSION_PATTERN.match(sam_version):
        result["samVersion"] = sam_version
    bounds = _normalized_bounds(data.get("maskBox"))
    if bounds is not None:
        result["maskBox"] = bounds
    if _is_unit_interval(data.get("maskCoverage")):
        result["maskCoverage"] = data["maskCoverage"]
    for field in ("maskDetectedCount", "maskReturnedCount"):
        value = data.get(field)
        if _is_safe_integer(value) and value >= 0:
            result[field] = int(value)
    if isinstance(data.get("maskSelections"), list):
        # Drop anything malformed rather than surfacing a half-valid selection:
        # a caller reading `score` should never get None from a typed field it
        # believes is populated.
        selections = [
            {
                "score": None if entry.get("score") is None else entry["score"],
                "box": _normalized_bounds(entry.get("box")),
                "coverage": entry["coverage"],
                "included": entry["included"],
            }
            for entry in data["maskSelections"]
            if isinstance(entry, dict)
            and isinstance(entry.get("included"), bool)
            and _is_unit_interval(entry.get("coverage"))
            and (entry.get("score") is None or _is_unit_interval(entry.get("score")))
        ]
        if selections:
            result["maskSelections"] = selections
    return result or None


def _normalize_world_generation_receipt(receipt: Any) -> dict[str, Any] | None:
    """Bind a generation to the exact bytes it was rendered from.

    Keeps the existing receipt wire shape. Applications select their generation
    recipe and the service decides which requests are eligible for a receipt,
    so there is no application allowlist or hard-coded recipe model here --
    mirrors ``normalizeWorldGenerationReceipt`` in the JS SDK (5.44.1+).
    """

    if receipt is None:
        return None

    def _hash(value: Any, field: str) -> str:
        if not isinstance(value, str) or not _SHA256_HEX_PATTERN.match(value):
            raise _api_error(f"worldGenerationReceipt.{field} must be a SHA-256 hex digest.")
        return value.lower()

    stage = receipt.get("stage") if isinstance(receipt, dict) else None
    if stage == "target_still":
        return {
            "stage": stage,
            "sourceImageSha256": _hash(receipt.get("sourceImageSha256"), "sourceImageSha256"),
            "selectionHash": _hash(receipt.get("selectionHash"), "selectionHash"),
        }
    if stage == "transition":
        return {
            "stage": stage,
            "firstFrameSha256": _hash(receipt.get("firstFrameSha256"), "firstFrameSha256"),
            "lastFrameSha256": _hash(receipt.get("lastFrameSha256"), "lastFrameSha256"),
        }
    raise _api_error("worldGenerationReceipt.stage must be target_still or transition.")


def _normalize_sam3_prompt(prompt: Any) -> dict[str, Any]:
    """Validate the bounded SAM 3 selection prompt before it reaches the wire.

    Mirrors ``normalizeSam3Prompt`` in the JS SDK and ``ROOT_KEYS`` /
    ``POINT_KEYS`` / ``BOX_KEYS`` in sogni-socket ``helpers/sam3Prompt.js``,
    message for message, so both clients fail identically.
    """

    if not isinstance(prompt, dict):
        raise ValueError("sam3Prompt must be an object")
    unknown_root = [key for key in prompt if key not in _SAM3_ROOT_KEYS]
    if unknown_root:
        raise ValueError(f"sam3Prompt contains unsupported fields: {', '.join(unknown_root)}")

    def coordinate(value: Any, field: str) -> float:
        if not _is_unit_interval(value):
            raise ValueError(f"{field} must be a finite normalized coordinate from 0 to 1")
        return value

    points = prompt.get("points") or []
    if not isinstance(points, list) or len(points) > _MAX_SAM3_POINTS:
        raise ValueError(f"sam3Prompt.points must contain at most {_MAX_SAM3_POINTS} entries")
    normalized_points: list[dict[str, Any]] = []
    for index, point in enumerate(points):
        if not isinstance(point, dict):
            raise ValueError(f"sam3Prompt.points[{index}] must be an object")
        if any(key not in _SAM3_POINT_KEYS for key in point):
            raise ValueError(f"sam3Prompt.points[{index}] contains unsupported fields")
        label = point.get("label")
        if label not in {"positive", "negative"}:
            raise ValueError(f'sam3Prompt.points[{index}].label must be "positive" or "negative"')
        normalized_points.append(
            {
                "x": coordinate(point.get("x"), f"sam3Prompt.points[{index}].x"),
                "y": coordinate(point.get("y"), f"sam3Prompt.points[{index}].y"),
                "label": label,
            }
        )

    boxes = prompt.get("boxes") or []
    if not isinstance(boxes, list) or len(boxes) > _MAX_SAM3_BOXES:
        raise ValueError(f"sam3Prompt.boxes must contain at most {_MAX_SAM3_BOXES} entries")
    normalized_boxes: list[dict[str, Any]] = []
    for index, box in enumerate(boxes):
        if not isinstance(box, dict):
            raise ValueError(f"sam3Prompt.boxes[{index}] must be an object")
        if any(key not in _SAM3_BOX_KEYS for key in box):
            raise ValueError(f"sam3Prompt.boxes[{index}] contains unsupported fields")
        label = box.get("label")
        if label is not None and label not in {"positive", "negative"}:
            raise ValueError(f'sam3Prompt.boxes[{index}].label must be "positive" or "negative"')
        normalized = {
            "x0": coordinate(box.get("x0"), f"sam3Prompt.boxes[{index}].x0"),
            "y0": coordinate(box.get("y0"), f"sam3Prompt.boxes[{index}].y0"),
            "x1": coordinate(box.get("x1"), f"sam3Prompt.boxes[{index}].x1"),
            "y1": coordinate(box.get("y1"), f"sam3Prompt.boxes[{index}].y1"),
            # Boxes have always been positive exemplars, so an absent label
            # leaves every existing caller on exactly its current behavior.
            "label": "positive" if label is None else label,
        }
        if normalized["x0"] >= normalized["x1"] or normalized["y0"] >= normalized["y1"]:
            raise ValueError(f"sam3Prompt.boxes[{index}] must have x0 < x1 and y0 < y1")
        normalized_boxes.append(normalized)

    text: str | None = None
    if prompt.get("text") is not None:
        if not isinstance(prompt["text"], str):
            raise ValueError("sam3Prompt.text must be a string")
        text = prompt["text"].strip()
        if not text or len(text) > _MAX_SAM3_TEXT_LENGTH:
            raise ValueError(
                f"sam3Prompt.text must contain 1 to {_MAX_SAM3_TEXT_LENGTH} characters"
            )
    if not normalized_points and not normalized_boxes and not text:
        raise ValueError("sam3Prompt requires at least one point, box, or text prompt")
    if text and normalized_points:
        raise ValueError("sam3Prompt cannot combine text and point prompts")
    if normalized_points and len(normalized_boxes) > 1:
        raise ValueError("sam3Prompt supports at most one box when point prompts are present")
    # SAM 3 takes an exclusion exemplar only alongside a text prompt; the
    # interactive point path has no way to express one.
    if normalized_points and any(box["label"] == "negative" for box in normalized_boxes):
        raise ValueError("sam3Prompt negative boxes require a text prompt")
    threshold = prompt.get("threshold")
    if threshold is not None and not _is_unit_interval(threshold):
        raise ValueError("sam3Prompt.threshold must be a finite number from 0 to 1")
    multimask = prompt.get("multimask")
    if multimask is not None and not isinstance(multimask, bool):
        raise ValueError("sam3Prompt.multimask must be a boolean")
    # multimask chooses among SAM's whole/part/subpart candidates for one
    # ambiguous click, so enabling it only means anything on the point path.
    # Explicitly declining it is a harmless no-op on text and box requests.
    if multimask is True and not normalized_points:
        raise ValueError("sam3Prompt.multimask requires point prompts")
    apply_mask = prompt.get("applyMask")
    if apply_mask is not None and not isinstance(apply_mask, bool):
        raise ValueError("sam3Prompt.applyMask must be a boolean")
    max_instances = prompt.get("maxInstances")
    if max_instances is not None and (
        not _is_safe_integer(max_instances)
        or max_instances < 1
        or max_instances > _MAX_SAM3_INSTANCES
    ):
        raise ValueError(
            f"sam3Prompt.maxInstances must be an integer from 1 to {_MAX_SAM3_INSTANCES}"
        )

    normalized_prompt: dict[str, Any] = {"points": normalized_points, "boxes": normalized_boxes}
    if text:
        normalized_prompt["text"] = text
    normalized_prompt["threshold"] = 0.5 if threshold is None else threshold
    if normalized_points:
        normalized_prompt["multimask"] = True if multimask is None else multimask
    normalized_prompt["applyMask"] = apply_mask is True
    if max_instances is not None:
        normalized_prompt["maxInstances"] = max_instances
    return normalized_prompt


def _apply_sam3_and_pixal3d_params(keyframe: dict[str, Any], params: dict[str, Any]) -> None:
    """Gate the SAM 3 and Pixal3D image workflows and serialize their options."""

    if params["modelId"] == _SAM3_IMAGE_SEGMENT_WORKFLOW_ID:
        if not params.get("startingImage"):
            raise ValueError("SAM3 image segmentation requires startingImage")
        if params.get("sam3Prompt") is None:
            raise ValueError("SAM3 image segmentation requires sam3Prompt")
        keyframe["sam3Prompt"] = _normalize_sam3_prompt(params["sam3Prompt"])
    elif params.get("sam3Prompt") is not None:
        raise ValueError(f"sam3Prompt is only supported by {_SAM3_IMAGE_SEGMENT_WORKFLOW_ID}")
    # BiRefNet background removal. One source image, no prompt, and one option:
    # the bare foreground matte, or that matte carried as the source image's
    # alpha channel. SAM 3's applyMask is a different field on a different
    # model, nested inside sam3Prompt, and the two are never read from the same
    # place.
    if params["modelId"] == _BIREFNET_BACKGROUND_REMOVAL_WORKFLOW_ID:
        if not params.get("startingImage"):
            raise ValueError("BiRefNet background removal requires startingImage")
        apply_mask = params.get("applyMask")
        if apply_mask is not None and not isinstance(apply_mask, bool):
            raise ValueError("applyMask must be a boolean")
        keyframe["applyMask"] = apply_mask is True
    elif params.get("applyMask") is not None:
        raise ValueError(
            f"applyMask is only supported by {_BIREFNET_BACKGROUND_REMOVAL_WORKFLOW_ID}"
        )
    model_id = params["modelId"]
    if is_pixal3d_model(model_id) and not params.get("startingImage"):
        raise ValueError(
            "Pixal3D multi-view reconstruction requires startingImage (the front view)"
            if is_pixal3d_multiview_model(model_id)
            else "Pixal3D reconstruction requires startingImage"
        )
    # Pixal3D multi-view orbit views travel in fixed contextImage slots (left 1,
    # back 2, right 3). Any subset is allowed. The single-view graph has no input
    # for them, so it refuses them rather than charging for images it ignores,
    # and both Pixal3D ids refuse generic contextImages, whose slots carry no view.
    if is_pixal3d_model(model_id) and any(params.get("contextImages") or []):
        raise ValueError(
            f"{_PIXAL3D_MULTIVIEW_WORKFLOW_ID} takes its orbit views as leftViewImage, "
            "backViewImage and rightViewImage, not contextImages"
            if is_pixal3d_multiview_model(model_id)
            else f"{_PIXAL3D_WORKFLOW_ID} reconstructs from startingImage alone and does not "
            f"support contextImages; use {_PIXAL3D_MULTIVIEW_WORKFLOW_ID} for more views"
        )
    for view in PIXAL3D_ORBIT_VIEW_SLOTS:
        value = params.get(view)
        if value is None:
            continue
        if not is_pixal3d_multiview_model(model_id):
            raise ValueError(
                f"{_PIXAL3D_WORKFLOW_ID} reconstructs from startingImage alone and ignores "
                f"{view}; use {_PIXAL3D_MULTIVIEW_WORKFLOW_ID} for orbit views"
                if model_id == _PIXAL3D_WORKFLOW_ID
                else f"{view} is only supported by {_PIXAL3D_MULTIVIEW_WORKFLOW_ID}"
            )
        if not value:
            raise ValueError(f"{view} must be an image; leave it unset to omit that view")
    for _view, slot, _media in get_pixal3d_orbit_view_slots(params):
        keyframe[f"hasContextImage{slot}"] = True
    # Which Pixal3D graph to run. Unset is not the same as naming
    # the default: a worker resolves only the variants its own manifest
    # declares, so an unset field lets each worker run its own shipped default,
    # while naming it preserves compatibility with explicit callers.
    template_variant = params.get("templateVariant")
    if model_id == KANDINSKY_IMAGESR2_MODEL_ID:
        if not params.get("startingImage"):
            raise ValueError(f"{KANDINSKY_IMAGESR2_MODEL_ID} requires startingImage")
        variant = (
            KANDINSKY_IMAGESR2_DEFAULT_VARIANT if template_variant is None else template_variant
        )
        if not isinstance(variant, str) or variant not in KANDINSKY_IMAGESR2_VARIANTS:
            raise ValueError(
                f"templateVariant must be one of: {', '.join(KANDINSKY_IMAGESR2_VARIANTS)}"
            )
        keyframe["templateVariant"] = variant
        if params.get("width") is not None and params.get("height") is not None:
            _validate_kandinsky_imagesr2_source(variant, params["width"], params["height"])
    elif template_variant is not None:
        if params["modelId"] != _PIXAL3D_WORKFLOW_ID:
            raise ValueError(f"templateVariant is only supported by {_PIXAL3D_WORKFLOW_ID}")
        if template_variant not in _PIXAL3D_TEMPLATE_VARIANTS:
            raise ValueError(
                f"templateVariant must be one of: {', '.join(_PIXAL3D_TEMPLATE_VARIANTS)}"
            )
        keyframe["templateVariant"] = template_variant
    for key, (minimum, maximum) in _PIXAL3D_OPTION_LIMITS.items():
        requested = params.get(key)
        if requested is None:
            continue
        if not is_pixal3d_model(model_id):
            raise ValueError(
                f"{key} is only supported by {_PIXAL3D_WORKFLOW_ID} and "
                f"{_PIXAL3D_MULTIVIEW_WORKFLOW_ID}"
            )
        if not _is_safe_integer(requested) or requested < minimum or requested > maximum:
            raise ValueError(f"{key} must be an integer from {minimum} to {maximum}")
        keyframe[key] = requested


def _set_sam3_video_keyframe(
    keyframe: dict[str, Any], params: dict[str, Any], prompt: dict[str, Any]
) -> None:
    """Set the video selection key frame; it adopts the verified source.

    Width, height, frames and fps a caller sends must look like source metadata.
    """

    keyframe.update(
        hasReferenceVideo=True,
        sam3VideoPrompt=prompt,
        steps=1,
        seed=0,
        interpolation="none",
        generateAudio=False,
    )
    for name in ("width", "height", "frames", "fps"):
        value = params.get(name)
        if value is not None:
            if (
                not _is_finite_number(value)
                or value <= 0
                or (name != "fps" and not _is_safe_integer(value))
            ):
                raise ValueError(f"Video selection {name} must match the source video.")
            keyframe[name] = value


def create_job_request_message(
    project_id: str, params: dict[str, Any], options: dict[str, Any]
) -> dict[str, Any]:
    """Build the legacy Supernet `jobRequest` envelope used by the JS SDK."""

    project_type = params.get("type")
    if params.get("sam3VideoPrompt") is not None and not is_video_segmentation_model(
        params.get("modelId", "")
    ):
        raise ValueError("sam3VideoPrompt requires the SAM 3 video selection model.")
    if project_type not in {"image", "video", "audio"}:
        raise _api_error('Invalid project type. Must be "image", "video", or "audio".')
    if options.get("type") != project_type:
        raise _api_error(
            f"Invalid model type. Model does not support {project_type} generation. Please use a different model."
        )
    is_ming_layer = params["modelId"] == MING_LAYER_MODEL_ID
    if is_ming_layer and "mingLayers" in params:
        ming_layers.validate_options(params["mingLayers"], options.get("mingLayerCounts"))
    template = _template()
    world_generation_receipt = _normalize_world_generation_receipt(
        params.get("worldGenerationReceipt")
    )
    keyframe = dict(template["keyFrames"][0])
    keyframe.update(
        {
            "steps": params.get("steps"),
            "guidanceScale": params.get("guidance"),
            "modelID": params["modelId"],
            "seed": params.get("seed"),
            "positivePrompt": params.get("positivePrompt", ""),
        }
    )
    for undefined_key in ("steps", "guidanceScale", "seed"):
        if keyframe[undefined_key] is None:
            keyframe.pop(undefined_key)
    # Seedream images take no negative prompt, like external API video.
    seedream_image = project_type == "image" and is_seedream_model(params["modelId"])
    if params.get("negativePrompt") and not (
        project_type == "audio"
        or seedream_image
        or (
            project_type == "video"
            and (
                is_external_video_model(params["modelId"]) or is_minimax_h3_model(params["modelId"])
            )
        )
    ):
        keyframe["negativePrompt"] = params["negativePrompt"]
    elif project_type in {"audio", "video"} or seedream_image:
        keyframe.pop("negativePrompt", None)
    if params.get("stylePrompt"):
        keyframe["stylePrompt"] = params["stylePrompt"]
    if params.get("loras"):
        keyframe["loras"] = params["loras"]
    if params.get("loraStrengths"):
        keyframe["loraStrengths"] = params["loraStrengths"]
    if world_generation_receipt:
        keyframe["worldGenerationReceipt"] = world_generation_receipt

    if project_type == "image":
        keyframe["sizePreset"] = params.get("sizePreset")
        for name in ("mossRopeScaleX", "mossRopeScaleY"):
            if name not in params:
                continue
            value = params[name]
            if params["modelId"] not in (
                "moss_image_sft_int8_convrot",
                "moss_image_sft_dmd8_int8_convrot",
            ):
                raise _api_error(f"{name} is only supported by MOSS-Image")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 100
            ):
                raise _api_error(f"{name} must be a finite number between 0 and 100")
            if value != 1:
                keyframe[name] = value
        if is_moss_image_model(params["modelId"]) and (
            params.get("startingImage") or params.get("contextImages")
        ):
            raise _api_error(
                "MOSS-Image SFT generates from text and does not accept guide or reference images."
            )
        is_ming_design = params["modelId"] == MING_IMAGE_DESIGN_MODEL_ID
        if is_ming_layer:
            ming_layers.validate_recipe(params)
            source = params.get("startingImage")
            if (
                not (
                    source is True
                    or (isinstance(source, (bytes, bytearray, memoryview)) and len(source))
                )
                or _js_length(params.get("contextImages"))
                or any(
                    _js_truthy(params.get(k))
                    for k in ("controlNet", "gptImageMask", "gptImageMaskUrl")
                )
            ):
                raise ValueError("Ming Image 0.2 Design-Layer requires exactly one starting image")
            if params.get("negativePrompt") or params.get("loras") or params.get("loraStrengths"):
                raise ValueError(
                    "Ming Image 0.2 Design-Layer does not support negative prompts or LoRAs"
                )
            if params.get("transparentBackground") is True:
                raise ValueError(
                    "Transparent background is only available for Ming Image 0.2 Design"
                )
            keyframe.update(
                steps=12,
                guidanceScale=2,
                comfySampler="euler",
                comfyScheduler="simple",
                seed=42 if params.get("seed") is None else params["seed"],
                hasStartingImage=True,
                strengthIsEnabled=False,
            )
            keyframe.pop("negativePrompt", None)
            keyframe.pop("strength", None)
        elif is_ming_design:
            _validate_ming_image_options(params)
            keyframe.update(
                steps=MING_IMAGE_DESIGN_RECIPE["steps"],
                guidanceScale=MING_IMAGE_DESIGN_RECIPE["guidance"],
                comfySampler=MING_IMAGE_DESIGN_RECIPE["sampler"],
                comfyScheduler=MING_IMAGE_DESIGN_RECIPE["scheduler"],
            )
            keyframe.pop("negativePrompt", None)
        contexts = params.get("contextImages") or []
        for index in range(1, 17):
            keyframe[f"hasContextImage{index}"] = (
                bool(contexts[index - 1]) if index <= len(contexts) else False
            )
        comfy = params["modelId"].startswith(
            (
                "z_image_",
                "dark_beast_z_image_",
                "krea2_",
                "dark_beast_krea2_",
                "qwen_image_",
                "flux3_",
                "moss_image_",
                "ming_image_",
                "kandinsky_imagesr2_",
                "wan_",
                "ace_step",
                "rtx_vsr_",
                "flashvsr_",
                "relayvsr_",
                "minimax_music3",
            )
        )
        if comfy or is_ming_layer:
            if not is_ming_layer and not is_ming_design:
                keyframe["comfySampler"] = _validate_option(
                    params.get("sampler"), options, "sampler"
                )
                keyframe["comfyScheduler"] = _validate_option(
                    params.get("scheduler"), options, "scheduler"
                )
            keyframe["vae"] = (
                _validate_option(params.get("vae"), options, "vae") if "vae" in options else None
            )
        else:
            keyframe["scheduler"] = _validate_option(params.get("sampler"), options, "sampler")
            keyframe["timeStepSpacing"] = _validate_option(
                params.get("scheduler"), options, "scheduler"
            )
        if params.get("startingImage") and not is_ming_layer:
            keyframe.update(
                {
                    "hasStartingImage": True,
                    "strengthIsEnabled": True,
                    "strength": 1
                    - _validate_number(
                        params["startingImageStrength"]
                        if params.get("startingImageStrength") is not None
                        else 0.5,
                        minimum=0,
                        maximum=1,
                        property_name="startingImageStrength",
                    ),
                }
            )
        _apply_sam3_and_pixal3d_params(keyframe, params)
        control = params.get("controlNet")
        if control:
            raw: dict[str, Any] = {
                "name": control["name"],
                "cnImageState": "original",
                "hasImage": bool(control.get("image")),
            }
            if control.get("strength") is not None:
                raw["controlStrength"] = _validate_number(
                    control["strength"],
                    minimum=0,
                    maximum=1,
                    property_name="strength",
                )
            if control.get("mode"):
                raw["controlMode"] = {"balanced": 0, "prompt_priority": 1, "cn_priority": 2}[
                    control["mode"]
                ]
            if control.get("guidanceStart") is not None:
                raw["controlGuidanceStart"] = _validate_number(
                    control["guidanceStart"],
                    minimum=0,
                    maximum=1,
                    property_name="guidanceStart",
                )
            if control.get("guidanceEnd") is not None:
                raw["controlGuidanceEnd"] = _validate_number(
                    control["guidanceEnd"],
                    minimum=0,
                    maximum=1,
                    property_name="guidanceEnd",
                )
            if control.get("preprocess") is not None:
                if not isinstance(control["preprocess"], bool):
                    raise ValueError("controlNet.preprocess must be a boolean")
                # Sent only when true, so requests without it stay identical to before.
                if control["preprocess"]:
                    raw["preprocess"] = True
            keyframe["currentControlNetsJob"] = [raw]
        size_preset = params.get("sizePreset")
        if params.get("width") and params.get("height") and not size_preset:
            size_preset = "custom"
        keyframe["sizePreset"] = size_preset
        if params.get("outputFormat") == "gif" and (
            not size_preset
            or size_preset == "custom"
            or params.get("width")
            or params.get("height")
        ):
            keyframe.update(_gif_frame_size(params))
            keyframe["sizePreset"] = "custom"
        elif size_preset == "custom" and params.get("width") and params.get("height"):
            minimum, maximum = _custom_image_size_bounds(params["modelId"])
            keyframe["width"] = _validate_number(
                params["width"],
                minimum=minimum,
                maximum=maximum,
                property_name="Width",
            )
            keyframe["height"] = _validate_number(
                params["height"],
                minimum=minimum,
                maximum=maximum,
                property_name="Height",
            )
        elif size_preset is None:
            keyframe.pop("sizePreset", None)
        if params["modelId"] == MOSS_IMAGE_STEPPE_2X_MODEL_ID and keyframe.get("width") is not None:
            _validate_moss_image_steppe_2x_size(keyframe["width"], keyframe["height"])
        _validate_gpt_image_options(params)
        _validate_seedream_options(params)
        for field in (
            "gptImageComplexity",
            "gptImageFrameCount",
            "gptImageFrameDurationMs",
            "gptImageMarkupUrl",
        ):
            if params.get(field) is not None:
                keyframe[field] = params[field]
        if params.get("gptImageQuality") is not None:
            keyframe["gptImageQuality"] = params["gptImageQuality"]
        if params.get("gptImageBackground") is not None:
            keyframe["gptImageBackground"] = params["gptImageBackground"]
        if params.get("gptImageMask"):
            keyframe["hasReferenceMask"] = True
            keyframe["referenceMaskContentType"] = "image/png"
        if params.get("gptImageMaskUrl") is not None:
            keyframe["gptImageMaskUrl"] = params["gptImageMaskUrl"]
        if params.get("gptImageOutputCompression") is not None:
            keyframe["gptImageOutputCompression"] = params["gptImageOutputCompression"]
        # Seedream options are written only when set, so requests without them
        # keep their exact shape. _validate_seedream_options refused every
        # invalid mix above.
        if params.get("seedreamBackground") is not None:
            keyframe["seedreamBackground"] = params["seedreamBackground"]
        if params.get("seedreamLayerDecomposition") is not None:
            keyframe["seedreamLayerDecomposition"] = params["seedreamLayerDecomposition"]
            if params["seedreamLayerDecomposition"] and params.get("seedreamLayerSize"):
                keyframe["seedreamLayerSize"] = params["seedreamLayerSize"]
        for field in ("seedreamLayerMaxImages", "seedreamLayerTextRecognition"):
            if params.get(field) is not None:
                keyframe[field] = params[field]

    elif project_type == "video" and is_video_segmentation_model(params["modelId"]):
        _validate_video_assets(params)
        if not params.get("referenceVideo") or params.get("numberOfMedia") != 1:
            raise ValueError(
                "Video selection requires one uploaded referenceVideo and numberOfMedia: 1."
            )
        if not params.get("sam3VideoPrompt"):
            raise ValueError("Video selection requires sam3VideoPrompt.")
        if any(
            params.get(name)
            for name in (
                "positivePrompt",
                "negativePrompt",
                "stylePrompt",
                "referenceImage",
                "referenceImageEnd",
                "referenceAudio",
                "controlNet",
                "trimEndFrame",
                "loras",
                "referenceAudioIdentity",
            )
        ) or any(params.get(name) is not None for name in ("videoStart", "teacacheThreshold")):
            raise ValueError(
                "Video selection accepts one complete source video and selection prompts."
            )
        value = params["sam3VideoPrompt"]
        if not isinstance(value, dict):
            raise ValueError("sam3VideoPrompt must be an object")
        # The opt-in selection options (mask, objects, frames, memory) are carried
        # to the server unchanged; it validates them against the verified source.
        # The copy keeps the held request (resent after a reconnect) independent
        # of the caller's dict. A prompt without them takes the original path
        # below, byte for byte.
        if any(key in value for key in _SAM3_VIDEO_OPT_IN_KEYS):
            _set_sam3_video_keyframe(keyframe, params, copy.deepcopy(value))
        else:
            frame_index, object_index = value.get("frameIndex", 0), value.get("objectIndex", 0)
            if (
                not _is_safe_integer(frame_index)
                or not 0 <= frame_index < 900
                or not _is_safe_integer(object_index)
                or not 0 <= object_index <= 31
            ):
                raise ValueError("Use a valid source frameIndex and objectIndex from 0 to 31.")
            output, edges = value.get("output", "mask"), value.get("edges", "hard")
            if output != "mask" or edges != "hard":
                raise ValueError("Video selection supports hard mask output.")
            selection = {
                k: v
                for k, v in value.items()
                if k not in ("frameIndex", "objectIndex", "output", "edges")
            }
            if selection.get("applyMask") or selection.get("maxInstances", 1) != 1:
                raise ValueError("Video selection tracks one object; choose it with objectIndex.")
            prompt = _normalize_sam3_prompt(selection)
            if not prompt.get("text") and prompt.get("points") and object_index != 0:
                raise ValueError("Point selections require objectIndex 0.")
            if (
                not prompt.get("text")
                and not prompt.get("points")
                and object_index >= len(prompt.get("boxes", []))
            ):
                raise ValueError("objectIndex must refer to a supplied box.")
            prompt.update(
                maxInstances=1,
                frameIndex=frame_index,
                objectIndex=object_index,
                output=output,
                edges=edges,
            )
            _set_sam3_video_keyframe(keyframe, params, prompt)
            if params.get("frames") is not None and frame_index >= params["frames"]:
                raise ValueError("frameIndex must refer to a source frame.")

    elif project_type == "video":
        _reject_retired_output_scale(params)
        if not is_video_model(params["modelId"]):
            raise _api_error("Video generation is only supported for video models.")
        _validate_video_assets(params)
        validate_minimax_h3_control(params)
        is_upscale = is_video_upscale_model(params["modelId"])
        if is_upscale:
            upscale_resolution, upscale_frames = _validate_video_upscale_params(params)
        _validate_h3_params(params)
        prism_extend = _is_minimax_h3_prism_extend_request(params)
        compression = params.get("referenceVideoCompression")
        if compression is not None:
            if compression not in ("none", "vpack"):
                raise ValueError("referenceVideoCompression must be none or vpack.")
            if compression == "vpack":
                if (
                    not is_minimax_h3_reference_model(params["modelId"])
                    or params["modelId"].endswith("_2stage")
                    or prism_extend
                    or not _media_slots(params.get("referenceVideo"), params.get("referenceVideos"))
                ):
                    raise ValueError(
                        "VPack requires an uploaded reference video on a one-stage MiniMax H3 Reference to Video model."
                    )
                keyframe["referenceVideoCompression"] = "vpack"
        if params.get("referenceImage"):
            keyframe["hasReferenceImage"] = True
        for slot, _value in _video_context_slots(params):
            keyframe[f"hasContextImage{slot}"] = True
        if params.get("referenceImageEnd"):
            keyframe["hasReferenceImageEnd"] = True
        if is_minimax_h3_reference_model(params["modelId"]):
            for slot, _value in _media_slots(
                params.get("referenceAudio"), params.get("referenceAudios")
            ):
                keyframe[f"hasReferenceAudio{slot}"] = True
            if prism_extend:
                keyframe["hasReferenceVideo"] = True
            else:
                if params.get("alignReferenceVideoAudio") is True:
                    keyframe["alignReferenceVideoAudio"] = True
                for slot, _value in _media_slots(
                    params.get("referenceVideo"), params.get("referenceVideos")
                ):
                    keyframe[f"hasReferenceVideo{slot}"] = True
                    # Duration hints are optional; Socket probes the uploaded media
                    # and overwrites any claim, so only forward what the caller gave.
                    durations = params.get("referenceVideoDurations") or []
                    if slot - 1 < len(durations):
                        keyframe[f"referenceVideo{slot}DurationSeconds"] = durations[slot - 1]
        else:
            if params.get("referenceAudio"):
                keyframe["hasReferenceAudio"] = True
            if params.get("referenceVideo"):
                keyframe["hasReferenceVideo"] = True
        if params.get("referenceAudioIdentity"):
            keyframe["hasReferenceAudioIdentity"] = True
        if params.get("referenceMask") and (
            (params.get("controlNet") or {}).get("name") == "inpaint"
            or is_minimax_h3_control_model(params["modelId"])
        ):
            keyframe["hasReferenceMask"] = True
        if is_minimax_h3_control_model(params["modelId"]):
            if params.get("referenceMaskVideo"):
                keyframe["hasReferenceVideo2"] = True
            if params.get("controlVideo"):
                keyframe["hasReferenceVideo3"] = True
        for source, target in (
            ("referenceImageUrls", "referenceImageURLs"),
            ("referenceAudioUrls", "referenceAudioURLs"),
            ("referenceVideoUrls", "referenceVideoURLs"),
        ):
            if params.get(source):
                keyframe[target] = params[source]
        # MiniMax H3 video extension delivery: sent only when set, and only with a
        # source on a model that extends.
        extend_output = params.get("extendOutput")
        if extend_output is not None:
            _validate_h3_extend_output(params)
            keyframe["extendOutput"] = extend_output
        forecast_cache = params.get("forecastCache")
        if forecast_cache is not None:
            validated_forecast_cache = _validate_forecast_cache(forecast_cache, params["modelId"])
            if validated_forecast_cache is not None:
                keyframe["forecastCache"] = validated_forecast_cache
        if (
            params.get("watermark") is not None
            and not is_wan3_model(params["modelId"])
            and not is_happywan_model(params["modelId"])
            and not is_pixverse_model(params["modelId"])
        ):
            keyframe["watermark"] = params["watermark"]
        for source, target in (
            ("referenceFileUrl", "referenceFileURL"),
            ("referenceLinkUrl", "referenceLinkURL"),
            ("promptExtend", "promptExtend"),
            ("ratio", "ratio"),
            ("returnLastFrame", "returnLastFrame"),
            ("seedanceTaskType", "seedanceTaskType"),
            ("referenceTaskType", "referenceTaskType"),
        ):
            if source == "promptExtend" and is_happywan_model(params["modelId"]):
                continue
            if params.get(source) is not None:
                keyframe[target] = params[source]
        if params.get("promptExtendModel") is not None and is_pixverse_model(params["modelId"]):
            keyframe["promptExtendModel"] = params["promptExtendModel"].strip(_JS_WHITESPACE)
        if params.get("seedanceDraft") is True:
            keyframe["seedanceDraft"] = True
        if "seedanceDraftJobId" in params:
            keyframe["seedanceDraftJobId"] = params["seedanceDraftJobId"]
            keyframe["positivePrompt"] = (
                "Finalize the Seedance 2.5 draft at 4K."
                if params.get("seedanceDraftFinalResolution") == "4k"
                else "Finalize the Seedance 2.5 draft at 1080p."
            )
            if "seedanceDraftFinalResolution" in params:
                keyframe["seedanceDraftFinalResolution"] = params["seedanceDraftFinalResolution"]
        field_map = {
            "generateAudio": "generateAudio",
            "audioIdentityStrength": "identityGuidanceScale",
            "frames": "frames",
            "shift": "shift",
            "teacacheThreshold": "teacacheThreshold",
            "audioStart": "audioStart",
            "audioDuration": "audioDuration",
            "videoStart": "videoStart",
            "firstFrameStrength": "firstFrameStrength",
            "lastFrameStrength": "lastFrameStrength",
            "detailerStrength": "detailerStrength",
            "outpaintPosition": "outpaintPosition",
        }
        for source, target in field_map.items():
            if source == "detailerStrength" and (
                is_happywan_model(params["modelId"]) or is_pixverse_model(params["modelId"])
            ):
                continue
            if params.get(source) is not None:
                value = params[source]
                if source == "teacacheThreshold":
                    value = _validate_number(
                        value,
                        minimum=0,
                        maximum=1,
                        property_name="teacacheThreshold",
                    )
                keyframe[target] = value
        if params.get("fps") is not None:
            keyframe["fps"] = params["fps"]
        elif is_wan3_model(params["modelId"]):
            keyframe["fps"] = 30
        elif is_external_video_model(params["modelId"]) or is_minimax_h3_model(params["modelId"]):
            keyframe["fps"] = 24
        # The duration the frame count was resolved from, when it was.
        frames_duration: float | None = None
        # An explicit source frame count wins over duration for an upscale.
        if params.get("duration") is not None and not (
            is_upscale and params.get("frames") is not None
        ):
            if is_upscale:
                # fps is already validated; the shortest upscale is one frame.
                # There is no maximum: the server's admission check owns the
                # longest source it accepts and refuses a longer one itself.
                duration = _validate_number(
                    params["duration"],
                    minimum=1 / params["fps"],
                    property_name="Video duration",
                )
            else:
                duration = float(params["duration"])
                minimum = (
                    MINIMAX_H3_MIN_DURATION
                    if is_minimax_h3_model(params["modelId"])
                    else 2
                    if is_wan3_model(params["modelId"]) or is_happywan_model(params["modelId"])
                    else 3
                    if is_happyhorse_model(params["modelId"])
                    or is_pixverse_model(params["modelId"])
                    else 4
                    if is_seedance_model(params["modelId"])
                    else 1
                )
                maximum = (
                    MINIMAX_H3_MAX_DURATION
                    if is_minimax_h3_model(params["modelId"])
                    else 60
                    if is_pixverse_model(params["modelId"])
                    else 45
                    if is_happywan_model(params["modelId"])
                    else 30
                    if is_seedance25_model(params["modelId"])
                    or is_seedance26_model(params["modelId"])
                    or is_wan3_model(params["modelId"])
                    else 15
                    if is_external_video_model(params["modelId"])
                    else 20
                    if is_ltx_model(params["modelId"]) or "_animate-" in params["modelId"]
                    else 10
                )
                if not minimum <= duration <= maximum:
                    raise ValueError(f"Video duration must be between {minimum} and {maximum}")
            keyframe["frames"] = calculate_video_frames(
                params["modelId"],
                duration,
                params.get("fps", 30 if is_wan3_model(params["modelId"]) else 24),
            )
            frames_duration = duration
        # MiniMax H3 intermediate keyframes: frame indices are checked against the
        # frame count resolved just above, from ``frames`` or ``duration``.
        _apply_h3_keyframes(keyframe, params, frames_duration)
        if params.get("sam2Coordinates") is not None:
            keyframe["sam2Coordinates"] = json.dumps(
                params["sam2Coordinates"], separators=(",", ":")
            )
        if params.get("trimEndFrame"):
            keyframe["trimEndFrame"] = True
        # LTX 2.5/2.3 v2v sends the name and a 0-1 strength. MiniMax H3 Control also
        # takes a 0-1 strength (the model author's documented range; higher values
        # break the video), plus preprocess and the guidance window, which only it
        # reads, so they are sent only for that model. Without a controlNet, the
        # server runs MiniMax H3 Control with depth.
        if (
            params.get("controlNet")
            and not is_happywan_model(params["modelId"])
            and not is_pixverse_model(params["modelId"])
        ):
            control = params["controlNet"]
            is_h3_control = is_minimax_h3_control_model(params["modelId"])
            raw = {"name": control["name"]}
            if control.get("strength") is not None:
                raw["controlStrength"] = _validate_number(
                    control["strength"],
                    minimum=0,
                    maximum=1,
                    property_name="strength",
                )
            if is_h3_control:
                for source, target in (
                    ("preprocess", "preprocess"),
                    ("guidanceStart", "controlGuidanceStart"),
                    ("guidanceEnd", "controlGuidanceEnd"),
                ):
                    if control.get(source) is not None:
                        raw[target] = control[source]
                # With a still referenceMask, keep the source's own pixels outside the mask
                # (worker 1.0.263+). Sent only when true; the server refuses it otherwise.
                if control.get("preserveUnmasked") is not None:
                    if not isinstance(control["preserveUnmasked"], bool):
                        raise ValueError("controlNet.preserveUnmasked must be a boolean")
                    if control["preserveUnmasked"]:
                        raw["preserveUnmasked"] = True
            keyframe["currentControlNetsJob"] = [raw]
        if params.get("width") and params.get("height"):
            # Seedance, HappyWan, and PixVerse are exempt from the 480px minimum: the server
            # reads only a ratio and a resolution band (by area) from their canvas,
            # and 21:9 480p is 992x432 (while HappyWan 21:9 1080p is 2206x946).
            if (
                is_minimax_h3_model(params["modelId"])
                or is_seedance_model(params["modelId"])
                or is_happywan_model(params["modelId"])
                or is_pixverse_model(params["modelId"])
            ):
                keyframe["width"] = params["width"]
                keyframe["height"] = params["height"]
            else:
                keyframe["width"] = _validate_number(
                    params["width"], minimum=480, property_name="Video width"
                )
                keyframe["height"] = _validate_number(
                    params["height"], minimum=480, property_name="Video height"
                )
        if is_happywan_model(params["modelId"]) or is_pixverse_model(params["modelId"]):
            keyframe.pop("steps", None)
            keyframe.pop("guidanceScale", None)
            if is_happywan_uncensored_model(params["modelId"]) or (
                is_pixverse_model(params["modelId"]) and params.get("seed") == -1
            ):
                keyframe.pop("seed", None)
        keyframe["comfySampler"] = _validate_option(params.get("sampler"), options, "sampler")
        keyframe["comfyScheduler"] = _validate_option(params.get("scheduler"), options, "scheduler")
        if is_upscale:
            keyframe.update(
                upscaleResolution=upscale_resolution,
                steps=1,
                seed=0 if params.get("seed") is None else int(params["seed"]),
            )
            # FlashVSR keeps its 5.83.0 key order on the wire; RelayVSR sends neither option.
            if not is_relay_vsr_model(params["modelId"]):
                keyframe.update(
                    detailPreference=params.get("detailPreference") or "stable",
                    processingSpeed=params.get("processingSpeed") or "stable",
                )
            keyframe.update(generateAudio=True, interpolation="none")
            if upscale_frames is not None:
                # The validated source count, as an int (158.0 is sent as 158).
                keyframe["frames"] = upscale_frames

    else:
        if params["modelId"] in SEED_AUDIO_MODELS:
            for field in (
                "seedAudioOperation",
                "seedAudioDubbing",
                "seedAudioInclude",
                "referenceAudioUrls",
                "referenceVideoUrls",
                "referenceImageUrls",
                "seedAudioQuoteId",
                "seedAudioSampleRate",
                "seedAudioSpeechRate",
                "seedAudioPitchRate",
                "seedAudioLoudnessRate",
            ):
                if params.get(field) is not None:
                    keyframe[field] = params[field]
        for field in (
            "duration",
            "bpm",
            "timesignature",
            "language",
            "lyrics",
            "keyscale",
            "composerMode",
            "promptStrength",
            "creativity",
            "shift",
            "speaker",
            "instruct",
            "speechDelivery",
            "speechCaptions",
            "referenceText",
            "fullText",
        ):
            if params.get(field) is not None:
                keyframe[field] = params[field]
        if params.get("speechOptions") is not None:
            options = params["speechOptions"]
            keyframe["speechOptions"] = (
                normalize_params(options) if isinstance(options, dict) else options
            )
        if params.get("referenceAudio"):
            keyframe["hasReferenceAudio"] = True
        keyframe["comfySampler"] = _validate_option(params.get("sampler"), options, "sampler")
        keyframe["comfyScheduler"] = _validate_option(params.get("scheduler"), options, "scheduler")

    template["keyFrames"] = [keyframe]
    template.update(
        {
            # No utility workflow has intermediate images to preview:
            # segmentation returns one mask and Pixal3D a 3D reconstruction.
            "previews": 0
            if is_ming_layer
            or is_segmentation_model(params["modelId"])
            or is_pixal3d_model(params["modelId"])
            else params.get("numberOfPreviews", 0)
            if project_type == "image"
            else 0,
            # Segmentation is deterministic: it takes no seed, so N copies of
            # one source are N identical masks at N times the price.
            "numberOfImages": 1
            if is_segmentation_model(params["modelId"])
            else params.get("numberOfMedia") or 1,
            "jobID": project_id,
            "disableSafety": bool(params.get("disableNSFWFilter")),
            "tokenType": params.get("tokenType"),
            "billingMode": params.get("billingMode"),
            # Pixal3D returns a binary glTF and segmentation a lossless mask
            # PNG, so neither format may be overridden into something the worker
            # will not produce. jpg would quantize a soft matte and flatten a
            # cutout's alpha away.
            "outputFormat": "glb"
            if is_pixal3d_model(params["modelId"])
            else "png"
            if is_segmentation_model(params["modelId"])
            else params.get("outputFormat")
            or ("mp3" if project_type == "audio" else "mp4" if project_type == "video" else "png"),
            **workload_attribution_to_wire_fields(params.get("attribution")),
        }
    )
    if is_ming_layer and "mingLayers" in params:
        template["mingLayers"] = copy.deepcopy(params["mingLayers"])
    if params.get("network"):
        template["network"] = params["network"]
    if project_type == "video" and is_seedance_model(params["modelId"]):
        template["supportsSeedanceImageConsent"] = True
    if params.get("retainFailureMessage") is True:
        template["retainFailureMessage"] = True
    if project_type == "image" and params.get("transparentBackground") is True:
        template["transparentBackground"] = True
    if "priorityMode" in params:
        if not isinstance(params["priorityMode"], bool):
            raise ValueError("Priority mode must be true or false.")
        template["priorityMode"] = params["priorityMode"]
    if project_type == "image" and "embedPromptMetadata" in params:
        if not isinstance(params["embedPromptMetadata"], bool):
            raise ValueError("embedPromptMetadata must be a boolean")
        template["embedPromptMetadata"] = params["embedPromptMetadata"]
    if params.get("appSource"):
        template["appSource"] = params["appSource"]
    if params.get("promptExpanded") is not None:
        template["promptExpanded"] = params["promptExpanded"]
    # JSON.stringify in the JS client omits undefined keys.
    return {key: value for key, value in template.items() if value is not None}


class Job(DataEntity):
    def __init__(self, data: dict[str, Any], project: Project, api: ProjectsApi) -> None:
        super().__init__({"waitingReason": None, **data})
        self._project = project
        self._api = api
        self._enhancement_project: Project | None = None
        self._enhancement_listener: Any = None
        self._runtime_timeout: asyncio.TimerHandle | None = None
        # Identifies the budget this job is currently running; see
        # `_runtime_timeout_elapsed`.
        self._runtime_timeout_generation = 0
        self.on("updated", self._handle_updated)
        if self.status == "processing":
            self._start_runtime_timeout()

    @property
    def id(self) -> str:
        return self._data["id"]

    @property
    def project_id(self) -> str:
        return self._data["projectId"]

    projectId = project_id

    @property
    def status(self) -> str:
        return self._data["status"]

    @property
    def finished(self) -> bool:
        return self.status in {"completed", "failed", "canceled"}

    @property
    def progress(self) -> int:
        if self.status == "completed":
            return 100
        external = self._data.get("externalProgress")
        if (
            isinstance(external, (int, float))
            and not isinstance(external, bool)
            and math.isfinite(external)
        ):
            return max(0, min(100, round(external * 100 if 0 <= external <= 1 else external)))
        count = self._data.get("stepCount", 0)
        if count:
            return max(0, min(100, round(self._data.get("step", 0) / count * 100)))
        started = self._data.get("etaStartedAt")
        eta = self.eta
        if isinstance(started, datetime) and isinstance(eta, datetime):
            total = (eta - started).total_seconds()
            if math.isfinite(total) and total > 0:
                elapsed = (_now() - started).total_seconds()
                if not math.isfinite(elapsed) or elapsed <= 0:
                    return 1
                return max(1, min(95, round(elapsed / total * 100)))
        return 0

    @property
    def step(self) -> int:
        return self._data.get("step", 0)

    @property
    def step_count(self) -> int:
        return self._data.get("stepCount", 0)

    stepCount = step_count

    @property
    def seed(self) -> int | None:
        return self._data.get("seed")

    @property
    def result_url(self) -> str | None:
        return self._data.get("resultUrl")

    resultUrl = result_url

    @property
    def last_frame_url(self) -> str | None:
        """Exported final-frame image URL (Seedance 2.5/2.6 or MiniMax H3 ``returnLastFrame``)."""

        return self._data.get("lastFrameUrl")

    lastFrameUrl = last_frame_url

    @property
    def has_speech_captions(self) -> bool | None:
        """Whether an opted-in speech recording has downloadable word timings and subtitles."""
        return self._data.get("hasSpeechCaptions")

    hasSpeechCaptions = has_speech_captions

    async def get_speech_captions_url(self, format: str) -> str:
        """Mint a fresh owner-authorized URL for this recording's SRT or timing JSON."""
        if format not in ("srt", "json"):
            raise ValueError("Choose srt or json")
        return await self._api.media_download_url(
            {
                "jobId": self.project_id,
                "id": self.id,
                "type": "complete",
                "artifact": "speechCaptionsJson" if format == "json" else "speechCaptionsSrt",
            }
        )

    getSpeechCaptionsUrl = get_speech_captions_url

    @property
    def seedance_draft(self) -> bool | None:
        """Whether this completed Seedance 2.5 job is a finalizable draft."""
        return self._data.get("seedanceDraft")

    seedanceDraft = seedance_draft

    @property
    def seedance_draft_expires_at(self) -> str | None:
        """ISO 8601 expiry reported for this draft by the server."""
        return self._data.get("seedanceDraftExpiresAt")

    seedanceDraftExpiresAt = seedance_draft_expires_at

    @property
    def seedance_draft_job_id(self) -> str | None:
        """Sogni job ID of the draft that this finalized video used."""
        return self._data.get("seedanceDraftJobId")

    seedanceDraftJobId = seedance_draft_job_id

    @property
    def seedance_draft_final_resolution(self) -> str | None:
        """Explicit draft finalization resolution, only when reported by the server."""
        return self._data.get("seedanceDraftFinalResolution")

    seedanceDraftFinalResolution = seedance_draft_final_resolution

    @property
    def seed_audio_artifacts(self) -> list[dict[str, Any]] | None:
        """Files belonging to a Seed Audio take, including stems and subtitles."""
        return self._data.get("seedAudioArtifacts")

    seedAudioArtifacts = seed_audio_artifacts

    async def get_seed_audio_artifact_url(self, artifact_id: str) -> str:
        """Mint a fresh download for a file in this job's manifest."""
        if not any(item.get("id") == artifact_id for item in self.seed_audio_artifacts or []):
            raise ValueError("This job does not contain the requested Seed Audio file.")
        return await self._api.media_download_url(
            {
                "jobId": self.project_id,
                "id": self.id,
                "type": "complete",
                "artifact": "seedAudio",
                "seedAudioArtifactId": artifact_id,
            }
        )

    getSeedAudioArtifactUrl = get_seed_audio_artifact_url

    async def get_last_frame_url(self) -> str:
        """Refresh the signed URL for an exported final frame."""

        url = await self._api.media_download_url(
            {
                "jobId": self.project_id,
                "id": self.id,
                "type": "complete",
                "artifact": "lastFrame",
            }
        )
        self._update({"lastFrameUrl": url})
        return url

    getLastFrameUrl = get_last_frame_url

    @property
    def provenance(self) -> dict[str, Any] | None:
        """Worker-attested input/output hashes for this result, when available.

        Every field is optional: ordinary projects and older workers emit no
        receipt at all. Hashes are lowercase SHA-256 hex digests when present.
        """

        return self._data.get("provenance")

    @property
    def layers(self) -> list[dict[str, Any]] | None:
        """Seedream layer decomposition: the RGBA PNG layers above the base image,
        ordered by ``zIndex`` (1-99), each with its ``boundingBox`` on the base and,
        on Seedream 5.5 text layers, optional ``textRecognition``. ``resultUrl``
        is the base image. ``None`` for every other job."""

        return self._data.get("layers")

    @property
    def layer_set(self) -> MingLayerSet | None:
        """Composite canvas and front-to-back editable PNGs for a completed Ming job."""
        return self._data.get("layerSet") if self.has_result_media else None

    layerSet = layer_set

    async def get_layer_url(self, z_index: int) -> str:
        """Mint a fresh PNG URL by zIndex from a Ming layer set or a Seedream layer list."""
        if self.layer_set:
            layers = self.layer_set["layers"] if _is_safe_integer(z_index) else []
        else:
            layers = self.layers or []
        if self.status != "completed" or not any(
            layer.get("zIndex") == z_index for layer in layers
        ):
            raise RuntimeError("Layer is not available")
        return await self._api.download_url(
            {
                "jobId": self.project_id,
                "imageId": self.id,
                "type": "complete",
                "layerIndex": z_index,
            }
        )

    getLayerUrl = get_layer_url

    @property
    def image_url(self) -> str | None:
        return self.result_url or self.preview_url

    imageUrl = image_url

    @property
    def preview_url(self) -> str | None:
        return self._data.get("previewUrl")

    previewUrl = preview_url

    @property
    def error(self) -> dict[str, Any] | None:
        return self._data.get("error")

    @property
    def is_nsfw(self) -> bool:
        """Whether the server withheld this job's media for sensitive content.

        The render ran with the Sensitive Content Filter ON, a signal fired, and
        there is no media to download. Unchanged from every earlier release: a
        render the artist made with the filter OFF is delivered and merely
        labelled, and reports False here. Read :attr:`nsfw_detected` for that and
        decide from the viewer's own current filter setting whether to blur it.
        """

        return bool(self._data.get("isNSFW"))

    isNSFW = is_nsfw

    @property
    def nsfw_detected(self) -> bool:
        """Whether the safety signal is a label on delivered media, not a withhold.

        True only when the artist rendered with the filter off, in which case
        :attr:`result_url` is available like any other completed job.
        """

        return bool(self._data.get("nsfwDetected"))

    nsfwDetected = nsfw_detected

    @property
    def nsfw_sources(self) -> list[str]:
        """Which safety signals fired: ``prompt`` and/or ``image``.

        Empty when none fired or none were reported.
        """

        return list(self._data.get("nsfwSources") or [])

    nsfwSources = nsfw_sources

    @property
    def is_withheld(self) -> bool:
        """Whether the server withheld this job's media for sensitive content.

        True only for a job that ran with the Sensitive Content Filter ON; it
        means no media exists to download.
        """

        return self.is_nsfw and not self.nsfw_detected

    isWithheld = is_withheld

    @property
    def has_result_media(self) -> bool:
        """Whether a result media file exists for download.

        Media existence, not a content judgement. A render the artist made with
        the Sensitive Content Filter off is delivered even when a safety signal
        fired on it (see :attr:`nsfw_detected`), so it has media like any other
        result. Only a job the server actually withheld has none.
        """

        return self.status == "completed" and not self.is_withheld

    hasResultMedia = has_result_media

    @property
    def type(self) -> str:
        """Media type produced by this job's model: image, video, audio, or model.

        When neither the model catalog nor the SDK knows the model, this is the
        type the project was created with.
        """

        params = self._project.params
        return (
            self._api._result_media_kind(
                model_id=params.get("modelId"), project_type=params.get("type")
            )
            or self._project.type
        )

    @property
    def worker_name(self) -> str | None:
        return self._data.get("workerName")

    workerName = worker_name

    @property
    def job_index(self) -> int | None:
        """This render's position in its project.

        Unlike ``id``, which each worker mints afresh, it stays the same when the
        server moves the render to another worker.
        """

        return self._data.get("jobIndex")

    jobIndex = job_index

    @property
    def waiting_reason(self) -> dict[str, Any] | None:
        """Current server explanation for this result's wait, when available."""
        return copy.deepcopy(self._data.get("waitingReason"))

    waitingReason = waiting_reason

    @property
    def eta(self) -> datetime | None:
        return self._data.get("eta")

    @property
    def eta_seconds(self) -> int | float | None:
        return self._data.get("etaSeconds")

    etaSeconds = eta_seconds

    @property
    def eta_range(self) -> dict[str, float] | None:
        return self._data.get("etaRange")

    etaRange = eta_range

    @property
    def enhanced_image(self) -> dict[str, Any] | None:
        project = self._enhancement_project
        if project is None:
            return None
        job = project.jobs[0] if project.jobs else None

        async def result_url() -> str | None:
            return await job.get_result_url() if job is not None else None

        return {
            "status": project.status,
            "progress": project.progress,
            "result": job.result_url if job is not None else None,
            "error": project.error,
            "get_result_url": result_url,
            "getResultUrl": result_url,
        }

    enhancedImage = enhanced_image

    @property
    def _audio_content_type(self) -> str:
        return _audio_content_type_for(self._project.params)

    @property
    def _image_content_type(self) -> str | None:
        return _image_content_type_for(self._project.params)

    async def _mint_result_url(self) -> str:
        """Ask the server for a download URL without recording it on the job.

        Split out of :meth:`get_result_url` so a caller that is already building
        a delta can put the URL in the *same* update as the status change.
        """

        return await self._api._mint_job_result_url(
            project_id=self.project_id,
            job_id=self.id,
            kind=self.type,
            audio_content_type=self._audio_content_type,
            image_content_type=self._image_content_type,
        )

    async def get_result_url(self) -> str:
        if self.result_url:
            return self.result_url
        if self.status != "completed":
            raise RuntimeError("Job is not completed yet")
        url = await self._mint_result_url()
        self._update({"resultUrl": url})
        return url

    getResultUrl = get_result_url

    @property
    def encrypted(self) -> bool:
        """Whether this job's project was submitted with encrypted media.

        Read its result with :meth:`get_result_data`, which returns it decrypted.
        """

        return self._project.encrypted

    async def get_result_data(self) -> bytes:
        """Download the result. Encrypted results are returned decrypted."""

        if not self.has_result_media:
            raise RuntimeError("No result media available")
        data = await self._api.client.rest.get_bytes(await self.get_result_url())
        if not self.encrypted:
            return data
        media_encryption = self._api._media_encryption
        if media_encryption is None or not media_encryption._opted_in:
            return data
        return await media_encryption._open_if_encrypted(data)

    getResultData = get_result_data

    async def _enhancement_size(self) -> tuple[int, int] | None:
        """The parent render's canvas as explicit dimensions.

        The enhancer is a different model from the parent, and models do not
        share size-preset ids, so a preset is resolved against the parent's own
        model. ``None`` when the parent used its model's default size.
        Kandinsky ImageSR 2.0's width and height are its source, so its canvas
        is the source times the scale of its ``templateVariant`` (x2 when omitted).
        """
        params = self._project.params
        preset = params.get("sizePreset")
        if not preset or preset == "custom":
            width, height = params.get("width"), params.get("height")
            if not (width and height):
                return None
            size = (width, height)
        else:
            network = params.get("network") or _ENHANCEMENT_DEFAULTS["network"]
            presets = await self._api.get_size_presets(network, params.get("modelId", ""))
            match = next((item for item in presets if item.get("id") == preset), None)
            if match is None:
                raise ValueError(
                    f'Size preset "{preset}" is not available for {params.get("modelId")}'
                )
            size = (match["width"], match["height"])
        if params.get("modelId") == KANDINSKY_IMAGESR2_MODEL_ID:
            variant = params.get("templateVariant") or KANDINSKY_IMAGESR2_DEFAULT_VARIANT
            scale = KANDINSKY_IMAGESR2_VARIANTS[variant]
            size = (size[0] * scale, size[1] * scale)
        return size

    async def enhance(
        self,
        strength: str,
        overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str | None:
        """Enhance the image with Krea 2 Turbo at the same size.

        ``light`` repaints the least of the image (denoise 0.15), ``heavy`` the
        most (0.49).
        """
        if self._project.params.get("type") != "image" or self.type != "image":
            raise RuntimeError("Enhancement is only available for images")
        # A segmentation result reports ``type == "image"`` and would otherwise
        # sail through the guard above, then be submitted as the starting image
        # of a paid enhancement render. A mask PNG (or its cut-out) has no
        # prompt-to-pixels relationship to enhance, so this spends real Spark on
        # a nonsense render.
        if is_segmentation_model(self._project.params.get("modelId", "")):
            raise RuntimeError("Enhancement is not available for segmentation masks")
        if self.status != "completed":
            raise RuntimeError("Job is not completed yet")
        # Only withheld media is unusable here. Media the artist rendered with the
        # filter off exists and can be enhanced like any other result.
        if self.is_withheld:
            raise RuntimeError("Job did not pass NSFW filter")

        values = _nested_params(normalize_params(overrides, **kwargs))
        if self._enhancement_project is not None and self._enhancement_listener is not None:
            self._enhancement_project.off("updated", self._enhancement_listener)
        self._enhancement_project = None
        self._enhancement_listener = None

        size = await self._enhancement_size()
        params = dict(_ENHANCEMENT_DEFAULTS)
        params.update(
            {
                "type": "image",
                "positivePrompt": values.get("positivePrompt")
                or self._project.params.get("positivePrompt", ""),
                "stylePrompt": values.get("stylePrompt")
                or self._project.params.get("stylePrompt", ""),
                "tokenType": values.get("tokenType") or self._project.params.get("tokenType"),
                "seed": self.seed if self.seed is not None else self._project.params.get("seed"),
                "startingImage": await self.get_result_data(),
                "startingImageStrength": 1 - _enhancement_strength(strength),
            }
        )
        if size is not None:
            params.update({"sizePreset": "custom", "width": size[0], "height": size[1]})
        media_encryption = self._api._media_encryption
        if (
            self._project._media_encryption_requested
            and media_encryption is not None
            and media_encryption._opted_in
        ):
            params["mediaEncryption"] = True
        saved_uploads = values.get("savedUploads")
        if saved_uploads is None:
            saved_uploads = self._project.params.get("savedUploads")
        if saved_uploads is not None:
            params["savedUploads"] = saved_uploads
        project = await self._api.create(params)
        self._enhancement_project = project

        def updated(_keys: Any) -> None:
            self.emit("updated", ["enhancedImage"])

        self._enhancement_listener = updated
        project.on("updated", updated)
        results = await project.wait_for_completion()
        return results[0] if results else None

    async def _sync_with_rest_data(self, data: dict[str, Any]) -> None:
        delta: dict[str, Any] = {
            "step": data.get("performedSteps", self.step),
            "workerName": (
                data.get("worker", {}).get("name")
                if isinstance(data.get("worker"), dict)
                else self.worker_name
            ),
            "seed": data.get("seedUsed", self.seed),
            "isNSFW": bool(data.get("triggeredNSFWFilter")),
            "nsfwDetected": data.get("nsfwDetected") is True,
        }
        if _job_index(data.get("jobIndex")) is not None:
            delta["jobIndex"] = data["jobIndex"]
        if data.get("nsfwSources") is not None:
            delta["nsfwSources"] = list(data.get("nsfwSources") or [])
        if data.get("result"):
            delta["provenance"] = data["result"]
        model_id = self._project.params.get("modelId")
        if model_id == MING_LAYER_MODEL_ID:
            if layer_set := ming_layers.layer_set_from_raw_job(model_id, data):
                delta["layerSet"] = layer_set
            elif data.get("reason") == "artistCanceled":
                delta["layerSet"] = None
        elif isinstance(data.get("result"), dict):
            if layers := _image_layers_from_result(data["result"].get("layers")):
                delta["layers"] = layers
        if isinstance(data.get("result"), dict) and data["result"].get("seedAudioArtifacts"):
            delta["seedAudioArtifacts"] = data["result"]["seedAudioArtifacts"]
        delta.update(_video_export_fields(data))
        status = _JOB_STATUS_MAP.get(data.get("status"))
        if status:
            delta["status"] = status
        direct_url = _raw_result_url(data)
        if not self.result_url and direct_url:
            delta["resultUrl"] = direct_url
        # Mint into the same delta that carries the status change. `_handle_updated`
        # emits `completed` with `result_url` the moment status flips, and a later
        # update carrying only `resultUrl` has no `status` key, so it never emits
        # again: minting after `_update` hands every listener a `None` payload.
        #
        # Withheld media has nothing to mint. Labelled-but-delivered media does.
        # A record claiming both resolves to withheld, the safe reading.
        if (
            not self.result_url
            and not delta.get("resultUrl")
            and status == "completed"
            and not (bool(data.get("triggeredNSFWFilter")) and data.get("nsfwDetected") is not True)
        ):
            try:
                delta["resultUrl"] = await self._mint_result_url()
            except Exception:
                _LOGGER.exception("Failed to mint result URL for job %s", self.id)
        self._update(delta)

    def _update(self, delta: dict[str, Any]) -> None:
        clear_waiting = delta.get("status") in {
            "initiating",
            "processing",
            "completed",
            "failed",
            "canceled",
        }
        if clear_waiting:
            delta = {**delta, "waitingReason": None}
        if "eta" in delta and isinstance(delta.get("eta"), datetime):
            delta["etaSeconds"] = round((delta["eta"] - _now()).total_seconds())
            if not isinstance(self._data.get("etaStartedAt"), datetime):
                delta.setdefault("etaStartedAt", _now())
        super()._update(delta)
        if clear_waiting:
            self._project._clear_job_waiting_reason(self.id, self.job_index)
        # Queue metadata is not worker activity and must not restart a budget
        # that a requeue event just stopped.
        if self.status == "processing" and set(delta) != {"waitingReason"}:
            self._start_runtime_timeout()
        elif self.finished:
            self._stop_runtime_timeout()

    def _runtime_limit_seconds(self) -> float:
        network = self._project.params.get("network")
        if network not in {"fast", "relaxed"}:
            network = self._api._current_network()
        if network not in {"fast", "relaxed"}:
            network = "relaxed"
        media = self._project.type if self._project.type in {"video", "audio"} else "image"
        floor = _RUNTIME_LIMIT_FLOOR_SECONDS[network][media]
        eta = self._data.get("etaSeconds")
        eta_budget = (
            float(eta) * _RUNTIME_LIMIT_ETA_MULTIPLIER
            if isinstance(eta, (int, float)) and not isinstance(eta, bool) and eta > 0
            else 0
        )
        return min(_RUNTIME_LIMIT_MAX_SECONDS, max(floor, eta_budget))

    def _start_runtime_timeout(self) -> None:
        if self._runtime_timeout is not None or self.finished:
            return
        limit = self._runtime_limit_seconds()
        self._runtime_timeout_generation += 1
        self._runtime_timeout = asyncio.get_running_loop().call_later(
            limit, self._runtime_timeout_elapsed, limit, self._runtime_timeout_generation
        )

    def _runtime_timeout_elapsed(self, limit: float, generation: int) -> None:
        # Only the budget this job is currently running may act. A job that the
        # server moved to another worker keeps this same instance and is
        # `processing` again under its new attempt, so status alone cannot tell
        # the departed worker's budget from the live one -- and acting on the
        # stale one cancels the whole project on the server, retry included.
        if self._runtime_timeout is None or generation != self._runtime_timeout_generation:
            return
        self._runtime_timeout = None
        if self.status == "processing" and not self._project.finished:
            self._project._handle_job_runtime_timeout(self, limit)

    def _stop_runtime_timeout(self) -> None:
        if self._runtime_timeout is not None:
            self._runtime_timeout.cancel()
            self._runtime_timeout = None

    def _handle_updated(self, keys: list[str]) -> None:
        if any(key in keys for key in ("step", "stepCount", "externalProgress", "eta")):
            self.emit("progress", self.progress)
        if "status" in keys and self.status == "completed":
            self.emit("completed", self.result_url)
        if "status" in keys and self.status == "failed":
            self.emit("failed", self.error)


class Project(DataEntity):
    def __init__(
        self,
        params: dict[str, Any],
        api: ProjectsApi,
        *,
        id: str | None = None,
        recovered: bool = False,
    ) -> None:
        """
        :param id: Reuse a server-known project id instead of minting a new one.
            Used when a project is rebuilt from a recovery snapshot.
        :param recovered: Mark the project as rebuilt from a server snapshot
            rather than created by this client.
        """

        super().__init__(
            {
                "id": id or new_id(),
                "startedAt": _now(),
                "params": params,
                "queuePosition": -1,
                "waitingReason": None,
                "jobWaitingReasons": [],
                "status": "pending",
            }
        )
        self._api = api
        self._recovered = bool(recovered)
        self._media_encrypted = False
        self._media_encryption_requested = params.get("mediaEncryption") is True
        self._jobs: list[Job] = []
        self._queue_revision = 0
        self._completion = asyncio.get_running_loop().create_future()
        self._last_emitted_progress = -1
        self._last_updated = _now()
        self._failed_sync_attempts = 0
        self._timeout_handle: asyncio.TimerHandle | None = None
        self.on("updated", self._handle_updated)
        self._arm_timeout()

    def _dispose(self) -> None:
        """Stop local watchdogs for a project that was never submitted."""
        if self._timeout_handle is not None:
            self._timeout_handle.cancel()
            self._timeout_handle = None
        for job in self._jobs:
            job._stop_runtime_timeout()
        self.remove_all_listeners()
        if not self._completion.done():
            self._completion.cancel()

    @property
    def id(self) -> str:
        return self._data["id"]

    @property
    def started_at(self) -> datetime:
        """When this client started - or, for a recovered project, first learned about - it."""

        return self._data["startedAt"]

    startedAt = started_at

    @property
    def recovered(self) -> bool:
        """True when this project was rebuilt from a server snapshot.

        After a reconnect, a restart, or in a second client sharing the account,
        instead of being created by this client. Its :attr:`params` are
        reconstructed from the original request and omit asset inputs (starting
        images, reference media).
        """

        return self._recovered

    @property
    def encrypted(self) -> bool:
        """Whether this project was submitted with encrypted media.

        Read its results with ``job.get_result_data()``, which returns them decrypted.
        """

        return self._media_encrypted or self._media_encryption_requested

    def _mark_media_encrypted(self) -> None:
        self._media_encrypted = True

    def _mark_media_encryption_requested(self) -> None:
        self._media_encryption_requested = True

    @property
    def params(self) -> dict[str, Any]:
        return self._data["params"]

    @property
    def type(self) -> str:
        return self.params["type"]

    @property
    def status(self) -> str:
        return self._data["status"]

    @property
    def finished(self) -> bool:
        return self.status in {"completed", "failed", "canceled"}

    @property
    def error(self) -> dict[str, Any] | None:
        return self._data.get("error")

    @property
    def eta(self) -> datetime | None:
        return self._data.get("eta")

    @property
    def queue_position(self) -> int:
        return self._data["queuePosition"]

    queuePosition = queue_position

    @property
    def estimated_start_at(self) -> datetime | None:
        return self._data.get("estimatedStartAt")

    estimatedStartAt = estimated_start_at

    @property
    def queue_status(self) -> str | None:
        return self._data.get("queueStatus")

    queueStatus = queue_status

    @property
    def waiting_reason(self) -> dict[str, Any] | None:
        """Current server explanation for queued work, independent of project status."""
        return copy.deepcopy(self._data.get("waitingReason"))

    waitingReason = waiting_reason

    @property
    def job_waiting_reasons(self) -> list[dict[str, Any]]:
        """Queued result positions; an image ID may not exist until a worker starts."""
        return copy.deepcopy(self._data.get("jobWaitingReasons") or [])

    jobWaitingReasons = job_waiting_reasons

    @property
    def pay_as_you_go(self) -> dict[str, Any] | None:
        """The server's offer to run this waiting plan project on Premium Spark now.

        ``{"available": True, "costInSpark": "12", "coveredByPremiumSpark": True}``
        while an Unlimited plan project waits and a card outside the plan's pool
        could start it now; ``None`` otherwise, and always on servers without the
        offer. Needs the default ``projectQueue`` socket event subscription.
        Nothing is charged until :meth:`switch_to_premium_spark` is called.
        """
        offer = self._data.get("payAsYouGo")
        return dict(offer) if offer else None

    payAsYouGo = pay_as_you_go

    async def switch_to_premium_spark(self, *, timeout: float | None = None) -> dict[str, Any]:
        """Run this waiting plan project on Premium Spark now.

        ``switched`` means it was charged once, ``refused`` that this request
        costs nothing, and ``unknown`` that it may have been charged; see
        :meth:`ProjectsApi.switch_to_premium_spark`.
        """
        return await self._api.switch_to_premium_spark(self.id, timeout=timeout)

    switchToPremiumSpark = switch_to_premium_spark

    def _set_queue_state(
        self,
        data: dict[str, Any],
        revision: int | None = None,
        *,
        pay_as_you_go: Any = _KEEP_OFFER,
    ) -> None:
        if self.finished or (revision is not None and revision != self._queue_revision):
            return
        self._queue_revision += 1
        count = int(self.params.get("numberOfMedia", 1))
        entries = normalize_job_waiting_reasons(data.get("jobWaitingReasons"), count)
        waiting = normalize_waiting_reason(data.get("waitingReason"))
        current = []
        for entry in entries:
            local = next(
                (
                    job
                    for job in self._jobs
                    if (
                        (entry.get("imgID") and str(job.id).upper() == entry["imgID"].upper())
                        or job.job_index == entry["jobIndex"]
                    )
                ),
                None,
            )
            if local is None or local.status == "pending":
                current.append(entry)
        if isinstance(data.get("jobWaitingReasons"), list) and data["jobWaitingReasons"]:
            waiting = current[0]["waitingReason"] if current else None
        entries = current
        delta: dict[str, Any] = {"waitingReason": waiting, "jobWaitingReasons": entries}
        if pay_as_you_go is not _KEEP_OFFER:
            # One update, so a single queueChanged carries the offer with the reasons.
            delta["payAsYouGo"] = normalize_pay_as_you_go_offer(pay_as_you_go)
        self._update(delta)

    def _clear_job_waiting_reason(self, job_id: str, job_index: int | None) -> None:
        # Even an unchanged live assignment invalidates an older HTTP snapshot.
        self._queue_revision += 1
        previous = self._data.get("jobWaitingReasons") or []
        entries = [
            entry
            for entry in previous
            if not (
                (entry.get("imgID") and entry["imgID"].upper() == str(job_id).upper())
                or (job_index is not None and entry["jobIndex"] == job_index)
            )
        ]
        # A started result ends any Premium Spark offer: the switch needs every result waiting.
        has_offer = self._data.get("payAsYouGo") is not None
        if entries != previous or (not entries and self.waiting_reason is not None) or has_offer:
            self._update(
                {
                    "waitingReason": entries[0]["waitingReason"] if entries else None,
                    "jobWaitingReasons": entries,
                    "payAsYouGo": None,
                }
            )

    @property
    def jobs(self) -> list[Job]:
        return list(self._jobs)

    @property
    def result_urls(self) -> list[str]:
        return [job.result_url for job in self._jobs if job.result_url]

    resultUrls = result_urls

    @property
    def progress(self) -> int:
        if self.status == "completed":
            return 100
        count = max(1, int(self.params.get("numberOfMedia", 1)))
        return max(0, min(100, round(sum(job.progress for job in self._jobs) / count)))

    async def wait_for_completion(self, timeout: float | None = None) -> list[str]:
        """Wait for every job to settle and return the result URLs.

        :param timeout: Seconds to wait, or ``None`` to wait indefinitely.

        A timeout raises :class:`asyncio.TimeoutError` but does **not** cancel
        the project: the render continues on the Supernet and this coroutine can
        be awaited again. Size the timeout against real end-to-end time (queue
        wait plus render), not render time alone -- ``estimate_video_cost`` and
        friends report ``estimatedTotalSeconds`` when the server has benchmark
        samples. Call :meth:`cancel` if you actually want the project stopped.
        """

        if self.status == "completed":
            return self.result_urls
        if self.status in {"failed", "canceled"}:
            if self._completion.done():
                return await self._completion
            raise ProjectError(
                self.error
                or {
                    "code": 0,
                    "message": "Project canceled"
                    if self.status == "canceled"
                    else "Project failed",
                }
            )
        if timeout is None:
            return await self._completion
        return await asyncio.wait_for(asyncio.shield(self._completion), timeout)

    waitForCompletion = wait_for_completion

    async def cancel(self) -> None:
        await self._api.cancel(self.id)

    def job(self, job_id: str) -> Job | None:
        return next((job for job in self._jobs if job.id == job_id), None)

    def _add_job(self, data: dict[str, Any]) -> Job:
        job = Job(data, self, self._api)
        self._jobs.append(job)

        def job_updated(_keys: Any) -> None:
            self._keep_alive()
            self.emit("updated", ["jobs"])

        job.on("updated", job_updated)
        job.on("completed", lambda _url: self.emit("jobCompleted", job))
        job.on("failed", lambda _error: self.emit("jobFailed", job))
        self.emit("jobStarted", job)
        self.emit("updated", ["jobs"])
        return job

    def _handle_updated(self, keys: list[str]) -> None:
        progress = self.progress
        if progress != self._last_emitted_progress:
            self._last_emitted_progress = progress
            self.emit("progress", progress)
        if self.finished and self._timeout_handle is not None:
            self._timeout_handle.cancel()
            self._timeout_handle = None
        if self.finished:
            for job in self._jobs:
                job._stop_runtime_timeout()
            forget = getattr(self._api, "_forget_submission", None)
            if callable(forget):
                forget(self.id)
        if ("status" in keys or "jobs" in keys) and self.status == "completed":
            all_started = len(self._jobs) >= int(self.params.get("numberOfMedia", 1))
            if all_started and all(job.finished for job in self._jobs):
                if not self._completion.done():
                    self._completion.set_result(self.result_urls)
                self.emit("completed", self.result_urls)
        if "status" in keys and self.status in {"failed", "canceled"}:
            error = self.error or {
                "code": 0,
                "message": "Project canceled" if self.status == "canceled" else "Project failed",
            }
            if not self._completion.done():
                self._completion.set_exception(ProjectError(error))
            if self.status == "failed":
                self.emit("failed", error)

    def _update(self, delta: dict[str, Any]) -> None:
        self._keep_alive()
        if delta.get("status") in {"completed", "failed", "canceled"}:
            self._queue_revision += 1
            delta = {**delta, "waitingReason": None, "jobWaitingReasons": [], "payAsYouGo": None}
        queue_changed = any(
            key in delta and self._data.get(key) != delta[key]
            for key in ("waitingReason", "jobWaitingReasons", "payAsYouGo")
        )
        if "jobWaitingReasons" in delta:
            entries = delta["jobWaitingReasons"]
            for job in self._jobs:
                entry = next(
                    (
                        item
                        for item in entries
                        if (
                            (item.get("imgID") and item["imgID"].upper() == str(job.id).upper())
                            or (job.job_index is not None and item["jobIndex"] == job.job_index)
                        )
                    ),
                    None,
                )
                job._update(
                    {
                        "waitingReason": entry["waitingReason"]
                        if entry and job.status == "pending"
                        else None
                    }
                )
        super()._update(delta)
        if queue_changed:
            self._api.emit(
                "queueChanged",
                {
                    "projectId": self.id,
                    "waitingReason": self.waiting_reason,
                    "jobWaitingReasons": self.job_waiting_reasons,
                    "payAsYouGo": self.pay_as_you_go,
                },
            )

    def _keep_alive(self) -> None:
        self._last_updated = _now()
        self._arm_timeout()

    def _arm_timeout(self) -> None:
        if self.finished:
            if self._timeout_handle is not None:
                self._timeout_handle.cancel()
                self._timeout_handle = None
            return
        if self._timeout_handle is not None:
            self._timeout_handle.cancel()
        self._timeout_handle = asyncio.get_running_loop().call_later(
            _PROJECT_TIMEOUT_SECONDS, self._timeout_elapsed
        )

    def _timeout_elapsed(self) -> None:
        self._timeout_handle = None
        if not self.finished:
            asyncio.create_task(self._check_for_timeout())

    def _handle_job_runtime_timeout(self, job: Job, limit_seconds: float) -> None:
        if self.finished or job.finished or job not in self._jobs:
            return
        limit = _format_runtime_limit(limit_seconds)
        job_error = {"code": 0, "message": f"Job exceeded the maximum runtime of {limit}"}
        asyncio.create_task(self._notify_runtime_timeout(job))
        for project_job in self._jobs:
            if not project_job.finished:
                project_job._update({"status": "failed", "error": job_error})
        self._update(
            {
                "status": "failed",
                "error": {
                    "code": 0,
                    "message": f"Job {job.id} exceeded the maximum runtime of {limit}; project canceled",
                },
            }
        )

    async def _notify_runtime_timeout(self, job: Job) -> None:
        try:
            await self._api._notify_project_timed_out(self.id)
        except Exception:
            _LOGGER.exception("Failed to cancel project %s after job %s timed out", self.id, job.id)

    async def _check_for_timeout(self) -> None:
        if self.finished:
            return
        if self._api._should_defer_project_timeouts(self.id):
            # Recovery owns the next check while the socket is down (the server
            # keeps rendering and hands the project back on reconnect) or while
            # the project's admission is being confirmed.
            self._keep_alive()
            return
        idle_seconds = (_now() - self._last_updated).total_seconds()
        if idle_seconds < _PROJECT_TIMEOUT_SECONDS:
            self._arm_timeout()
            return
        live_project_ids = await self._api._list_active_project_ids()
        if self.finished:
            return
        if live_project_ids is not None and self.id in live_project_ids:
            self._failed_sync_attempts = 0
            self._keep_alive()
            return
        revision = self._queue_revision
        try:
            resolved = await self._api.resolve_missing([self.id], attempts=1, delay_seconds=0)
            if self.finished:
                return
            resolution = resolved.get(self.id, {})
            state = resolution.get("state")
            if state in {"finished", "terminal"}:
                data = resolution["project"]
                if state == "terminal":
                    data = {
                        **data,
                        "status": "errored" if data["status"] == "failed" else "cancelled",
                    }
                await self._sync_to_server(data, revision)
            if state != "lost":
                self._failed_sync_attempts = 0
                if not self.finished:
                    self._keep_alive()
                return
        except RequestSessionError:
            # The session ended mid-check (sign-out, account change or the
            # client closing). That is not a failed sync, and the project no
            # longer has an owner to keep watching it for.
            return
        except Exception:
            # An inconclusive request must not cancel a potentially live render.
            self._failed_sync_attempts = 0
            self._keep_alive()
            return
        self._failed_sync_attempts += 1
        if self._failed_sync_attempts < _MAX_FAILED_SYNC_ATTEMPTS:
            self._arm_timeout()
            return
        with contextlib.suppress(Exception):
            await self._api._notify_project_timed_out(self.id)
        for job in self.jobs:
            if not job.finished:
                job._update(
                    {
                        "status": "failed",
                        "error": {"code": 0, "message": "Job timed out"},
                    }
                )
        self._update(
            {
                "status": "failed",
                "error": {
                    "code": 0,
                    "message": "Project timed out. Please try again or contact support.",
                },
            }
        )
        return

    async def _sync_to_server(
        self, snapshot: dict[str, Any] | None = None, revision: int | None = None
    ) -> None:
        was_finished = self.finished
        if revision is None:
            revision = self._queue_revision
        data = snapshot if snapshot is not None else await self._api.get(self.id)
        self._set_queue_state(data, revision)
        raw_jobs = data.get("completedWorkerJobs")
        if not isinstance(raw_jobs, list):
            raw_jobs = []
        jobs_by_id = {
            str(raw.get("imgID")): raw
            for raw in raw_jobs
            if isinstance(raw, dict) and raw.get("imgID")
        }
        for job in self._jobs:
            raw = jobs_by_id.pop(job.id, None)
            if raw is not None:
                await job._sync_with_rest_data(raw)
        for raw in jobs_by_id.values():
            raw_status = _JOB_STATUS_MAP.get(raw.get("status"), "pending")
            worker = raw.get("worker") if isinstance(raw.get("worker"), dict) else {}
            layer_set = ming_layers.layer_set_from_raw_job(self.params.get("modelId"), raw)
            job = self._add_job(
                {
                    "id": raw.get("imgID") or new_id(),
                    "projectId": self.id,
                    "status": raw_status,
                    "step": raw.get("performedSteps", 0),
                    "stepCount": data.get("stepCount", self.params.get("steps", 0)),
                    "workerName": worker.get("name"),
                    "seed": raw.get("seedUsed"),
                    "isNSFW": bool(raw.get("triggeredNSFWFilter")),
                    "nsfwDetected": raw.get("nsfwDetected") is True,
                    "nsfwSources": list(raw.get("nsfwSources") or []),
                    "resultUrl": _raw_result_url(raw),
                    **_video_export_fields(raw),
                    **({"layerSet": layer_set} if layer_set else {}),
                    "provenance": raw.get("result"),
                }
            )
            await job._sync_with_rest_data(raw)

        if not was_finished and self.finished:
            return
        params = dict(self.params)
        if data.get("imageCount") is not None:
            params["numberOfMedia"] = data["imageCount"]
        if data.get("stepCount") is not None:
            params["steps"] = data["stepCount"]
        if self.type == "image" and data.get("previewCount") is not None:
            params["numberOfPreviews"] = data["previewCount"]
        delta: dict[str, Any] = {"params": params}
        status = _PROJECT_STATUS_MAP.get(data.get("status"))
        if status:
            delta["status"] = status
        if status in {"failed", "canceled"}:
            reason = data.get("reason")
            reason = reason.strip() if isinstance(reason, str) else ""
            code = int(reason) if reason.isascii() and reason.isdigit() and len(reason) <= 16 else 0
            delta["error"] = self.error or {
                "code": code if code <= 9007199254740991 else 0,
                "message": _recovered_error_message(reason, data)
                or ("Project canceled" if status == "canceled" else "Project failed"),
            }
            for job in self._jobs:
                if not job.finished:
                    job._update({"status": status, "error": delta["error"]})
        self._update(delta)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["jobs"] = [job.to_dict() for job in self._jobs]
        return data


_IN_FLIGHT_LOOKUP_STATUSES = frozenset({"pending", "queued", "processing"})

_RECENT_PROJECTS_DEFAULT_WINDOW_MS = 24 * 60 * 60 * 1000
# The history API refuses a media-only lookup reaching back more than 7 days;
# stay a minute inside it so a slow clock cannot turn a 7-day request into a 400.
_RECENT_PROJECTS_MAX_WINDOW_MS = 7 * 24 * 60 * 60 * 1000 - 60 * 1000
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _epoch_milliseconds(value: datetime) -> int:
    """Milliseconds since the epoch, as JavaScript's ``Date.getTime()`` counts them.

    A naive datetime is local time, as :meth:`datetime.timestamp` reads it.
    """

    aware = value if value.tzinfo is not None else value.astimezone()
    return (aware - _EPOCH) // timedelta(milliseconds=1)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _result_job_status(job: dict[str, Any]) -> Any:
    """A worker job's status in the names :meth:`ProjectsApi.get_result` uses."""

    status = job.get("status")
    if status == "jobCompleted":
        return "completed"
    if status == "jobError":
        return "canceled" if job.get("reason") == "artistCanceled" else "failed"
    return status if _js_truthy(status) else "unknown"


class _PendingPremiumSparkSwitch:
    """One in-flight switch_to_premium_spark request, shared by repeated calls."""

    __slots__ = ("project_id", "result", "settle")

    def __init__(
        self,
        project_id: str,
        result: asyncio.Future[dict[str, Any]],
        settle: Callable[[dict[str, Any]], None],
    ) -> None:
        self.project_id = project_id
        self.result = result
        self.settle = settle


def _estimate_frames(data: dict[str, Any]) -> int:
    """Frames to quote, as before: ``frames`` when given, otherwise from ``duration``.

    ``projects.create()`` lets ``duration`` win when a caller sends both, so when the two differ by
    more than a second the longer one is quoted. A render can then never cost more than its quote.
    Upscales and video selection keep their source frame count.
    """

    model, frames = data["model"], data.get("frames")
    if not frames:
        return calculate_video_frames(model, data["duration"], data["fps"])
    if is_video_upscale_model(model) or is_video_segmentation_model(model):
        return frames
    default_fps = 30 if is_wan3_model(model) else 16 if is_wan_model(model) else 24
    try:
        duration = float(data.get("duration") or 0)
        fps = float(default_fps if data.get("fps") is None else data["fps"])
        frame_count = float(frames)
    except (TypeError, ValueError):
        return frames
    one_second = default_fps if is_wan3_model(model) or is_wan_model(model) else fps
    if not duration > 0 or not one_second > 0 or not math.isfinite(duration):
        return frames
    # A duration rounded up from exact frames is less than a second longer, so it changes nothing.
    if not duration - frame_count / one_second > 1:
        return frames
    return max(int(frame_count), calculate_video_frames(model, duration, fps))


class ProjectsApi(EventEmitter):
    def __init__(
        self,
        client: ApiClient,
        *,
        media_encryption: MediaEncryptionApi | None = None,
        saved_uploads: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(saved_uploads, bool):
            raise ValueError("saved_uploads must be a boolean")
        self.client = client
        self._media_encryption = media_encryption
        self._saved_uploads = saved_uploads
        # Encryption of projects whose uploads are in progress, by project id.
        self._project_encryption: dict[str, Any] = {}
        self._available_models: list[dict[str, Any]] = []
        self._projects: list[Project] = []
        self._supported_models: list[dict[str, Any]] | None = None
        self._supported_models_at = 0.0
        self._model_tiers: dict[str, Any] | None = None
        self._model_tiers_at = 0.0
        self._current_network_type: str | None = None
        self._cancellation_requests: dict[str, asyncio.Task[None]] = {}
        # Pending Premium Spark switches by upper-cased project id; see switch_to_premium_spark.
        self._pay_as_you_go_switches: dict[str, _PendingPremiumSparkSwitch] = {}
        self._lora_catalog_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._assets: ReusableUploads | None = None
        self._personal_loras: PersonalLoras | None = None
        self._seed_speech: SeedSpeech | None = None
        self._transport_disconnected = False
        self._connected_at = 0.0
        self._authenticated_timer: asyncio.TimerHandle | None = None
        self._sync_lock = asyncio.Lock()
        self._recovered_completed_ids: set[str] = set()
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._recheck_timer: asyncio.TimerHandle | None = None
        # When the pending recheck fires (loop time).
        self._recheck_at = 0.0
        # Requests sent but not yet acknowledged by any server frame. Kept so a
        # request the socket refused while restarting can be sent again unchanged.
        self._unadmitted_requests: dict[str, dict[str, Any]] = {}
        self._submitting_refusals: dict[str, dict[str, Any] | None] = {}
        # Projects waiting for a reconnect to be resubmitted on.
        self._awaiting_resubmit: set[str] = set()
        # Initial sends finish after model lookups and reference preparation.
        self._submitted_at: dict[str, float] = {}
        # When each resubmitted project was last sent (epoch seconds), for the
        # recently-created grace.
        self._resubmitted_at: dict[str, float] = {}
        # Bumped on every transport loss; tells a frame sent before a drop from
        # one sent after.
        self._transport_generation = 0
        self._session_version = 0
        # Set once the client closed; work it cut short says so instead of
        # reporting an account change that did not happen.
        self._client_closed = False
        # The transport generation each request was written on, for requests
        # whose send completed. A request written on a connection that has since
        # dropped and that the server never saw died with that connection.
        self._sent_on_generation: dict[str, int] = {}
        # The connection each opted-in (``retainFailureMessage``) request was
        # last written on, as numbered by the SDK's WebSocketClient.
        self._submission_connections: dict[str, int] = {}
        # Opted-in requests whose absence is being confirmed: when the admission
        # window ends (loop time) and, once their connection is being retired,
        # which connection and until when.
        self._admission_checks: dict[str, dict[str, Any]] = {}
        # Renders the server announced it moved to another worker (`jobRetry`),
        # still waiting for that worker's first frame. Only consulted when a
        # frame arrives with no `jobIndex` to match on; see
        # `_find_reassigned_job`.
        self._awaiting_reassignment: weakref.WeakSet[Job] = weakref.WeakSet()
        # Results (`<projectId>/<jobId>`) the image endpoint reported as media.
        # Their URLs come from the media endpoint only; the image endpoint is not
        # asked for them again. A dict keeps insertion order for eviction.
        self._media_result_ids: dict[str, None] = {}
        # How `list_recent` learns the signed-in account's address; set by
        # `SogniClient`, which owns the account.
        self._account_address: Callable[[], Awaitable[str | None]] | None = None
        # Recovery timings. Overridable so regression tests can run the flow in
        # fractions of a second instead of seconds.
        self._recovery_tuning = {
            "authenticated_grace_seconds": _AUTHENTICATED_GRACE_SECONDS,
            "recently_created_grace_seconds": _RECENTLY_CREATED_GRACE_SECONDS,
            "admission_confirmation_seconds": _ADMISSION_CONFIRMATION_SECONDS,
            "missing_project_attempts": _MISSING_PROJECT_ATTEMPTS,
            "missing_project_retry_seconds": _MISSING_PROJECT_RETRY_SECONDS,
        }
        socket = client.socket
        socket.on("changeNetwork", self._handle_change_network)
        socket.on("swarmModels", self._handle_swarm_models)
        socket.on("jobState", self._handle_job_state)
        socket.on("projectQueue", self._handle_project_queue)
        socket.on("jobProgress", self._handle_job_progress)
        socket.on("speechAudio", lambda data: self.emit("speechAudio", data))
        socket.on("jobETA", self._handle_job_eta)
        socket.on("jobResult", self._handle_job_result)
        socket.on("jobError", self._handle_job_error)
        socket.on("jobRetry", self._handle_job_retry)
        socket.on("authenticated", self._handle_socket_authenticated)
        # `connecting` is a recoverable drop (the client is reconnecting);
        # `disconnected` is terminal.
        client.on("connecting", self._handle_transport_lost)
        client.on("disconnected", self._handle_disconnect)
        client.on("connected", self._handle_connect)
        client.on("sessionChanged", self._handle_session_changed)
        client.on("closed", self._handle_client_closed)

    def _capture_session(self) -> Callable[[], None]:
        version = self._session_version

        def check() -> None:
            if version != self._session_version:
                raise request_session_ended(self._client_closed)

        return check

    def _handle_client_closed(self, _data: Any) -> None:
        # The client was closed, not signed out: work it cuts short ends with
        # its session and reports that the client closed.
        self._client_closed = True
        self._session_version += 1

    def _handle_session_changed(self, _data: Any) -> None:
        self._session_version += 1
        self._clear_authenticated_timer()
        if self._recheck_timer is not None:
            self._recheck_timer.cancel()
            self._recheck_timer = None
        for task in tuple(self._background_tasks):
            if task is not asyncio.current_task():
                task.cancel()
        for project in self._projects:
            if not project.finished:
                project._update(
                    {
                        "status": "failed",
                        "error": {"code": 0, "message": ACCOUNT_CHANGED_MESSAGE},
                    }
                )
            project._dispose()
        self._projects.clear()
        self._unadmitted_requests.clear()
        self._submitting_refusals.clear()
        self._awaiting_resubmit.clear()
        self._submitted_at.clear()
        self._resubmitted_at.clear()
        self._sent_on_generation.clear()
        self._submission_connections.clear()
        self._admission_checks.clear()
        self._recovered_completed_ids.clear()
        for task in tuple(self._cancellation_requests.values()):
            task.cancel()
        self._cancellation_requests.clear()
        # A pending switch may already have been charged: its state is unknown, never refused.
        for pending in tuple(self._pay_as_you_go_switches.values()):
            pending.settle(
                {"projectId": pending.project_id, "status": "unknown", "reason": "session_changed"}
            )
        self._pay_as_you_go_switches.clear()
        self._sync_lock = asyncio.Lock()
        self._assets = None
        self._set_available_models([])

    @property
    def seed_speech(self) -> SeedSpeech:
        if self._seed_speech is None:
            self._seed_speech = SeedSpeech(self.client.rest)
        return self._seed_speech

    @property
    def personal_loras(self) -> PersonalLoras:
        """Manage the authenticated account's private LoRA library."""
        if self._personal_loras is None:
            self._personal_loras = PersonalLoras(self.client.rest)
        return self._personal_loras

    personalLoras = personal_loras

    @property
    def available_models(self) -> list[dict[str, Any]]:
        return list(self._available_models)

    availableModels = available_models

    @property
    def tracked_projects(self) -> list[Project]:
        return list(self._projects)

    trackedProjects = tracked_projects

    def _handle_change_network(self, data: Any) -> None:
        network = data.get("network") if isinstance(data, dict) else data
        if network in {"fast", "relaxed"}:
            self._current_network_type = network
        self._set_available_models([])

    def _current_network(self) -> str | None:
        return self._current_network_type

    def is_video_model_id(self, model_id: str) -> bool:
        media = self._catalog_media_kind(model_id)
        # The catalog is not loaded, does not list the model, or gives it no kind.
        return media == "video" if media else is_video_model(model_id)

    isVideoModelId = is_video_model_id

    def is_audio_model_id(self, model_id: str) -> bool:
        media = self._catalog_media_kind(model_id)
        return media == "audio" if media else is_audio_model(model_id)

    isAudioModelId = is_audio_model_id

    def is_model_artifact_model_id(self, model_id: str) -> bool:
        """Check whether a model returns a 3D artifact through the media endpoint.

        The ``pixal3d_`` prefix is a positive override here, not merely a
        fallback for an unloaded catalog. That prefix is structural rather than
        curated: every Pixal3D workflow reconstructs a binary glTF, and the
        image download endpoint cannot serve one. A catalog that mislabels such
        a model as ``image`` therefore breaks every artifact download with no
        client-side recovery, so the SDK's own knowledge wins wherever it has
        any.

        The catalog stays authoritative for every model the SDK has no prefix
        knowledge of, so a future ``media: "model"`` family needs no SDK
        release.
        """

        if is_model_artifact_model(model_id):
            return True
        return self._catalog_media_kind(model_id) == "model"

    isModelArtifactModelId = is_model_artifact_model_id

    def _catalog_media_kind(self, model_id: str) -> str | None:
        """The media kind the loaded catalog declares for a model, or ``None``.

        ``None`` when the catalog is not loaded, does not list the model, or
        lists it with no kind this SDK knows. A missing kind is no evidence; it
        never reads as ``image``.
        """

        model = next(
            (item for item in self._supported_models or [] if item.get("id") == model_id), None
        )
        return as_result_media_kind(model.get("media")) if model else None

    def _result_media_kind(
        self,
        *,
        model_id: str | None = None,
        project_type: str | None = None,
        result: dict[str, str] | None = None,
    ) -> str | None:
        """What a finished job's result is, from the evidence this client holds.

        Strongest first: the Pixal3D artifact rule, the catalog's media kind, the
        SDK's own model-id knowledge, what the result frame says it uploaded, and
        finally the type the project was created with. ``None`` when none of these
        says anything, which is the case for a result that arrives for a project
        this client does not track and whose frame names no kind.
        """

        if model_id:
            if is_model_artifact_model(model_id):
                return "model"
            if model_id == MING_LAYER_MODEL_ID:
                return "image"
            catalog = self._catalog_media_kind(model_id)
            if catalog:
                return catalog
            if is_video_model(model_id):
                return "video"
            if is_audio_model(model_id):
                return "audio"
        if result:
            return result["kind"]
        return as_result_media_kind(project_type)

    async def _mint_job_result_url(
        self,
        *,
        project_id: str,
        job_id: str,
        kind: str,
        audio_content_type: str | None = None,
        image_content_type: str | None = None,
    ) -> str:
        """Mint a signed download URL for a finished job's result.

        Images come from ``/v1/image/downloadUrl``; video, audio and 3D artifacts
        from ``/v1/media/downloadUrl``. When the image endpoint answers that the
        result is media, this asks the media endpoint once and remembers the
        result, so the image endpoint is never asked for it again. Any other
        failure is raised unchanged.
        """

        key = f"{project_id}/{job_id}"
        if kind == "image" and key not in self._media_result_ids:
            params: dict[str, Any] = {"jobId": project_id, "imageId": job_id, "type": "complete"}
            if image_content_type:
                params["contentType"] = image_content_type
            try:
                return await self.download_url(params)
            except ApiError as error:
                if not _is_media_result_refusal(error):
                    raise
                self._remember_media_result(key)
                _LOGGER.debug(
                    "Image endpoint reported result %s as media; requesting it from the "
                    "media endpoint",
                    key,
                )
        download: dict[str, Any] = {"jobId": project_id, "id": job_id, "type": "complete"}
        if kind == "audio" and audio_content_type:
            download["contentType"] = audio_content_type
        if kind == "model":
            download["contentType"] = "model/gltf-binary"
        return await self.media_download_url(download)

    def _remember_media_result(self, key: str) -> None:
        self._media_result_ids.pop(key, None)
        self._media_result_ids[key] = None
        while len(self._media_result_ids) > _MEDIA_RESULT_MEMORY:
            del self._media_result_ids[next(iter(self._media_result_ids))]

    def _set_available_models(self, models: list[dict[str, Any]]) -> None:
        self._available_models = models
        self.emit("availableModels", self.available_models)

    async def _resolve_swarm_models(self, data: dict[str, int]) -> None:
        with contextlib.suppress(Exception):
            supported = await self.get_supported_models()
            index = {model["id"]: model for model in supported}
            self._set_available_models(
                [
                    {
                        "id": model_id,
                        "name": index.get(model_id, {}).get("name", model_id.replace("-", " ")),
                        "workerCount": count,
                        "media": index.get(model_id, {}).get("media", "image"),
                    }
                    for model_id, count in data.items()
                ]
            )

    def _handle_swarm_models(self, data: Any) -> None:
        if isinstance(data, dict):
            asyncio.create_task(self._resolve_swarm_models(data))

    async def wait_for_models(self, timeout: float = 10.0) -> list[dict[str, Any]]:
        if self._available_models:
            return self.available_models
        future: asyncio.Future[list[dict[str, Any]]] = asyncio.get_running_loop().create_future()

        def ready(models: list[dict[str, Any]]) -> None:
            if models and not future.done():
                future.set_result(list(models))

        remove = self.on("availableModels", ready)
        try:
            return await asyncio.wait_for(future, timeout)
        except asyncio.TimeoutError as error:
            raise TimeoutError("Timeout waiting for models") from error
        finally:
            remove()

    waitForModels = wait_for_models

    async def create(self, params: dict[str, Any] | None = None, **kwargs: Any) -> Project:
        """Set retain_failure_message=True to retain a subscription refusal in project status.

        Such a project is also submitted only on a socket the server has
        authenticated. If the server repeatedly confirms it never received the
        project, the SDK may reconnect and send the same request once more.
        """
        assert_session = self._capture_session()
        data = _nested_params(normalize_params(params, **kwargs))
        self._use_saved_uploads(data)
        for required in ("type", "modelId", "positivePrompt", "numberOfMedia"):
            if required not in data:
                raise ValueError(f"{required} is required")
        if data["type"] == "image" and data["modelId"] == MING_LAYER_MODEL_ID:
            data["numberOfPreviews"] = 0
            if data.get("steps") is None:
                data["steps"] = 12
            source = data.get("startingImage")
            if isinstance(source, (str, Path)) or callable(getattr(source, "read", None)):
                try:
                    data["startingImage"] = read_media(source)
                except (OSError, ValueError) as exc:
                    raise ValueError(
                        "Ming Image 0.2 Design-Layer requires exactly one starting image"
                    ) from exc
        if data.get("type") == "video":
            _reject_retired_output_scale(data)
        # Segmentation is a one-source/one-mask utility workflow, SAM 3 and
        # BiRefNet alike. Normalize before Project construction so lifecycle
        # completion and result MIME use the same values as the serialized
        # request.
        if data.get("type") == "image" and is_segmentation_model(data.get("modelId", "")):
            data = {**data, "numberOfMedia": 1, "numberOfPreviews": 0, "outputFormat": "png"}
        # Pixal3D reconstructs a 3D artifact, so there are no intermediate images
        # to preview. Normalize here as well as on the wire so the Project's own
        # params agree with the request that was actually sent.
        if data.get("type") == "image" and is_model_artifact_model(data.get("modelId", "")):
            data = {**data, "numberOfPreviews": 0}
        mask_url = data.get("gptImageMaskUrl")
        if (
            data.get("type") == "image"
            and is_gpt_image_model(data.get("modelId"))
            and isinstance(mask_url, str)
            and mask_url.startswith("data:")
        ):
            if data.get("gptImageMask"):
                raise _api_error("Provide one GPT Image mask, not both media and URL")
            match = re.fullmatch(r"data:image/png;base64,([A-Za-z0-9+/=]+)", mask_url)
            if not match or len(match.group(1)) >= -(-(50 * 1024 * 1024 * 4) // 3):
                raise _api_error("GPT Image mask must be a PNG data URI smaller than 50 MB")
            data = {
                **{key: value for key, value in data.items() if key != "gptImageMaskUrl"},
                "gptImageMask": base64.b64decode(match.group(1)),
            }
        project = Project(data, self)
        try:
            options = await self.get_model_options(data["modelId"])
            assert_session()
            request_params = dict(data)
            request_params["appSource"] = data.get("appSource") or self.client.app_source
            resolver = getattr(self.client, "resolve_workload_attribution", None)
            request_params["attribution"] = (
                resolver(data.get("attribution"), project.id) if callable(resolver) else None
            )
            request = create_job_request_message(project.id, request_params, options)
            encrypted = None
            if self._wants_project_encryption(data):
                encrypted = await self._project_encryption_for(data)
                assert_session()
            encryption = encrypted[0] if encrypted is not None else None
            if encrypted is not None:
                # Models that take their inputs as they are get them unencrypted.
                if encrypted[1]:
                    self._project_encryption[project.id] = encrypted[0]
                project._mark_media_encrypted()
            await self._process_assets(project, data, request)
            assert_session()
            if encryption is not None:
                # Set after the uploads, which add to it.
                request["mediaEncryption"] = encryption.wire()
            # A refusal can arrive as soon as send yields to the transport.
            self._unadmitted_requests[project.id] = request
            if request.get("retainFailureMessage") is True:
                self._submitting_refusals[project.id] = None
            await self._send_job_request(project.id, request)
            assert_session()
            tracked = self._project(project.id)
            if tracked is None:
                self._sent_on_generation[project.id] = self._transport_generation
                self._submitted_at[project.id] = time.time()
                self._projects.append(project)
                tracked = project
            else:
                # Reconnect may have restored this ID while the send was pending.
                self._unadmitted_requests.pop(project.id, None)
                project._dispose()
            refusal = self._submitting_refusals.get(project.id)
            if refusal is not None and refusal.get("code") == _SERVER_RESTARTING_ERROR_CODE:
                # The server refused it while restarting, so it was never
                # admitted. Mark it as written on an earlier connection: the next
                # recheck that finds no server record sends it once more, as for a
                # frame lost with a dropped socket.
                if project.id in self._unadmitted_requests:
                    self._sent_on_generation[project.id] = -1
                    if not self._transport_disconnected:
                        self._schedule_recheck(
                            float(self._recovery_tuning["recently_created_grace_seconds"])
                        )
            elif refusal is not None:
                tracked._update({"status": "failed", "error": refusal})
            return tracked
        except BaseException:
            self._unadmitted_requests.pop(project.id, None)
            self._sent_on_generation.pop(project.id, None)
            self._submission_connections.pop(project.id, None)
            project._dispose()
            raise
        finally:
            self._submitting_refusals.pop(project.id, None)
            self._project_encryption.pop(project.id, None)

    def _admission_transport(self) -> WebSocketClient | None:
        """The socket, when it is the SDK's own and can tie requests to connections."""

        socket = self.client.socket
        return socket if isinstance(socket, WebSocketClient) else None

    async def _send_job_request(
        self, project_id: str, request: dict[str, Any], *, recovery: bool = False
    ) -> None:
        """Write a jobRequest; ``recovery`` marks a retry of one sent before.

        Remembers the connection an opted-in request went out on, so recovery
        can tell its writer from a replacement connection.
        """

        transport = self._admission_transport()
        if transport is None:
            await self.client.socket.send("jobRequest", request)
            return
        with transport._job_write_receipt(request, recovery=recovery) as receipt:
            await self.client.socket.send("jobRequest", request)
        connection = receipt["connection"]
        # Only while recovery may still need it: a request acknowledged or
        # finished during the write is never resent.
        if (
            connection is not None
            and request.get("retainFailureMessage") is True
            and project_id in self._unadmitted_requests
        ):
            self._submission_connections[project_id] = connection

    def _wants_project_encryption(self, data: dict[str, Any]) -> bool:
        """Whether this project asks for encryption, explicitly or through the client."""

        choice = data.get("mediaEncryption")
        if choice is True:
            return True
        return (
            choice is None
            and self._media_encryption is not None
            and self._media_encryption.automatic
        )

    async def _project_encryption_for(self, data: dict[str, Any]) -> tuple[Any, bool] | None:
        """The project's encryption and whether its inputs are encrypted, or ``None``."""

        if data.get("mediaEncryption") is True:
            return await self._require_project_encryption(data)
        return await self._automatic_project_encryption(data)

    def _project_network(self, data: dict[str, Any]) -> str:
        return data.get("network") or self._current_network_type or self.client.socket.supernet_type

    async def _require_project_encryption(self, data: dict[str, Any]) -> tuple[Any, bool]:
        """``media_encryption=True``: every reason it cannot be done is an error."""

        media_encryption = self._media_encryption
        if media_encryption is None:
            raise MediaEncryptionError(
                "unsupported", "Media encryption is not available on this client instance"
            )
        network = self._project_network(data)
        if network not in _MEDIA_ENCRYPTION_NETWORKS:
            raise MediaEncryptionError(
                "unsupported", f"Media encryption is not available on the {network} network"
            )
        if not await self.supports_media_encryption(data["modelId"]):
            raise MediaEncryptionError(
                "unsupported", f'Media encryption is not available for model "{data["modelId"]}"'
            )
        encrypt_inputs = await self._encrypts_inputs(data["modelId"])
        field = encrypt_inputs and _media_uploaded_elsewhere(data)
        if field:
            raise MediaEncryptionError(
                "unsupported",
                "Media encryption needs the media itself: pass bytes, a path or a file "
                f'object for "{field}" instead of True',
            )
        return await media_encryption._create_project_encryption(), encrypt_inputs

    async def _automatic_project_encryption(self, data: dict[str, Any]) -> tuple[Any, bool] | None:
        """``media_encryption="auto"``: encrypt when everything allows it, else send plain."""

        if self._project_network(data) not in _MEDIA_ENCRYPTION_NETWORKS:
            return None
        media_encryption = self._media_encryption
        if media_encryption is None or not await media_encryption._can_encrypt_automatically():
            return None
        if not await self.supports_media_encryption(data["modelId"]):
            return None
        encrypt_inputs = await self._encrypts_inputs(data["modelId"])
        if encrypt_inputs and _media_uploaded_elsewhere(data):
            return None
        return await media_encryption._create_project_encryption(), encrypt_inputs

    async def supports_media_encryption(self, model_id: str) -> bool:
        """Whether projects for this model can use media encryption, per the server's model list."""

        models = await self.get_supported_models()
        return any(
            isinstance(model, dict)
            and model.get("id") == model_id
            and model.get("supportsMediaEncryption") is True
            for model in models
        )

    supportsMediaEncryption = supports_media_encryption

    async def _encrypts_inputs(self, model_id: str) -> bool:
        """Whether an encrypted project on this model has its inputs encrypted too."""

        models = await self.get_supported_models()
        model = next(
            (item for item in models if isinstance(item, dict) and item.get("id") == model_id),
            None,
        )
        return model is None or model.get("mediaEncryptionInputs") is not False

    def _use_saved_uploads(self, data: dict[str, Any]) -> bool:
        override = data.get("savedUploads")
        if override is None:
            return self._saved_uploads
        if not isinstance(override, bool):
            raise ValueError("saved_uploads must be a boolean")
        return override

    async def _process_assets(
        self, project: Project, data: dict[str, Any], request: dict[str, Any]
    ) -> None:
        assert_session = self._capture_session()
        use_saved_uploads = self._use_saved_uploads(data)

        async def upload(*args: Any, **kwargs: Any) -> str | None:
            assert_session()
            content_type = await self._upload_asset(
                *args, use_saved_uploads=use_saved_uploads, **kwargs
            )
            assert_session()
            return content_type

        if data["type"] == "image":
            assets: list[tuple[str, Any, bool]] = [
                ("startingImage", data.get("startingImage"), False),
                ("cnImage", (data.get("controlNet") or {}).get("image"), False),
            ]
            contexts = data.get("contextImages") or []
            max_context = (
                1
                if data["modelId"] == MING_IMAGE_DESIGN_MODEL_ID
                else 0
                if data["modelId"] == MING_LAYER_MODEL_ID
                else 16
                if is_gpt_image_model(data["modelId"])
                else 10
                if data["modelId"] == FLUX3_IMAGE_KLEIN_MODEL_ID
                or is_seedream_model(data["modelId"])
                else 2
                if "kontext" in data["modelId"] or _is_krea_edit_model(data["modelId"])
                else 3
            )
            if len(contexts) > max_context:
                raise _api_error(f"Up to {max_context} context images are supported for this model")
            assets.extend(
                (f"contextImage{index}", value, False) for index, value in enumerate(contexts, 1)
            )
            # Pixal3D multi-view orbit views use fixed contextImage slots (left 1,
            # back 2, right 3); the request builder already refused them elsewhere.
            assets.extend(
                (f"contextImage{slot}", value, False)
                for _view, slot, value in get_pixal3d_orbit_view_slots(data)
            )
            mask = data.get("gptImageMask")
            if mask and mask is not True:
                assets.append(("referenceMask", mask, False))
            for role, value, media in assets:
                if value and value is not True:
                    await upload(project.id, role, value, media=media)
        elif data["type"] == "video":
            h3_reference = is_minimax_h3_reference_model(data["modelId"])
            prism_extend = _is_minimax_h3_prism_extend_request(data)
            if data.get("referenceImage") and data["referenceImage"] is not True:
                content_type = await upload(
                    project.id, "referenceImage", data["referenceImage"], media=False
                )
                request["keyFrames"][0]["referenceImageContentType"] = content_type
            for slot, value in _video_context_slots(data):
                if value is not True:
                    await upload(project.id, f"contextImage{slot}", value, media=False)
            # MiniMax H3 keyframes upload to their own keyframeImage1..N slots in
            # caller order, apart from the contextImage slots r2v references use;
            # the request builder has already checked the model, the entries and
            # the frame indices.
            for slot, image, _frame_index in _video_keyframe_slots(data):
                if image is not True:
                    await upload(project.id, f"keyframeImage{slot}", image, media=False)
            if data.get("referenceImageEnd") and data["referenceImageEnd"] is not True:
                content_type = await upload(
                    project.id, "referenceImageEnd", data["referenceImageEnd"], media=False
                )
                request["keyFrames"][0]["referenceImageEndContentType"] = content_type
            if h3_reference:
                numbered_media = (
                    (("referenceAudio", "referenceAudio", "referenceAudios"),)
                    if prism_extend
                    else (
                        ("referenceAudio", "referenceAudio", "referenceAudios"),
                        ("referenceVideo", "referenceVideo", "referenceVideos"),
                    )
                )
                for media_name, single_name, plural_name in numbered_media:
                    for slot, value in _media_slots(data.get(single_name), data.get(plural_name)):
                        if value is True:
                            continue
                        role = f"{media_name}{slot}"
                        content_type = await upload(project.id, role, value, media=True)
                        request["keyFrames"][0][f"{role}ContentType"] = content_type
            for role, media in (
                ("referenceAudio", True),
                ("referenceAudioIdentity", True),
                ("referenceVideo", True),
                ("referenceMask", False),
            ):
                if h3_reference and (
                    role == "referenceAudio" or (role == "referenceVideo" and not prism_extend)
                ):
                    continue
                value = data.get(role)
                if (
                    role == "referenceMask"
                    and (data.get("controlNet") or {}).get("name") != "inpaint"
                    and not is_minimax_h3_control_model(data["modelId"])
                ):
                    continue
                if value and value is not True:
                    content_type = await upload(
                        project.id,
                        "referenceAudio" if role == "referenceAudioIdentity" else role,
                        value,
                        media=media,
                    )
                    if request.get("keyFrames"):
                        request["keyFrames"][0][f"{role}ContentType"] = content_type
                        if role == "referenceAudioIdentity":
                            request["keyFrames"][0].setdefault(
                                "referenceAudioContentType", content_type
                            )
            # MiniMax H3 Control's moving mask and prepared guide. The server reads
            # these slots without a declared content type, as the JS SDK sends them.
            if is_minimax_h3_control_model(data["modelId"]):
                for role, value in control_uploads(data):
                    if value is not True:
                        await upload(project.id, role, value, media=True)
        elif data["type"] == "audio":
            reference_audio = data.get("referenceAudio")
            if reference_audio and reference_audio is not True:
                content_type = await upload(
                    project.id, "referenceAudio", reference_audio, media=True
                )
                request["keyFrames"][0]["referenceAudioContentType"] = content_type

    @property
    def assets(self) -> ReusableUploads:
        """Manage subscriber uploads once and reuse them across projects."""
        if self._assets is None:
            self._assets = ReusableUploads(self.client.rest)
        return self._assets

    async def _upload_asset(
        self,
        job_id: str,
        role: str,
        value: Any,
        *,
        media: bool,
        use_saved_uploads: bool | None = None,
    ) -> str | None:
        assert_session = self._capture_session()
        should_use_saved = self._saved_uploads if use_saved_uploads is None else use_saved_uploads
        slot = (
            "audio"
            if role.startswith("referenceAudio")
            else "video"
            if role.startswith("referenceVideo")
            else None
        )
        content_type = detect_content_type(value, slot)
        body = read_media(value)
        label = _image_upload_slot_label(role)
        if label is not None:
            _assert_image_upload_body(body, label)
        encryption = self._project_encryption.get(job_id)
        if encryption is not None:
            body = await encryption.encrypt(body, content_type or "")
            assert_session()
        if should_use_saved:
            bound = await self.assets.try_bind_file(
                body, content_type, _saved_upload_binding(job_id, role)
            )
            assert_session()
            if bound:
                return content_type
        if media:
            upload_type, upload_id = _media_upload_slot(role)
            media_params: dict[str, Any] = {
                "jobId": job_id,
                "type": upload_type,
                "contentType": content_type,
            }
            if upload_id is not None:
                media_params["id"] = upload_id
            url = await self.media_upload_url(media_params)
        else:
            url = await self.upload_url(
                {
                    "imageId": new_id(),
                    "jobId": job_id,
                    "type": role,
                    "contentType": content_type,
                }
            )
        assert_session()
        await self.client.rest.put_bytes(url, body, content_type=content_type)
        assert_session()
        return content_type

    async def get(self, project_id: str) -> dict[str, Any]:
        """Stored record of a finished project; raises a 404 while it is still
        queued or rendering. Use :meth:`get_status` for a project of your own
        that has not finished yet."""
        response = await self.client.rest.get(f"/v1/projects/{quote(project_id, safe='')}")
        return response["data"]["project"]

    async def get_status(self, project_id: str) -> dict[str, Any]:
        """Current state of one of this account's projects, including while it is
        still queued or rendering (``GET /v2/projects/:id``).

        Unlike :meth:`get`, which answers only once a project has finished, this
        reads the owner-scoped live lookup, so it needs an authenticated client.
        ``status`` is one of the normalized names ``pending``, ``queued``,
        ``processing``, ``completed``, ``failed`` or ``canceled``, and
        ``finished`` is true for the last three. A project owned by another
        account, or one that does not exist, raises a 404 ``ApiError``; a 503
        means the state could not be determined yet and the call can be retried.

        Use this for one-off reads. Wait for tracked projects over the socket
        with ``project.wait_for_completion()``. Each read uses the per-IP request
        allowance; on a 429, wait ``ApiError.retry_after`` seconds.
        """
        response = await self.client.rest.get(f"/v2/projects/{quote(project_id, safe='')}")
        return response["data"]["project"]

    getStatus = get_status

    async def get_result(self, project_id: str, *, kind: str | None = None) -> dict[str, Any]:
        """State and results of one of this account's projects by id, whenever it
        is asked: while it is queued or rendering, and after it finished, including
        one that finished while this client was offline, or after it stopped
        waiting, or long after the socket stopped holding it for a reconnect.

        Completed renders come back with signed download URLs, minted the same way
        a live result's are. A queued project carries the server's
        ``waitingReason``, which says whether it is held by the account's own plan
        concurrency or is waiting for a worker. Needs an authenticated client;
        another account's or an unknown project raises a 404 ``ApiError``.

        Wait for tracked projects with ``project.wait_for_completion()`` or
        their socket events. After a restart, reconnect with the same ``app_id``
        and call :meth:`sync`; :meth:`resolve_missing` covers projects the socket
        no longer holds. Use this for one-off reads: each call uses the per-IP
        request allowance and signs a URL for every completed render. On a 429,
        wait ``ApiError.retry_after`` seconds before the next request.

        Returns ``{"id", "status", "finished", "modelId"?, "waitingReason"?,
        "failure"?, "jobs"}``. ``status`` is one of the :meth:`get_status` names
        and ``finished`` is true for ``completed``, ``failed`` and ``canceled``.
        ``failure`` (``{"code"?, "category"?, "message"?}``) is the explanation
        a failed project's owner was shown, for example a provider refusing the
        soundtrack it generated, kept for a client that was not listening when
        it failed. Each entry of ``jobs`` is one render:

        - ``id``: the render's result id (the ``imgID`` of its events).
        - ``status``: ``completed``, ``failed`` or ``canceled`` once it has
          finished; otherwise the worker job's in-flight status (``queued``,
          ``assigned``, ``jobStarted``, ...).
        - ``reason``: why a failed or cancelled render ended, e.g. ``genfailure``
          or ``artistCanceled``.
        - ``kind``: what the result is, when it is known.
        - ``url``: signed download URL for a completed render's media. It
          expires; ask again for a new one when it does.
        - ``urlUnavailable``: why a completed render has no ``url``:
          ``sensitiveContent`` when the Sensitive Content Filter withheld it,
          ``unknownMediaKind`` when neither the model nor the result says what
          media it is, ``downloadUrlFailed`` when the API refused or failed to
          sign one (retry later).
        - ``seed``: the seed the render used, when recorded.

        ``kind`` (``image``, ``video``, ``audio`` or ``model``) is what the project
        produces, when the caller knows it. It is used only when neither the model
        catalog nor the stored result says, so a URL is never minted from the
        wrong endpoint.

        .. code-block:: python

            result = await sogni.projects.get_result(project_id)
            if result["finished"]:
                for job in result["jobs"]:
                    if job.get("url"):
                        print(job["url"])
            else:
                print(result["status"], (result.get("waitingReason") or {}).get("message"))
        """

        if kind is not None and as_result_media_kind(kind) is None:
            raise ValueError(
                f'Invalid kind {kind}. Must be one of "image", "video", "audio", "model".'
            )
        assert_session = self._capture_session()
        snapshot = await self.get_status(project_id)
        assert_session()
        model = snapshot.get("model") if isinstance(snapshot.get("model"), dict) else {}
        model_id = model.get("id") if isinstance(model.get("id"), str) else None
        # The stored record's model carries its media type.
        project_type = model.get("type") if isinstance(model.get("type"), str) else None
        records = [
            *(snapshot.get("completedWorkerJobs") or []),
            *(snapshot.get("workerJobs") or []),
        ]
        jobs: list[dict[str, Any]] = []
        seen: set[Any] = set()
        for job in records:
            if not isinstance(job, dict):
                continue
            job_id = job.get("imgID") if _js_truthy(job.get("imgID")) else job.get("id")
            if not _js_truthy(job_id) or job_id in seen:
                continue
            seen.add(job_id)
            status = _result_job_status(job)
            entry: dict[str, Any] = {"id": job_id, "status": status}
            if status != "completed" and _js_truthy(job.get("reason")):
                entry["reason"] = job["reason"]
            seed = job.get("seedUsed")
            if isinstance(seed, (int, float)) and not isinstance(seed, bool) and seed >= 0:
                entry["seed"] = seed
            if status == "completed":
                result_url = job.get("resultUrl")
                # Same rule as a live result: withheld only when the filter fired
                # and no advisory label says the media was delivered anyway.
                if job.get("triggeredNSFWFilter") is True and job.get("nsfwDetected") is not True:
                    entry["urlUnavailable"] = "sensitiveContent"
                elif isinstance(result_url, str) and result_url:
                    entry["url"] = result_url
                else:
                    stored = job.get("result") if isinstance(job.get("result"), dict) else {}
                    output_format = job.get("outputFormat")
                    if output_format is None:
                        output_format = stored.get("outputFormat")
                    evidence = result_media_evidence({**stored, "outputFormat": output_format})
                    media_kind = (
                        self._result_media_kind(
                            model_id=model_id, project_type=project_type, result=evidence
                        )
                        or kind
                    )
                    if media_kind is None:
                        entry["urlUnavailable"] = "unknownMediaKind"
                    else:
                        entry["kind"] = media_kind
                        try:
                            entry["url"] = await self._mint_job_result_url(
                                project_id=snapshot.get("id"),
                                job_id=job_id,
                                kind=media_kind,
                                audio_content_type=(evidence or {}).get("contentType"),
                            )
                        except Exception as error:
                            _LOGGER.error(
                                "Failed to sign a download URL for %s/%s",
                                snapshot.get("id"),
                                job_id,
                                exc_info=error,
                            )
                            entry["urlUnavailable"] = "downloadUrlFailed"
                        assert_session()
            if (
                model_id == MING_LAYER_MODEL_ID
                and status == "completed"
                and entry.get("urlUnavailable") != "sensitiveContent"
                and isinstance(job.get("result"), dict)
            ):
                if layer_set := ming_layers.layer_set_from_result(job["result"].get("layerSet")):
                    entry["layerSet"] = layer_set
            jobs.append(entry)
        result: dict[str, Any] = {
            "id": snapshot.get("id"),
            "status": snapshot.get("status"),
            "finished": snapshot.get("finished"),
        }
        if model_id:
            result["modelId"] = model_id
        if "waitingReason" in snapshot:
            result["waitingReason"] = snapshot["waitingReason"]
        failure = _project_failure(snapshot.get("failure"))
        if failure:
            result["failure"] = failure
        result["jobs"] = jobs
        return result

    getResult = get_result

    async def list_recent(
        self,
        *,
        since: datetime | int | float | None = None,
        limit: int | float | None = None,
        app_source: str | None = None,
    ) -> list[dict[str, Any]]:
        """This account's recently completed projects that produced media, newest
        first, read from the durable history (``GET /v1/jobs/list``) rather than
        the socket. It includes projects that finished while no client was
        connected, and ones the socket has stopped holding for a reconnect (it
        keeps a finished project for one hour). Pass a project's id to
        :meth:`get_result` for its download URLs.

        ``since`` is the oldest finish time to include, as a ``datetime`` or
        milliseconds since the epoch (``time.time() * 1000``). It defaults to 24
        hours ago. The history keeps 7 days, so anything older is read as 7 days
        ago. ``limit`` is how many renders to read, 1-100 (default 50); projects
        are grouped from these. ``app_source`` keeps only projects submitted by
        that app source. Needs a signed-in account.

        Each project is ``{"id", "modelId"?, "modelName"?, "appSource"?,
        "finishedAt"?, "jobs"}``, where ``finishedAt`` is when its latest render
        finished, in milliseconds since the epoch. Each render is ``{"id",
        "status", "sensitiveContentWithheld", "finishedAt"?}``;
        ``sensitiveContentWithheld`` is true when the Sensitive Content Filter
        withheld its media.

        .. code-block:: python

            since = datetime.now(timezone.utc) - timedelta(hours=6)
            for project in await sogni.projects.list_recent(since=since):
                result = await sogni.projects.get_result(project["id"])
        """

        if since is not None and not isinstance(since, datetime) and not _is_real_number(since):
            raise TypeError(
                f"since must be a datetime or milliseconds since the epoch, got {since!r}"
            )
        if limit is not None and not _is_real_number(limit):
            raise TypeError(f"limit must be a number, got {limit!r}")
        assert_session = self._capture_session()
        address = await self._resolve_account_address()
        assert_session()
        if not address:
            raise RuntimeError("list_recent needs a signed-in account")
        now = int(time.time() * 1000)
        if isinstance(since, datetime):
            requested_since: int | float = _epoch_milliseconds(since)
        elif since is not None:
            requested_since = since
        else:
            requested_since = now - _RECENT_PROJECTS_DEFAULT_WINDOW_MS
        oldest = max(requested_since, now - _RECENT_PROJECTS_MAX_WINDOW_MS)
        count = min(100, max(1, math.floor(50 if limit is None else limit)))
        query: dict[str, Any] = {
            "role": "artist",
            "address": address,
            "state": "completed",
            "mediaOnly": True,
            "since": _query_number(oldest),
            "limit": count,
        }
        if app_source:
            query["appSource"] = app_source
        response = await self.client.rest.get("/v1/jobs/list", query)
        assert_session()
        data = response.get("data") if isinstance(response, dict) else None
        records = data.get("jobs") if isinstance(data, dict) else None
        projects: dict[Any, dict[str, Any]] = {}
        for job in records or []:
            if not isinstance(job, dict):
                continue
            parent = job.get("parentRequest") if isinstance(job.get("parentRequest"), dict) else {}
            project_id = parent.get("id")
            if not _js_truthy(project_id):
                continue
            project = projects.get(project_id)
            if project is None:
                model = parent.get("model") if isinstance(parent.get("model"), dict) else {}
                project = {"id": project_id}
                if _js_truthy(model.get("id")):
                    project["modelId"] = model["id"]
                if _js_truthy(model.get("name")):
                    project["modelName"] = model["name"]
                if _js_truthy(parent.get("appSource")):
                    project["appSource"] = parent["appSource"]
                project["jobs"] = []
                projects[project_id] = project
            end_time = job.get("endTime")
            finished_at = (
                end_time
                if isinstance(end_time, (int, float))
                and not isinstance(end_time, bool)
                and end_time > 0
                else None
            )
            render: dict[str, Any] = {
                "id": job.get("imgID") if _js_truthy(job.get("imgID")) else job.get("id"),
                "status": _result_job_status(job),
                "sensitiveContentWithheld": job.get("triggeredNSFWFilter") is True
                and job.get("nsfwDetected") is not True,
            }
            if finished_at:
                render["finishedAt"] = finished_at
            project["jobs"].append(render)
            if finished_at and (
                not project.get("finishedAt") or finished_at > project["finishedAt"]
            ):
                project["finishedAt"] = finished_at
        return sorted(projects.values(), key=lambda item: item.get("finishedAt") or 0, reverse=True)

    listRecent = list_recent

    def _set_account_address_resolver(self, resolve: Callable[[], Awaitable[str | None]]) -> None:
        """How :meth:`list_recent` learns the signed-in account's address. Set by
        :class:`SogniClient`, which owns the account."""

        self._account_address = resolve

    async def _resolve_account_address(self) -> str | None:
        return await self._account_address() if self._account_address is not None else None

    async def _list_active_project_ids(self) -> list[str] | None:
        try:
            response = await self.client.socket.get("/api/v1/artist/projects/active")
        except Exception:
            return None
        projects = response.get("projects") if isinstance(response, dict) else None
        if not isinstance(projects, list):
            return None
        ids: list[str] = []
        for item in projects:
            # A list with an unreadable entry cannot vouch that a project is absent.
            if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
                return None
            self._unadmitted_requests.pop(item["id"], None)
            ids.append(item["id"])
        return ids

    async def sync(self, reason: str = "manual") -> dict[str, Any]:
        """Reconcile this client's projects with the server.

        Pulls the recovery snapshot (``GET /api/v1/artist/projects/sync`` on the
        socket host, scoped to this app id) and replays whatever this client
        missed: in-flight projects get their current job states, projects that
        finished while away get their results, and projects the server no longer
        knows are looked up on the REST API and failed if nothing was recorded.
        Projects the server knows but this client does not are rebuilt and
        tracked (see :attr:`Project.recovered`).

        The SDK calls this on its own after every reconnect (using the
        ``authenticated`` frame when it has one). Call it manually after a
        foreground/online transition or when a consumer restores its own state.
        Results are also broadcast as the ``projectsSynced`` event.
        """

        assert_session = self._capture_session()
        requested_at = time.time()
        queue_revisions = self._queue_revisions()
        body = await self.client.socket.get(
            "/api/v1/artist/projects/sync", {"appId": self.client.socket.app_id}
        )
        assert_session()
        body = body if isinstance(body, dict) else {}
        snapshot = {
            "activeProjects": body.get("activeProjects")
            if isinstance(body.get("activeProjects"), list)
            else [],
            "unclaimedCompletedProjects": body.get("unclaimedCompletedProjects")
            if isinstance(body.get("unclaimedCompletedProjects"), list)
            else [],
        }
        if isinstance(body.get("serverTime"), (int, float)):
            snapshot["serverTime"] = body["serverTime"]
        return await self._queue_sync(snapshot, reason, requested_at, queue_revisions)

    async def list_projects_elsewhere(self) -> list[dict[str, Any]]:
        """In-flight projects this account owns on OTHER app instances.

        Another client running a different Sogni app, another device, a headless
        script. Read-only: they are not tracked, receive no events here and are
        never reconciled; results land in the account's project history when they
        finish. Each entry carries ``appSource``, ``appId``, ``status``,
        ``createTime``, ``model`` and per-job ``performedSteps`` / ``stepCount``
        (in ``workerJobs``), which is enough for an "in progress elsewhere"
        affordance. The socket rate-limits this to 20 calls per 10s per account,
        so poll on the order of tens of seconds. Requires a socket build that
        tags recovered projects with ``appId``; older builds yield an empty list.
        """

        assert_session = self._capture_session()
        body = await self.client.socket.get("/api/v1/artist/projects/sync")
        assert_session()
        projects = body.get("activeProjects") if isinstance(body, dict) else None
        own = self.client.socket.app_id
        return [
            project
            for project in (projects if isinstance(projects, list) else [])
            if isinstance(project, dict)
            and project.get("id")
            and isinstance(project.get("appId"), str)
            and project["appId"] != own
            and not is_llm_recovered_project(project)
        ]

    listProjectsElsewhere = list_projects_elsewhere

    async def resolve_missing(
        self,
        project_ids: list[str],
        attempts: int | None = None,
        delay_seconds: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Look up projects the last snapshot did not list.

        The REST API stores a project only once it finishes and the socket posts
        it asynchronously, so a 404 is retried a few times; before anything is
        declared lost the socket's live list is consulted once more, which covers
        a request that was only registered after the snapshot was taken.

        Each id resolves to one of ``{"state": "finished", "project": ...}``,
        ``{"state": "terminal", "project": ...}`` for a confirmed failure or
        cancellation whose full result record is absent,
        ``{"state": "active"}``, ``{"state": "lost"}``, or
        ``{"state": "unknown", "error": ...}`` when a transport error prevented a
        verdict (nothing is changed in that case). Before an id is declared lost
        the owner-scoped live lookup (:meth:`get_status`) is asked too: a pending,
        queued or processing answer makes it ``active``, and a successful answer
        whose result record is not stored yet makes it ``unknown``.
        """

        assert_session = self._capture_session()
        max_attempts = max(1, attempts or int(self._recovery_tuning["missing_project_attempts"]))
        retry_delay = (
            delay_seconds
            if delay_seconds is not None
            else float(self._recovery_tuning["missing_project_retry_seconds"])
        )
        lookup_started_at = time.time()
        lookup_start_tick = asyncio.get_running_loop().time()
        result: dict[str, dict[str, Any]] = {}
        pending = list(dict.fromkeys(project_ids))
        unadmitted = {
            project_id for project_id in pending if project_id in self._unadmitted_requests
        }
        transport = self._admission_transport() if unadmitted else None
        connection_at_lookup = transport._admission_connection if transport is not None else None
        for attempt in range(max_attempts):
            if not pending:
                break
            if attempt > 0:
                await asyncio.sleep(retry_delay)
            assert_session()
            still_missing: list[str] = []
            for project_id in pending:
                try:
                    project = await self.get(project_id)
                    assert_session()
                    self._unadmitted_requests.pop(project_id, None)
                    result[project_id] = {"state": "finished", "project": project}
                except Exception as error:
                    assert_session()
                    if isinstance(error, ApiError) and error.status == 404:
                        still_missing.append(project_id)
                    else:
                        result[project_id] = {"state": "unknown", "error": error}
            pending = still_missing
        if pending:
            # Last word goes to the socket: a project that reached the server
            # after the snapshot was taken is in flight, not lost. `None` means
            # the list could not be fetched.
            live = await self._list_active_project_ids()
            assert_session()
            # Before failing anything, ask the owner-scoped live lookup. It can
            # confirm an active project or a terminal failure/cancellation.
            # A successful completion still needs its full result record and
            # stays unverified until that record arrives.
            # Failed lookups are inconclusive. Only a 404 together with an
            # available live list can confirm absence.
            unlisted = [project_id for project_id in pending if not (live and project_id in live)]
            answers = await asyncio.gather(
                *(self._lookup_unlisted_project(project_id) for project_id in unlisted)
            )
            assert_session()
            checks = dict(zip(unlisted, answers, strict=True))
            for project_id in pending:
                if live and project_id in live:
                    self._unadmitted_requests.pop(project_id, None)
                    result[project_id] = {"state": "active"}
                    continue
                check = checks.get(project_id)
                if check:
                    result[project_id] = check
                    continue
                if live is None:
                    result[project_id] = {
                        "state": "unknown",
                        "error": RuntimeError("The live project list is not available"),
                    }
                    continue
                # Nothing on the server knows it. A request that died with a
                # dropped connection is sent again; one just (re)sent is still
                # being admitted.
                if project_id in unadmitted and project_id not in self._unadmitted_requests:
                    # A live frame or another lookup acknowledged the request
                    # during these reads.
                    result[project_id] = {"state": "active"}
                    continue
                resent = await self._resend_undelivered(
                    project_id, connection_at_lookup, lookup_started_at, lookup_start_tick
                )
                result[project_id] = (
                    {"state": "active"}
                    if resent or self._recently_resubmitted(project_id)
                    else {"state": "lost"}
                )
        return result

    async def _resend_undelivered(
        self,
        project_id: str,
        connection_at_lookup: int | None = None,
        lookup_started_at: float | None = None,
        lookup_start_tick: float | None = None,
    ) -> bool:
        """Send a request again, once, when the server has confirmed it never
        received it and no server frame, snapshot or lookup has mentioned it.

        A request written on a connection that then dropped qualifies at once: a
        frame written into a dead socket can never arrive later. A slow admission
        can stay invisible to lookups, so an opted-in request confirms its
        absence again after the admission window, retires the connection that
        wrote it, and is resent only after a lookup on the replacement still
        finds nothing. Returns whether the project should count as active.
        """

        loop = asyncio.get_running_loop()
        if lookup_started_at is None:
            lookup_started_at = time.time()
        if lookup_start_tick is None:
            lookup_start_tick = loop.time()
        if project_id in self._awaiting_resubmit:
            return True
        request = self._unadmitted_requests.get(project_id)
        sent_on = self._sent_on_generation.get(project_id)
        project = self._project(project_id)
        if request is None or (project is not None and project.finished):
            return False
        opted_in = request.get("retainFailureMessage") is True
        if project_id in self._resubmitted_at:
            return opted_in and self._transport_disconnected
        assert_session = self._capture_session()
        grace = float(self._recovery_tuning["recently_created_grace_seconds"])
        try:
            written_on = self._submission_connections.get(project_id)
            transport = self._admission_transport()
            current = transport._admission_connection if transport is not None else None
            if written_on is not None and (
                self._transport_disconnected or current != connection_at_lookup
            ):
                # The connection changed during the lookup: judge it on the next.
                return True
            check = self._admission_checks.get(project_id)
            renewal = check.get("renewal") if check is not None else None
            if renewal is not None and (current is None or current == renewal["connection"]):
                # The writer is still closing. Give it time, then stop.
                return loop.time() < renewal["until"]
            has_writer = written_on is not None and current is not None
            if not has_writer and (
                sent_on is None
                or sent_on >= self._transport_generation
                or self._transport_disconnected
            ):
                return False
            if opted_in and transport is not None:
                if project is None or self._last_submitted_at(project) > lookup_started_at - grace:
                    return True
                if check is None or lookup_start_tick < check["confirm_at"]:
                    confirm_at = (
                        check["confirm_at"]
                        if check is not None
                        else loop.time()
                        + float(self._recovery_tuning["admission_confirmation_seconds"])
                    )
                    self._admission_checks[project_id] = {"confirm_at": confirm_at}
                    self._schedule_recheck(confirm_at - loop.time())
                    return True
                if current is not None and written_on == current:
                    # Still absent after the admission window, and its writer is
                    # still open. Retire that connection; a lookup on the
                    # replacement decides whether to send it again.
                    check["renewal"] = {
                        "connection": current,
                        "until": loop.time() + _RESUBMIT_RECONNECT_TIMEOUT_SECONDS,
                    }
                    transport._renew_admission_connection(current)
                    return True
            # Claimed before the await so a concurrent lookup cannot send it twice.
            self._awaiting_resubmit.add(project_id)
            self._resubmitted_at[project_id] = time.time()
            self._sent_on_generation.pop(project_id, None)
            _LOGGER.info(
                "Resubmitting project %s after the server confirmed its absence", project_id
            )
            await self._send_job_request(project_id, request, recovery=True)
            assert_session()
            if project is not None and project.finished:
                return False
            self._resubmitted_at[project_id] = time.time()
            if project is not None:
                project._keep_alive()
            self._schedule_recheck(grace)
            return True
        except Exception:
            _LOGGER.warning("Resubmitting project %s failed", project_id, exc_info=True)
            return False
        finally:
            self._awaiting_resubmit.discard(project_id)

    def _recently_resubmitted(self, project_id: str) -> bool:
        """Resubmitted within the recently-created grace: the server may not list it yet."""

        at = self._resubmitted_at.get(project_id)
        grace = float(self._recovery_tuning["recently_created_grace_seconds"])
        return at is not None and time.time() - at < grace

    async def _lookup_unlisted_project(self, project_id: str) -> dict[str, Any] | None:
        """Second opinion for a project neither the terminal REST record nor the
        live socket list knows. Returns ``None`` for a 404; other lookup failures
        remain unknown, preserving the error and retry-after information."""

        try:
            project = await self.get_status(project_id)
        except Exception as error:
            if isinstance(error, ApiError) and error.status == 404:
                return None
            return {"state": "unknown", "error": error}
        if not isinstance(project, dict) or project.get("id") != project_id:
            return {
                "state": "unknown",
                "error": RuntimeError("The status lookup did not identify the project"),
            }
        self._unadmitted_requests.pop(project_id, None)
        if not project.get("finished") and project.get("status") in _IN_FLIGHT_LOOKUP_STATUSES:
            return {"state": "active"}
        if project.get("finished") is True and project.get("status") in {"failed", "canceled"}:
            return {"state": "terminal", "project": project}
        if project.get("finished") is True:
            return {
                "state": "unknown",
                "error": RuntimeError(
                    "The project finished but its full record is not available yet"
                ),
            }
        return {
            "state": "unknown",
            "error": RuntimeError("The project status could not be determined"),
        }

    resolveMissing = resolve_missing

    def _queue_revisions(self) -> dict[str, int]:
        return {project.id: project._queue_revision for project in self._projects}

    async def _queue_sync(
        self,
        snapshot: dict[str, Any],
        reason: str,
        requested_at: float,
        queue_revisions: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Serialize syncs so two snapshots never interleave their replays."""

        assert_session = self._capture_session()
        if queue_revisions is None:
            queue_revisions = self._queue_revisions()
        async with self._sync_lock:
            assert_session()
            return await self._reconcile(snapshot, reason, requested_at, queue_revisions)

    async def _reconcile(
        self,
        snapshot: dict[str, Any],
        reason: str,
        requested_at: float,
        queue_revisions: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        assert_session = self._capture_session()
        if queue_revisions is None:
            queue_revisions = self._queue_revisions()
        result: dict[str, Any] = {
            "reason": reason,
            "snapshot": snapshot,
            "active": [],
            "completed": [],
            "lost": [],
            "unverified": [],
            "recoveredActive": [],
            "recoveredCompleted": [],
        }
        seen: set[str] = set()

        for recovered in snapshot.get("activeProjects") or []:
            assert_session()
            if not isinstance(recovered, dict):
                continue
            project_id = recovered.get("id")
            if not project_id or is_llm_recovered_project(recovered) or project_id in seen:
                continue
            seen.add(project_id)
            self._unadmitted_requests.pop(project_id, None)
            tracked = self._project(project_id)
            if tracked is not None:
                if tracked.finished:
                    continue
                await self._replay_recovered_project(
                    tracked, recovered, queue_revisions.get(project_id, 0)
                )
                result["active"].append(project_id)
            else:
                project = self._rehydrate_project(recovered)
                self._projects.append(project)
                await self._replay_recovered_project(
                    project, recovered, queue_revisions.get(project_id, 0)
                )
                result["recoveredActive"].append(recovered)

        for recovered in snapshot.get("unclaimedCompletedProjects") or []:
            assert_session()
            if not isinstance(recovered, dict):
                continue
            project_id = recovered.get("id")
            if not project_id or is_llm_recovered_project(recovered) or project_id in seen:
                continue
            seen.add(project_id)
            self._unadmitted_requests.pop(project_id, None)
            tracked = self._project(project_id)
            if tracked is not None:
                if tracked.finished:
                    continue
                await self._replay_recovered_project(
                    tracked, recovered, queue_revisions.get(project_id, 0)
                )
                result["completed"].append(project_id)
            elif project_id not in self._recovered_completed_ids:
                # The sync route is read-only, so the same finished project can
                # show up again on the next sync; announce it once per client
                # lifetime.
                self._recovered_completed_ids.add(project_id)
                project = self._rehydrate_project(recovered)
                self._projects.append(project)
                await self._replay_recovered_project(
                    project, recovered, queue_revisions.get(project_id, 0)
                )
                result["recoveredCompleted"].append(
                    {**recovered, "resultUrls": project.result_urls}
                )

        # Tracked, unfinished projects the server did not mention: either they
        # finished (and the socket has already posted them to the REST API) or
        # they are gone. Projects created moments ago may simply not be
        # registered yet.
        grace = float(self._recovery_tuning["recently_created_grace_seconds"])
        assert_session()
        loop = asyncio.get_running_loop()
        missing: list[Project] = []
        next_lookup_at = math.inf
        for project in self._projects:
            # Awaiting-resubmit projects schedule their own recheck once re-sent.
            if project.finished or project.id in seen or project.id in self._awaiting_resubmit:
                continue
            check = (
                self._admission_checks.get(project.id)
                if project.id in self._unadmitted_requests
                else None
            )
            remaining = check["confirm_at"] - loop.time() if check is not None else 0.0
            lookup_at = self._last_submitted_at(project) + grace
            if remaining > 0:
                # The SDK owns the next confirmation. Consumers can skip their own lookup.
                result["active"].append(project.id)
                lookup_at = max(lookup_at, time.time() + remaining)
            elif lookup_at <= requested_at:
                missing.append(project)
                continue
            # Too new to judge now: look again once it is.
            next_lookup_at = min(next_lookup_at, lookup_at)
        if next_lookup_at != math.inf:
            self._schedule_recheck(next_lookup_at - time.time())
        if missing:
            resolved = await self.resolve_missing([project.id for project in missing])
            assert_session()
            for project in missing:
                assert_session()
                if project.finished:
                    continue  # a live event beat the lookup
                resolution = resolved.get(project.id) or {}
                state = resolution.get("state")
                if state == "finished":
                    await self._replay_raw_project(project, resolution["project"], False)
                    result["completed"].append(project.id)
                elif state == "terminal":
                    terminal = resolution["project"]
                    await self._replay_raw_project(
                        project,
                        {
                            **terminal,
                            "status": "errored" if terminal["status"] == "failed" else "cancelled",
                        },
                        False,
                    )
                    result["completed"].append(project.id)
                elif state == "active":
                    project._keep_alive()
                    result["active"].append(project.id)
                elif state == "lost":
                    self.emit(
                        "project",
                        {
                            "type": "error",
                            "projectId": project.id,
                            "error": dict(PROJECT_LOST_ERROR),
                        },
                    )
                    # The JS SDK fails the project from its `project` error
                    # event; this port updates it directly, as `jobError` does.
                    project._update({"status": "failed", "error": dict(PROJECT_LOST_ERROR)})
                    result["lost"].append(project.id)
                else:
                    result["unverified"].append(project.id)

        assert_session()
        if result["recoveredActive"]:
            self.emit("activeProjectsRecovered", result["recoveredActive"])
        if result["recoveredCompleted"]:
            self.emit("completedProjectsRecovered", result["recoveredCompleted"])
        self.emit("projectsSynced", result)
        return result

    def _rehydrate_project(self, recovered: dict[str, Any]) -> Project:
        project = Project(
            project_params_from_recovered_project(recovered),
            self,
            id=recovered["id"],
            recovered=True,
        )
        request = decode_client_request_data(recovered.get("clientRequestData")) or {}
        if isinstance(request.get("mediaEncryption"), dict):
            project._mark_media_encryption_requested()
        return project

    async def _replay_recovered_project(
        self, project: Project, recovered: dict[str, Any], queue_revision: int | None = None
    ) -> None:
        await self._replay_raw_project(project, recovered, True, queue_revision)

    async def _replay_raw_project(
        self,
        project: Project,
        raw: dict[str, Any],
        include_in_flight_jobs: bool,
        queue_revision: int | None = None,
    ) -> None:
        """Bring a tracked project up to date by replaying the frames it missed.

        The frames are synthesized from a server-side view of the project. Going
        through the regular handlers means every consumer - tracked ``Project``
        instances and API-level ``project`` / ``job`` listeners alike - sees
        exactly what a live connection would have delivered. Nothing is ever
        downgraded: a job or project already finished locally ignores an older
        in-flight state.
        """

        assert_session = self._capture_session()
        project_id = project.id
        replay_in_flight = queue_revision is None or queue_revision == project._queue_revision
        project._set_queue_state(raw, queue_revision)
        replay_revision = project._queue_revision
        step_count = raw.get("stepCount")
        if not isinstance(step_count, (int, float)) or isinstance(step_count, bool):
            step_count = project.params.get("steps")
        jobs: list[dict[str, Any]] = [
            *(raw.get("workerJobs") or [] if include_in_flight_jobs else []),
            *(raw.get("completedWorkerJobs") or []),
        ]
        replayed: set[str] = set()

        for job in jobs:
            assert_session()
            # New live activity wins over older in-flight worker states. Keep
            # terminal result recovery available even if another result retried.
            if project._queue_revision != replay_revision:
                replay_in_flight = False
            if not isinstance(job, dict):
                continue
            img_id = job.get("imgID") or job.get("id")
            if not img_id or img_id in replayed:
                continue
            replayed.add(img_id)
            local = project.job(img_id)
            status = job.get("status")
            worker = job.get("worker") if isinstance(job.get("worker"), dict) else {}
            worker_name = worker.get("username") or worker.get("name") or ""

            if status == "jobCompleted":
                if local is not None and local.finished:
                    continue
                frame: dict[str, Any] = {
                    "jobID": project_id,
                    "imgID": img_id,
                    "jobIndex": job.get("jobIndex"),
                    "triggeredNSFWFilter": bool(job.get("triggeredNSFWFilter")),
                    "userCanceled": job.get("reason") == "artistCanceled",
                }
                if isinstance(job.get("performedSteps"), (int, float)):
                    frame["performedStepCount"] = job["performedSteps"]
                if isinstance(job.get("seedUsed"), (int, float)):
                    frame["lastSeed"] = str(job["seedUsed"])
                if isinstance(job.get("resultUrl"), str) and job["resultUrl"]:
                    frame["resultUrl"] = job["resultUrl"]
                if job.get("nsfwDetected") is not None:
                    frame["nsfwDetected"] = job["nsfwDetected"]
                if isinstance(job.get("nsfwSources"), list):
                    frame["nsfwSources"] = job["nsfwSources"]
                frame.update(_video_export_fields(job))
                if isinstance(job.get("result"), dict):
                    frame.update(_job_provenance_from_result(job["result"]) or {})
                    if project.params.get("modelId") == MING_LAYER_MODEL_ID:
                        frame["layerSet"] = job["result"].get("layerSet")
                    if job["result"].get("seedAudioArtifacts"):
                        frame["seedAudioArtifacts"] = job["result"]["seedAudioArtifacts"]
                    if job["result"].get("layers") is not None:
                        frame["layers"] = job["result"]["layers"]
                await self._apply_job_result(frame)
                continue

            if status == "jobError":
                if local is not None and local.finished:
                    continue
                reason = job.get("reason") if isinstance(job.get("reason"), str) else ""
                reason = reason or "genfailure"
                self._handle_job_error(
                    {
                        "jobID": project_id,
                        "imgID": img_id,
                        "isFromWorker": True,
                        "jobIndex": job.get("jobIndex"),
                        "error": reason,
                        "error_message": (
                            "Sensitive content detected."
                            if reason == "sensitiveContent"
                            else reason
                        ),
                    }
                )
                replay_revision = project._queue_revision
                continue

            if (
                not include_in_flight_jobs
                or not replay_in_flight
                or is_recovered_job_finished(str(status))
                or (local is not None and local.finished)
            ):
                continue
            if status in {"assigned", "initiatingModel"}:
                self._handle_job_state(
                    {
                        "type": "initiatingModel",
                        "jobID": project_id,
                        "imgID": img_id,
                        "workerName": worker_name,
                        "jobIndex": job.get("jobIndex"),
                    }
                )
            elif status in {"jobStarted", "jobProgress"}:
                self._handle_job_state(
                    {
                        "type": "jobStarted",
                        "jobID": project_id,
                        "imgID": img_id,
                        "workerName": worker_name,
                        "jobIndex": job.get("jobIndex"),
                    }
                )
                performed = job.get("performedSteps")
                performed = performed if isinstance(performed, (int, float)) else 0
                if performed > 0 or isinstance(step_count, (int, float)):
                    progress: dict[str, Any] = {
                        "jobID": project_id,
                        "imgID": img_id,
                        "step": performed,
                    }
                    if isinstance(step_count, (int, float)):
                        progress["stepCount"] = step_count
                    self._handle_job_progress(progress)
            replay_revision = project._queue_revision

        assert_session()
        if project.finished:
            return
        status = raw.get("status")
        if status == "completed":
            self._handle_job_state({"type": "jobCompleted", "jobID": project_id})
        elif status == "errored":
            reason = raw.get("reason") if isinstance(raw.get("reason"), str) else ""
            reason = reason if reason and reason != "allJobsCompleted" else "genfailure"
            message = _recovered_error_message(reason, raw)
            # Compact status snapshots omit jobs. Settle every known unfinished
            # attempt before the parent, preserving already delivered results.
            for job in project.jobs:
                if job.finished:
                    continue
                self._handle_job_error(
                    {
                        "jobID": project_id,
                        "imgID": job.id,
                        "isFromWorker": True,
                        "error": reason,
                        "error_message": message,
                    }
                )
            self._handle_job_error(
                {
                    "jobID": project_id,
                    "isFromWorker": True,
                    "error": reason,
                    "error_message": message,
                }
            )
        elif status == "cancelled":
            for job in project.jobs:
                if job.finished:
                    continue
                job._update({"status": "canceled", "error": None})
                self._handle_job_error(
                    {
                        "jobID": project_id,
                        "imgID": job.id,
                        "isFromWorker": False,
                        "error": "artistCanceled",
                        "error_message": "artistCanceled",
                    }
                )
            # Route through the regular error path so API-level listeners learn
            # about the cancellation too, then settle the instance on `canceled`.
            self._handle_job_error(
                {
                    "jobID": project_id,
                    "isFromWorker": False,
                    "error": "artistCanceled",
                    "error_message": "artistCanceled",
                }
            )
            project._update({"status": "canceled", "error": None})
        elif status in {"queued", "active"}:
            # Position and start estimate arrive with the server's next queue
            # broadcast (every 500ms); only the status is known here.
            if project.status == "pending":
                project._update({"status": "queued"})

    async def switch_to_premium_spark(
        self, project_id: str, *, timeout: float | None = None
    ) -> dict[str, Any]:
        """Run one waiting Unlimited plan project on Premium Spark now.

        Use it when :attr:`Project.pay_as_you_go` offers it; the project runs at
        its normal Premium Spark price. The server re-checks every condition when
        asked. The result dict has a ``status``:

        - ``"switched"``: the project runs on Premium Spark; its price was
          charged once.
        - ``"refused"``: this request costs nothing; ``reason`` says why. A debit
          the server had already started (after ``"payment_failed"``,
          ``"no_idle_worker"`` or ``"started"``) is cancelled, and the balance can
          take a moment to show it.
          ``"started"`` and ``"not_eligible"`` clear the offer at once. After any
          other refusal (for example ``"insufficient_premium_spark"``, where an
          app can offer a Spark purchase and ask again) the server's next queue
          update decides whether the offer stays. ``"not_sent"`` comes from this
          client: the request never left it, so it says nothing about an earlier
          request.
        - ``"unknown"`` (``"timeout"``, ``"not_found"``, ``"session_changed"``,
          ``"unrecognized_reply"``): the server may have switched and charged the
          project. Treat the payment as possibly made. Asking again is safe and
          never charges twice: it answers ``"switched"`` if the earlier request
          switched, a refusal from the server if it costs nothing, or
          ``"unknown"`` again (including ``"not_found"`` once the creation has
          finished). While it stays unknown, check the member's Spark history or
          the creation's result rather than assuming either way.

        A repeated call while one is pending shares its result. If the
        connection drops while the request is pending, the client sends it once
        more after reconnecting, because the server replies only on the socket
        that asked. ``timeout`` (default 45 seconds) counts from when the
        request is sent and restarts after that one re-send.
        """
        key = project_id.upper()
        existing = self._pay_as_you_go_switches.get(key)
        if existing is not None:
            return await asyncio.shield(existing.result)
        seconds = (
            float(timeout)
            if isinstance(timeout, (int, float))
            and not isinstance(timeout, bool)
            and math.isfinite(timeout)
            and timeout > 0
            else _PAY_AS_YOU_GO_SWITCH_TIMEOUT_SECONDS
        )
        pending = self._start_premium_spark_switch(project_id, seconds)
        self._pay_as_you_go_switches[key] = pending
        try:
            return await asyncio.shield(pending.result)
        finally:
            if self._pay_as_you_go_switches.get(key) is pending:
                self._pay_as_you_go_switches.pop(key, None)

    switchToPremiumSpark = switch_to_premium_spark

    def _start_premium_spark_switch(
        self, project_id: str, timeout_seconds: float
    ) -> _PendingPremiumSparkSwitch:
        loop = asyncio.get_running_loop()
        upper_id = project_id.upper()
        outcome: asyncio.Future[dict[str, Any]] = loop.create_future()
        state: dict[str, Any] = {"timer": None, "remove_connected": None}
        session_version = self._session_version

        def finish(result: dict[str, Any]) -> None:
            if outcome.done():
                return
            remove_reply()
            if state["remove_connected"] is not None:
                state["remove_connected"]()
            if state["timer"] is not None:
                state["timer"].cancel()
            outcome.set_result(result)

        def on_reply(data: Any) -> None:
            job_id = data.get("jobID") if isinstance(data, dict) else None
            if str(job_id or "").upper() != upper_id:
                return
            finish(normalize_pay_as_you_go_switch_result(project_id, data))

        remove_reply = self.client.socket.on("projectPaymentSwitch", on_reply)

        def arm_timer() -> None:
            if outcome.done():
                return
            if state["timer"] is not None:
                state["timer"].cancel()
            state["timer"] = loop.call_later(
                timeout_seconds,
                finish,
                {
                    "projectId": project_id,
                    "status": "unknown",
                    "reason": "timeout",
                    "message": "No reply arrived, so the payment state is unknown. Asking again is safe.",
                },
            )

        async def send() -> bool:
            """False only when the request certainly never left this client."""
            try:
                await self.client.socket.send(
                    "switchProjectToPremiumSpark", {"projectId": project_id}
                )
                return True
            except Exception:
                # A failed send writes nothing (the socket raises before the frame
                # goes out); a session that ended meanwhile is settled as unknown.
                return False

        async def run() -> None:
            delivered = await send()
            if outcome.done():
                return
            if not delivered:
                if session_version != self._session_version:
                    finish(
                        {"projectId": project_id, "status": "unknown", "reason": "session_changed"}
                    )
                else:
                    finish({"projectId": project_id, "status": "refused", "reason": "not_sent"})
                return
            sent_generation = self._transport_generation

            def on_connected(_data: Any = None) -> None:
                if outcome.done() or self._transport_generation == sent_generation:
                    return
                if state["remove_connected"] is not None:
                    state["remove_connected"]()
                    state["remove_connected"] = None
                if state["timer"] is not None:
                    state["timer"].cancel()
                    state["timer"] = None

                async def resend() -> None:
                    # The server replies only on the socket that asked: ask once
                    # more from the new one. Repeats never charge twice.
                    await send()
                    arm_timer()

                self._track_task(resend())

            state["remove_connected"] = self.client.on("connected", on_connected)
            arm_timer()

        self._track_task(run())

        async def settle_offer() -> dict[str, Any]:
            result = await outcome
            # Clear the offer only when the outcome ends it for good; the server's
            # next projectQueue update decides every other case.
            clears = result["status"] == "switched" or (
                result["status"] == "refused"
                and result["reason"] in PAY_AS_YOU_GO_REFUSALS_CLEARING_OFFER
            )
            if clears:
                project = next(
                    (item for item in self._projects if item.id.upper() == upper_id), None
                )
                if project is not None and project.pay_as_you_go is not None:
                    project._update({"payAsYouGo": None})
            return result

        return _PendingPremiumSparkSwitch(project_id, asyncio.ensure_future(settle_offer()), finish)

    async def cancel(self, project_id: str) -> None:
        existing = self._cancellation_requests.get(project_id)
        if existing is not None:
            await existing
            return
        task = asyncio.create_task(self._cancel_once(project_id))
        self._cancellation_requests[project_id] = task
        try:
            await task
        finally:
            if self._cancellation_requests.get(project_id) is task:
                self._cancellation_requests.pop(project_id, None)

    async def _cancel_once(self, project_id: str) -> None:
        project = next((item for item in self._projects if item.id == project_id), None)
        if project is not None and project.finished:
            return
        confirmation: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        def confirmed(data: Any) -> None:
            if not isinstance(data, dict) or data.get("jobID") != project_id:
                return
            if confirmation.done():
                return
            if data.get("didCancel"):
                confirmation.set_result(None)
            else:
                confirmation.set_exception(
                    RuntimeError(
                        data.get("error_message")
                        or "Cancellation could not be confirmed. The job is still running; please try again."
                    )
                )

        remove = self.client.socket.on("artistCancelConfirmation", confirmed)
        try:
            await asyncio.gather(
                self.client.socket.send(
                    "jobError",
                    {
                        "jobID": project_id,
                        "error": "artistCanceled",
                        "error_message": "artistCanceled",
                        "isFromWorker": False,
                    },
                ),
                asyncio.wait_for(confirmation, timeout=_CANCELLATION_CONFIRMATION_TIMEOUT_SECONDS),
            )
        except asyncio.TimeoutError as error:
            raise RuntimeError(
                "Cancellation could not be confirmed. The job is still running; please try again."
            ) from error
        finally:
            remove()
        if project:
            self._projects.remove(project)
            for job in project.jobs:
                if not job.finished:
                    job._update({"status": "canceled"})
            if not project.finished:
                project._update({"status": "canceled"})

    async def _notify_project_timed_out(self, project_id: str) -> None:
        await self.client.socket.send(
            "jobError",
            {
                "jobID": project_id,
                "error": "artistCanceled",
                "error_message": "artistCanceled",
                "isFromWorker": False,
            },
        )

    async def upload_url(self, params: dict[str, Any] | None = None, **kwargs: Any) -> str:
        response = await self.client.rest.get(
            "/v1/image/uploadUrl", normalize_params(params, **kwargs)
        )
        return response["data"]["uploadUrl"]

    uploadUrl = upload_url

    async def download_url(self, params: dict[str, Any] | None = None, **kwargs: Any) -> str:
        response = await self.client.rest.get(
            "/v1/image/downloadUrl", normalize_params(params, **kwargs)
        )
        try:
            return response["data"]["downloadUrl"]
        except (KeyError, TypeError) as error:
            raise RuntimeError(f"API returned no downloadUrl: {response!r}") from error

    downloadUrl = download_url

    async def media_upload_url(self, params: dict[str, Any] | None = None, **kwargs: Any) -> str:
        response = await self.client.rest.get(
            "/v1/media/uploadUrl", normalize_params(params, **kwargs)
        )
        return response["data"]["uploadUrl"]

    mediaUploadUrl = media_upload_url

    async def media_download_url(self, params: dict[str, Any] | None = None, **kwargs: Any) -> str:
        response = await self.client.rest.get(
            "/v1/media/downloadUrl", normalize_params(params, **kwargs)
        )
        try:
            return response["data"]["downloadUrl"]
        except (KeyError, TypeError) as error:
            raise RuntimeError(f"API returned no downloadUrl: {response!r}") from error

    mediaDownloadUrl = media_download_url

    async def get_supported_models(self, force_refresh: bool = False) -> list[dict[str, Any]]:
        if (
            self._supported_models is not None
            and not force_refresh
            and time.time() - self._supported_models_at < 86400
        ):
            return list(self._supported_models)
        self._supported_models = await self.client.socket.get("/api/v1/models/list")
        self._supported_models_at = time.time()
        return list(self._supported_models)

    getSupportedModels = get_supported_models

    async def _get_model_tiers(self, force_refresh: bool = False) -> dict[str, Any]:
        if (
            self._model_tiers is not None
            and not force_refresh
            and time.time() - self._model_tiers_at < 86400
        ):
            return dict(self._model_tiers)
        self._model_tiers = await self.client.socket.get("/api/v2/models/tiers")
        self._model_tiers_at = time.time()
        return dict(self._model_tiers)

    @staticmethod
    def _map_options(
        data: dict[str, Any] | None, aliases: dict[str, str] | None = None
    ) -> dict[str, Any]:
        if not data:
            return {"allowed": [], "default": None}
        aliases = aliases or {}
        return {
            "allowed": [aliases.get(item, item) for item in data.get("allowed", [])],
            "default": aliases.get(data.get("default"), data.get("default")),
        }

    @staticmethod
    def _map_range(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "min": data["min"],
            "max": data["max"],
            "step": 10 ** -data["decimals"] if data.get("decimals") else data.get("step", 1),
            "default": data["default"],
        }

    async def get_model_options(self, model_id: str) -> dict[str, Any]:
        models, tiers = await asyncio.gather(self.get_supported_models(), self._get_model_tiers())
        model = next((item for item in models if item.get("id") == model_id), None)
        if not model:
            raise ValueError(f"Model {model_id} not supported")
        tier = tiers.get(model.get("tier"))
        if not tier:
            raise ValueError(
                f'Unable to find model tier "{model.get("tier")}" please contact support'
            )
        kind = tier.get("type") or "image"
        options: dict[str, Any] = {"type": kind}
        if kind == "video":
            # Video upscale catalog fields, carried through as the tier states them.
            for field in (
                "task",
                "outputResolutions",
                "preservesSourceTiming",
                "requiresReferenceVideo",
            ):
                if field in tier:
                    value = tier[field]
                    options[field] = list(value) if isinstance(value, list) else value
        sampler = tier.get("comfySampler") or tier.get("sampler")
        scheduler = tier.get("comfyScheduler") or tier.get("scheduler")
        if sampler:
            options["sampler"] = self._map_options(sampler, _SAMPLER_ALIASES)
        elif kind != "audio":
            options["sampler"] = self._map_options(None)
        if scheduler:
            options["scheduler"] = self._map_options(scheduler, _SCHEDULER_ALIASES)
        elif kind != "audio":
            options["scheduler"] = self._map_options(None)
        for field in (
            "steps",
            "guidance",
            "width",
            "height",
            "duration",
            "bpm",
            "promptStrength",
            "creativity",
            "shift",
        ):
            if tier.get(field):
                options[field] = self._map_range(tier[field])
        if tier.get("fps"):
            fps = tier["fps"]
            # A video tier's fps passes through unchanged: FlashVSR advertises a
            # {min, max, default} range rather than an allowed list.
            if kind != "video":
                options["fps"] = self._map_options(fps)
            else:
                options["fps"] = dict(fps) if isinstance(fps, dict) else fps
        if kind == "video" and tier.get("forecastCache"):
            options["forecastCache"] = copy.deepcopy(tier["forecastCache"])
        for field in ("timesignature", "language", "keyscale", "vae"):
            if tier.get(field):
                options[field] = self._map_options(tier[field])
        if tier.get("speaker"):
            options["speaker"] = self._map_options(tier["speaker"])
        if tier.get("instruct"):
            options["instruct"] = {
                "maxLength": tier["instruct"]["maxLength"],
                "required": tier["instruct"].get("required") is True,
            }
        if tier.get("referenceText"):
            options["referenceText"] = {"maxLength": tier["referenceText"]["maxLength"]}
        if tier.get("fullText"):
            options["fullText"] = {"default": tier["fullText"]["default"]}
        if tier.get("acceptInputAudio"):
            options["acceptsReferenceAudio"] = True
        if tier.get("requiresReferenceAudio"):
            options["acceptsReferenceAudio"] = True
            options["requiresReferenceAudio"] = True
        if tier.get("composerMode"):
            options["composerMode"] = {"default": tier["composerMode"]["default"]}
        if model_id == MING_LAYER_MODEL_ID and tier.get("type") == "image":
            options.update(ming_layers.catalog_options(tier))
        if tier.get("maxPixels") is not None:
            options["maxPixels"] = tier["maxPixels"]
        return options

    getModelOptions = get_model_options

    async def get_size_presets(
        self, network: str, model_id: str, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        # Unlike JS's global 10m cache, rely on the HTTP layer; callers can cache safely.
        return await self.client.socket.get(
            f"/api/v1/size-presets/network/{quote(network, safe='')}/model/{quote(model_id, safe='')}"
        )

    getSizePresets = get_size_presets

    async def get_available_models(self, network: str) -> list[dict[str, Any]]:
        workers, models = await asyncio.gather(
            self.client.socket.get(f"/api/v1/status/network/{quote(network, safe='')}/models"),
            self.get_supported_models(),
        )
        result = []
        for sid, count in workers.items():
            model = next((item for item in models if item.get("SID") == int(sid)), {})
            result.append(
                {
                    "id": model.get("id", sid),
                    "name": model.get("name", sid.replace("-", " ")),
                    "workerCount": count,
                    "media": model.get("media", "image"),
                }
            )
        return result

    getAvailableModels = get_available_models

    async def get_video_asset_config(self, model_id: str) -> dict[str, Any]:
        if not self.is_video_model_id(model_id):
            raise _api_error(f"Model {model_id} is not a video model")
        workflow = get_video_workflow_type(model_id)
        return {
            "workflowType": workflow,
            **({"assets": _video_asset_requirements(model_id)} if workflow else {}),
        }

    getVideoAssetConfig = get_video_asset_config

    @staticmethod
    def _cost(response: dict[str, Any]) -> dict[str, Any]:
        quote_data = response["quote"]["project"]
        cost = {
            "token": quote_data["costInToken"],
            "usd": quote_data["costInUSD"],
            "spark": quote_data["costInSpark"],
            "sogni": quote_data["costInSogni"],
        }
        # Live per-model/settings benchmark data, sourced from the server's rolling
        # sample window rather than the render-second cost abstraction (which is
        # calibrated for pricing and can diverge sharply from wall-clock time).
        # Both keys are omitted whenever the server has no samples yet for this
        # exact combination, so treat their absence as "no estimate available"
        # rather than falling back to a guess.
        benchmark = response.get("benchmark")
        if isinstance(benchmark, dict):
            render = benchmark.get("estimatedRenderTimeSec")
            total = benchmark.get("estimatedTotalTimeSec")
            if render is not None:
                cost["estimatedRenderSeconds"] = render
            if total is not None:
                cost["estimatedTotalSeconds"] = total
        # Share of the signed-in subscriber's daily fair-use capacity the project
        # would draw. Sent only when the plan covers it on Fast; absent for
        # guests, premium-vendor models, token billing, trials and Relaxed.
        fair_use = response.get("dailyFairUse")
        if isinstance(fair_use, dict) and fair_use.get("pct") is not None:
            cost["dailyFairUsePct"] = fair_use["pct"]
        monthly = response.get("monthlyFairUse")
        if isinstance(monthly, dict) and monthly.get("pct") is not None:
            cost["monthlyFairUsePct"] = monthly["pct"]
        model_quote = response.get("quote", {}).get("model")
        if (
            isinstance(model_quote, dict)
            and isinstance(model_quote.get("loraCount"), int)
            and not isinstance(model_quote.get("loraCount"), bool)
            and model_quote["loraCount"] > 0
        ):
            cost["loraCount"] = model_quote["loraCount"]
            if model_quote.get("loraCostMultiplier") is not None:
                cost["loraCostMultiplier"] = model_quote["loraCostMultiplier"]
            if model_quote.get("loraSurchargePct") is not None:
                cost["loraSurchargePct"] = model_quote["loraSurchargePct"]
        return cost

    @staticmethod
    def _resolve_estimate_lora_count(data: dict[str, Any]) -> int:
        if "loraCount" in data and data["loraCount"] is not None:
            raw_count = data["loraCount"]
            if (
                isinstance(raw_count, (int, float))
                and not isinstance(raw_count, bool)
                and math.isfinite(raw_count)
            ):
                normalized = math.floor(raw_count)
                return normalized if normalized > 0 else 0
            return 0
        loras = data.get("loras")
        if not isinstance(loras, (list, tuple)) or not loras:
            return 0
        strengths = data.get("loraStrengths")
        strength_list = strengths if isinstance(strengths, (list, tuple)) else ()
        count = 0
        for idx, item in enumerate(loras):
            if not isinstance(item, str) or not item.strip():
                continue
            if idx < len(strength_list):
                strength = strength_list[idx]
                if not isinstance(strength, bool) and strength == 0:
                    continue
            count += 1
        return count

    async def plan_layers(
        self, params: MingLayerPlanRequest | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Plan ordered editable parts from a source image URL or data URI."""
        body = normalize_params(params, **kwargs)
        if "sourceImageUrl" in body:
            body["source_image_url"] = body.pop("sourceImageUrl")
        return await self.client.rest.post("/v1/image/planLayers", body)

    planLayers = plan_layers

    async def estimate_cost(
        self, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        data = normalize_params(params, **kwargs)
        network = data.get("network", "fast")
        model = data["model"]
        is_ming_layer = model == MING_LAYER_MODEL_ID
        is_ming_design = model == MING_IMAGE_DESIGN_MODEL_ID
        if is_ming_layer:
            recipe = {
                key: data[key]
                for key in ("outputFormat", "guidance", "sampler", "startingImageStrength")
                if key in data
            }
            if "stepCount" in data:
                recipe["steps"] = data["stepCount"]
            recipe["numberOfMedia"] = data.get("imageCount")
            ming_layers.validate_recipe(recipe)
            if _js_truthy(data.get("contextImages")) or _js_truthy(data.get("cnEnabled")):
                raise ValueError("Ming Image 0.2 Design-Layer requires exactly one startingImage")
            data.update(stepCount=12, previewCount=0)
            if not (data.get("width") and data.get("height")):
                data.update(width=0, height=0)
        if is_ming_design:
            context_count = data.get("contextImages")
            if context_count is not None and (
                isinstance(context_count, bool)
                or not isinstance(context_count, int)
                or context_count < 0
                or context_count > 1
            ):
                raise ValueError("Ming Image 0.2 Design accepts at most 1 non-empty context image.")
            _validate_ming_image_size(
                width=data.get("width"),
                height=data.get("height"),
                size_preset=data.get("sizePreset"),
            )
            data["stepCount"] = MING_IMAGE_DESIGN_RECIPE["steps"]
        if model == KANDINSKY_IMAGESR2_MODEL_ID:
            variant = (
                KANDINSKY_IMAGESR2_DEFAULT_VARIANT
                if data.get("templateVariant") is None
                else data["templateVariant"]
            )
            if not isinstance(variant, str) or variant not in KANDINSKY_IMAGESR2_VARIANTS:
                raise ValueError(
                    f"templateVariant must be one of: {', '.join(KANDINSKY_IMAGESR2_VARIANTS)}"
                )
            if data.get("width") and data.get("height"):
                _validate_kandinsky_imagesr2_source(variant, data["width"], data["height"])
        model_options = await self.get_model_options(model)
        if is_ming_layer and "mingLayers" in data:
            data["mingLayers"] = _nested_params(data["mingLayers"])
            ming_layers.validate_options(data["mingLayers"], model_options.get("mingLayerCounts"))
        if data.get("outputFormat") == "gif" and (
            not data.get("sizePreset")
            or data.get("sizePreset") == "custom"
            or data.get("width")
            or data.get("height")
        ):
            data = {**data, **_gif_frame_size(data)}
            data.pop("sizePreset", None)
        path: list[Any] = [
            data.get("tokenType", "spark"),
            network,
            model,
            data["imageCount"],
            data["stepCount"],
            data["previewCount"],
            1 if data.get("cnEnabled") else 0,
            1 - data["startingImageStrength"] if data.get("startingImageStrength") else 0,
        ]
        if data.get("sizePreset"):
            presets = await self.get_size_presets(network, model)
            preset = next((item for item in presets if item["id"] == data["sizePreset"]), None)
            if not preset:
                raise ValueError("Invalid size preset")
            path.extend([preset["width"], preset["height"]])
        else:
            path.extend([data.get("width", 0), data.get("height", 0)])
        version = 2
        if is_ming_design:
            version = 3
            path.extend(
                [
                    MING_IMAGE_DESIGN_RECIPE["guidance"],
                    MING_IMAGE_DESIGN_RECIPE["sampler"],
                    data.get("contextImages", 0),
                ]
            )
        elif is_ming_layer:
            version = 3
            path.extend([2, "euler", 0])
        elif data.get("sampler") or "contextImages" in data:
            version = 3
            path.extend(
                [data.get("guidance", 0), data.get("sampler", "_"), data.get("contextImages", 0)]
            )
        query = {
            key: data[key]
            for key in (
                "gptImageQuality",
                "gptImageComplexity",
                "gptImageFrameCount",
                "gptImageFrameDurationMs",
                "outputFormat",
            )
            if data.get(key)
        }
        if is_ming_layer and "mingLayers" in data:
            pricing = ming_layers.pricing_inputs(data["mingLayers"])
            query = {"mingLayers": json.dumps(pricing, separators=(",", ":")), **query}
        # Seedream layer decomposition is quoted at the most it can return; its
        # charge settles to the images actually returned. The background and
        # text recognition do not change the price and are not sent.
        if model == KANDINSKY_IMAGESR2_MODEL_ID and data.get("templateVariant"):
            query["templateVariant"] = data["templateVariant"]
        if data.get("seedreamLayerDecomposition"):
            query["seedreamLayerDecomposition"] = "true"
        if data.get("seedreamLayerSize"):
            query["seedreamLayerSize"] = data["seedreamLayerSize"]
        if data.get("seedreamLayerMaxImages") is not None:
            query["seedreamLayerMaxImages"] = str(data["seedreamLayerMaxImages"])
        if data.get("billingMode"):
            query["billingMode"] = data["billingMode"]
        if "priorityMode" in data:
            query["priorityMode"] = str(data["priorityMode"]).lower()
        if data.get("includeMonthlyFairUse") is True:
            query["includeMonthlyFairUse"] = "true"
        active_lora_count = self._resolve_estimate_lora_count(data)
        if active_lora_count > 0:
            query["loraCount"] = str(active_lora_count)
        response = await self.client.socket.get(
            f"/api/v{version}/job/estimate/" + "/".join(quote(str(item), safe="") for item in path),
            query,
        )
        return self._cost(response)

    estimateCost = estimate_cost

    async def estimate_enhancement_cost(
        self,
        strength: str,
        token_type: str = "spark",
        size: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Estimate ``job.enhance(strength)``; ``size`` is the image's width and height."""
        return await self.estimate_cost(
            network=_ENHANCEMENT_DEFAULTS["network"],
            token_type=token_type,
            model=_ENHANCEMENT_DEFAULTS["modelId"],
            image_count=1,
            step_count=_ENHANCEMENT_DEFAULTS["steps"],
            preview_count=0,
            cn_enabled=False,
            # Guide influence, exactly as enhance() submits it: light keeps the most.
            starting_image_strength=1 - _enhancement_strength(strength),
            **({"width": size["width"], "height": size["height"]} if size else {}),
        )

    estimateEnhancementCost = estimate_enhancement_cost

    async def estimate_video_cost(
        self, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        data = normalize_params(params, **kwargs)
        _reject_retired_output_scale(data)
        _validate_seedance_flash_size(data)
        _validate_seedance_draft_fields(data)
        forecast_cache = _validate_forecast_cache(data.get("forecastCache"), data["model"])
        frames = _estimate_frames(data)
        path: list[Any] = [
            data["tokenType"],
            data["model"],
            data["width"],
            data["height"],
            frames,
            data["fps"],
        ]
        count = data.get("numberOfMedia", 1)
        if data.get("steps") is not None:
            path.extend([data["steps"], count])
        elif count != 1:
            path.extend([0, count])
        is_prism_estimate = is_minimax_h3_prism_model(
            data["model"]
        ) or is_minimax_h3_singularity_v3_model(data["model"])
        has_video = (
            bool(data.get("hasVideoInput"))
            or (
                bool(data.get("referenceVideo"))
                and (not is_prism_estimate or data.get("extendOutput") is not None)
            )
            or bool(data.get("referenceVideoUrls"))
        )
        # Video upscale source geometry is only meaningful as a pair.
        source_size = (
            (_query_number(data["sourceWidth"]), _query_number(data["sourceHeight"]))
            if data.get("sourceWidth") is not None and data.get("sourceHeight") is not None
            else (None, None)
        )
        # MiniMax H3 keyframes: the first two are included, each extra one adds output
        # time at the job's rate (0.75 s FastH3, 0.3 s other tiers). A keyframes list is
        # priced by its length; none sends no parameter.
        keyframe_count = data.get("keyframeCount")
        if keyframe_count is None and isinstance(data.get("keyframes"), (list, tuple)):
            keyframe_count = len(data["keyframes"])
        # SAM 3 video selection: the job's own sam3VideoPrompt. Only the options
        # that change its price are sent (the number of objects and the memory
        # mode), and only when the prompt has them; the server holds them to the
        # limits admission applies to the same prompt.
        sam3_video_prompt = data.get("sam3VideoPrompt")
        sam3_query: dict[str, Any] = {}
        if isinstance(sam3_video_prompt, dict):
            if isinstance(sam3_video_prompt.get("objects"), (list, tuple)):
                sam3_query["sam3ObjectCount"] = len(sam3_video_prompt["objects"])
            if sam3_video_prompt.get("memory") is not None:
                sam3_query["sam3Memory"] = sam3_video_prompt["memory"]
        active_lora_count = self._resolve_estimate_lora_count(data)
        response = await self.client.socket.get(
            "/api/v1/job-video/estimate/" + "/".join(quote(str(item), safe="") for item in path),
            {
                "sourceWidth": source_size[0],
                "sourceHeight": source_size[1],
                "hasVideoInput": 1 if has_video else None,
                "referenceImageCount": (
                    math.floor(data["referenceImageCount"])
                    if isinstance(data.get("referenceImageCount"), (int, float))
                    and not isinstance(data.get("referenceImageCount"), bool)
                    and math.isfinite(data["referenceImageCount"])
                    and data["referenceImageCount"] >= 0
                    else None
                ),
                "referenceVideoCount": (
                    math.floor(data["referenceVideoCount"])
                    if isinstance(data.get("referenceVideoCount"), (int, float))
                    and not isinstance(data.get("referenceVideoCount"), bool)
                    and math.isfinite(data["referenceVideoCount"])
                    and data["referenceVideoCount"] >= 0
                    else None
                ),
                "referenceVideoDurationSeconds": (
                    data["referenceVideoDurationSeconds"]
                    if isinstance(data.get("referenceVideoDurationSeconds"), (int, float))
                    and not isinstance(data.get("referenceVideoDurationSeconds"), bool)
                    and math.isfinite(data["referenceVideoDurationSeconds"])
                    and data["referenceVideoDurationSeconds"] >= 0
                    else None
                ),
                "keyframeCount": (
                    math.floor(keyframe_count)
                    if isinstance(keyframe_count, (int, float))
                    and not isinstance(keyframe_count, bool)
                    and math.isfinite(keyframe_count)
                    and keyframe_count > 0
                    else None
                ),
                **({"loraCount": active_lora_count} if active_lora_count > 0 else {}),
                **({"forecastCache": forecast_cache} if forecast_cache is not None else {}),
                **sam3_query,
                # Unpinned, the job renders on the connection's network, so
                # quote that one.
                "network": data.get("network") or self._current_network(),
                "billingMode": data.get("billingMode"),
                **(
                    {"includeMonthlyFairUse": "true"}
                    if data.get("includeMonthlyFairUse") is True
                    else {}
                ),
                **({"seedanceDraft": "1"} if data.get("seedanceDraft") is True else {}),
                **(
                    {"seedanceDraftJobId": data["seedanceDraftJobId"]}
                    if "seedanceDraftJobId" in data
                    else {}
                ),
                **(
                    {"seedanceDraftFinalResolution": data["seedanceDraftFinalResolution"]}
                    if "seedanceDraftFinalResolution" in data
                    else {}
                ),
                **(
                    {"referenceTaskType": data["referenceTaskType"]}
                    if data.get("referenceTaskType") is not None
                    else {}
                ),
                **(
                    {"priorityMode": str(data["priorityMode"]).lower()}
                    if "priorityMode" in data
                    else {}
                ),
            },
        )
        return self._cost(response)

    estimateVideoCost = estimate_video_cost

    async def estimate_audio_cost(
        self, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        data = normalize_params(params, **kwargs)
        path = [
            data["tokenType"],
            data["model"],
            data["duration"],
            data["steps"],
            data["numberOfMedia"],
        ]
        characters = data.get("characters")
        response = await self.client.socket.get(
            "/api/v1/job-audio/estimate/" + "/".join(quote(str(item), safe="") for item in path),
            {
                **({"activateVoice": "true"} if data.get("activateVoice") is True else {}),
                **(
                    {"characters": int(characters)}
                    if _is_safe_integer(characters) and characters > 0
                    else {}
                ),
                # Unpinned, the job renders on the connection's network, so
                # quote that one.
                "network": data.get("network") or self._current_network(),
                "billingMode": data.get("billingMode"),
                **(
                    {"includeMonthlyFairUse": "true"}
                    if data.get("includeMonthlyFairUse") is True
                    else {}
                ),
                **(
                    {"priorityMode": str(data["priorityMode"]).lower()}
                    if "priorityMode" in data
                    else {}
                ),
            },
        )
        return self._cost(response)

    estimateAudioCost = estimate_audio_cost

    async def quote_seed_audio_translation(
        self, reference_video_url: str, model_id: str = "seed-audio-1-5"
    ) -> dict[str, Any]:
        """Quote a translation against the server's saved copy of the source video."""
        return await self.quote_seed_audio(
            {"seedAudioOperation": "translate", "referenceVideoUrls": [reference_video_url]},
            model_id,
        )

    async def quote_seed_audio(
        self, inputs: dict[str, Any], model_id: str = "seed-audio-1-5"
    ) -> dict[str, Any]:
        """Reserve the requested maximum billed seconds for a scene, recast, or separation."""
        return await self.client.socket.post(
            "/api/v1/job-audio/quote",
            {
                **inputs,
                "model": model_id,
                "tokenType": "spark",
                "numberOfMedia": 1,
            },
            timeout=190.0,
        )

    quoteSeedAudioTranslation = quote_seed_audio_translation
    quoteSeedAudio = quote_seed_audio

    async def available_loras(
        self, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        data = normalize_params(params, **kwargs)
        if data.get("includePersonal"):
            catalog = await self.available_loras({**data, "includePersonal": False})
            personal = await self.personal_loras.catalog()
            model_id = data.get("modelId")
            return {
                **catalog,
                "loras": catalog["loras"]
                + [row for row in personal["loras"] if not model_id or model_id in row["modelIds"]],
                "models": sorted(
                    set(catalog["models"])
                    | {model for row in personal["loras"] for model in row["modelIds"]}
                ),
            }
        model_id = data.get("modelId")
        cache_key = model_id or ""
        cached = self._lora_catalog_cache.get(cache_key)
        if cached and not data.get("forceRefresh") and time.time() - cached[0] < 300:
            return dict(cached[1])
        response = await self.client.rest.get(
            "/v1/loras/comfy", {"modelId": model_id} if model_id else {}
        )
        payload = response.get("data", {}) if isinstance(response, dict) else {}
        all_loras = payload.get("loras") if isinstance(payload.get("loras"), list) else []
        scoped = (
            [item for item in all_loras if model_id in (item.get("modelIds") or [])]
            if model_id
            else all_loras
        )
        models = payload.get("models")
        if not isinstance(models, list):
            models = sorted(
                {
                    candidate
                    for item in all_loras
                    if isinstance(item, dict)
                    for candidate in item.get("modelIds") or []
                    if isinstance(candidate, str)
                }
            )
        catalog = {
            "lastUpdated": payload.get("lastUpdated"),
            "loras": scoped,
            "models": models,
            "constraints": payload.get("constraints") or dict(_DEFAULT_LORA_CONSTRAINTS),
        }
        self._lora_catalog_cache[cache_key] = (time.time(), catalog)
        return dict(catalog)

    availableLoras = available_loras

    async def get_lora(self, lora_id: str) -> dict[str, Any] | None:
        catalog = (
            await self.personal_loras.catalog()
            if lora_id.startswith("personal-")
            else await self.available_loras()
        )
        return next((item for item in catalog["loras"] if item.get("loraId") == lora_id), None)

    getLora = get_lora

    async def supports_loras(self, model_id: str) -> bool:
        return model_id in (await self.available_loras())["models"]

    supportsLoras = supports_loras

    async def lora_constraints(self) -> dict[str, Any]:
        return dict((await self.available_loras())["constraints"])

    loraConstraints = lora_constraints

    def _project(self, project_id: str) -> Project | None:
        return next((item for item in self._projects if item.id == project_id), None)

    def _handle_project_queue(self, data: Any) -> None:
        if not isinstance(data, dict) or not isinstance(data.get("jobID"), str):
            return
        self._unadmitted_requests.pop(data["jobID"], None)
        project = self._project(data["jobID"])
        if project is not None and not project.finished:
            project._set_queue_state(data, pay_as_you_go=data.get("payAsYouGo"))

    def _handle_job_state(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        self._unadmitted_requests.pop(data.get("jobID", ""), None)
        kind = data.get("type")
        if kind == "queued":
            seconds = data.get("estimatedStartSeconds")
            estimated = (
                seconds
                if isinstance(seconds, (int, float))
                and not isinstance(seconds, bool)
                and math.isfinite(seconds)
                and seconds >= 0
                else None
            )
            queue_status = (
                data.get("queueStatus")
                if data.get("queueStatus") in {"waiting", "no-workers"}
                else None
            )
            event = {
                "type": "queued",
                "projectId": data.get("jobID"),
                "queuePosition": data.get("queuePosition"),
            }
            if estimated is not None:
                event["estimatedStartSeconds"] = estimated
            if queue_status is not None:
                event["queueStatus"] = queue_status
            self.emit("project", event)
        elif kind == "jobCompleted":
            self.emit(
                "project",
                {"type": "completed", "projectId": data.get("jobID")},
            )
        elif kind in {"initiatingModel", "jobStarted"}:
            # LLM startup frames share this channel but have no render id.
            # ChatApi handles them; only media frames can emit a job event.
            if not isinstance(data.get("imgID"), str):
                return
            event = {
                "type": "initiating" if kind == "initiatingModel" else "started",
                "projectId": data.get("jobID"),
                "jobId": data.get("imgID"),
                "workerName": data.get("workerName"),
                "positivePrompt": data.get("positivePrompt"),
                "negativePrompt": data.get("negativePrompt"),
                "jobIndex": data.get("jobIndex"),
            }
            if kind == "initiatingModel":
                event["preparation"] = data.get("preparation")
            self.emit("job", event)

        project = self._project(data.get("jobID", ""))
        if not project:
            return
        if kind == "queued":
            # The server only reports a project as queued while none of its
            # renders is on a worker, so any runtime budget still running belongs
            # to a render that was taken off its worker -- a disconnect reclaim or
            # a personal-LoRA requeue, neither of which announces itself. Left
            # running, that deadline would expire during the queue wait and cancel
            # the project on the server before the render is ever picked back up.
            for job in project.jobs:
                if not job.finished:
                    job._stop_runtime_timeout()
            if "waitingReason" in data or "jobWaitingReasons" in data:
                project._set_queue_state(data)
            project._update(
                {
                    "status": "queued",
                    "queuePosition": data.get("queuePosition", -1),
                    "estimatedStartAt": (
                        _now() + timedelta(seconds=estimated) if estimated is not None else None
                    ),
                    "queueStatus": queue_status,
                }
            )
        elif kind == "jobCompleted":
            project._update({"status": "completed"})
            self._schedule_gc()
        elif kind in {"initiatingModel", "jobStarted"}:
            if project.estimated_start_at is not None or project.queue_status is not None:
                project._update({"estimatedStartAt": None, "queueStatus": None})
            job = self._reclaim_reassigned_job(
                project, data.get("imgID", ""), data.get("jobIndex")
            ) or project._add_job(
                {
                    "id": data.get("imgID"),
                    "projectId": project.id,
                    "status": "pending",
                    "step": 0,
                    "stepCount": project.params.get("steps", 0),
                }
            )
            job._update(
                {
                    "status": "initiating" if kind == "initiatingModel" else "processing",
                    "workerName": data.get("workerName"),
                    "positivePrompt": data.get("positivePrompt"),
                    "negativePrompt": data.get("negativePrompt"),
                    "jobIndex": data.get("jobIndex"),
                }
            )

    def _ensure_job(self, data: dict[str, Any]) -> tuple[Project | None, Job | None]:
        project = self._project(data.get("jobID", ""))
        if not project:
            return None, None
        job_id = data.get("imgID") or ""
        job = self._reclaim_reassigned_job(
            project, job_id, data.get("jobIndex")
        ) or project._add_job(
            {
                "id": job_id,
                "projectId": project.id,
                "status": "pending",
                "step": 0,
                "stepCount": project.params.get("steps", 0),
                "jobIndex": data.get("jobIndex"),
            }
        )
        project._clear_job_waiting_reason(job.id, job.job_index)
        return project, job

    def _reclaim_reassigned_job(
        self, project: Project, job_id: str, job_index: Any = None
    ) -> Job | None:
        """The job a frame belongs to: tracked under its id, or a moved render's.

        A render the server moved to another worker comes back under that
        worker's new id. It already has a job -- the one its abandoned attempt was
        tracked in -- so it reclaims that one instead of adding a second, which
        would leave the project with more jobs than it requested and an orphan
        whose runtime budget later cancels the project.
        """

        job = project.job(job_id)
        if job is not None:
            return job
        reassigned = self._find_reassigned_job(project, job_index)
        if reassigned is None:
            return None
        self._awaiting_reassignment.discard(reassigned)
        self._reset_job_for_new_attempt(reassigned)
        reassigned._update({"id": job_id})
        return reassigned

    def _handle_job_retry(self, data: Any) -> None:
        """The server gave up on this render's worker and put the SAME render
        back in the queue for another one, inside the same project.

        Handled entirely inside the SDK's own state and never emitted as a job
        event: surfaced as a job error it would fail a single-media project
        outright, which is exactly the render the server-side retry exists to
        save. The job goes back to waiting, and the next worker's first frame
        reclaims it by ``jobIndex`` (see ``_find_reassigned_job``).
        """

        if not isinstance(data, dict) or not data.get("jobID"):
            return
        self._unadmitted_requests.pop(data["jobID"], None)
        project = self._project(data["jobID"])
        if project is None or project.finished:
            return
        job_index = _job_index(data.get("jobIndex"))
        job = project.job(data["imgID"]) if data.get("imgID") else None
        if job is None and job_index is not None:
            job = next((item for item in project.jobs if item.job_index == job_index), None)
        if job is None or job.finished:
            return
        self._awaiting_reassignment.add(job)
        self._reset_job_for_new_attempt(job, status="pending", job_index=job_index)

    def _find_reassigned_job(self, project: Project, job_index: Any = None) -> Job | None:
        """The existing job a render that moved to another worker should come back to.

        A reassigned render keeps its place in the project but not its identity:
        the new worker mints a fresh ``imgID``, which is what the SDK reports as
        the job id. The server moves renders on several paths -- a worker that
        failed, one that disconnected and never reclaimed its render, a personal
        LoRA that went away -- and only the failure path announces itself with
        ``jobRetry``, so the match cannot rely on that frame alone.

        ``jobIndex`` is the render's stable position in the project and rides
        every ``initiating`` / ``started`` frame: an unfinished job already
        holding that index IS this render under the id its previous worker gave
        it. With no index on either side, the match falls back to a render
        explicitly announced as waiting, and only when it is the only one, so a
        frame can never take a sibling's job.
        """

        unfinished = [job for job in project.jobs if not job.finished]
        if not unfinished:
            return None
        index = _job_index(job_index)
        if index is not None:
            by_index = next((job for job in unfinished if job.job_index == index), None)
            if by_index is not None:
                return by_index
        waiting = [
            job
            for job in unfinished
            if job in self._awaiting_reassignment and job.job_index is None
        ]
        return waiting[0] if len(waiting) == 1 else None

    @staticmethod
    def _reset_job_for_new_attempt(
        job: Job, *, status: str | None = None, job_index: int | None = None
    ) -> None:
        """Put a job back to the start of a render.

        Every number the abandoned worker reported described work that no longer
        exists. ``step`` in particular only ever moves forward (progress frames
        take a running maximum), so leaving it would pin the new attempt to the
        old one's high-water mark.

        The runtime budget is stopped as well. It is deliberately never reset by
        progress -- the first processing transition is the hard start of ONE
        worker job -- but a reassigned render is a different worker job. Left
        running, the departed worker's deadline expires during the queue wait
        and ``_handle_job_runtime_timeout`` cancels the whole project on the
        server, retry included. The next processing transition arms a fresh
        deadline.
        """

        job._stop_runtime_timeout()
        job._project._clear_job_waiting_reason(job.id, job.job_index)
        delta: dict[str, Any] = {}
        if status:
            delta["status"] = status
        if job_index is not None:
            delta["jobIndex"] = job_index
        delta.update(
            {
                "step": 0,
                "workerName": None,
                "previewUrl": None,
                "externalProgress": None,
                "eta": None,
                "etaStartedAt": None,
                "etaSeconds": None,
                "etaRange": None,
                "waitingReason": None,
            }
        )
        job._update(delta)

    def _handle_job_progress(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        self._unadmitted_requests.pop(data.get("jobID", ""), None)
        event: dict[str, Any] = {
            "type": "progress",
            "projectId": data.get("jobID"),
            "jobId": data.get("imgID"),
        }
        for source, target in (
            ("step", "step"),
            ("stepCount", "stepCount"),
            ("progress", "progress"),
            ("etaSeconds", "etaSeconds"),
            ("etaMin", "etaMin"),
            ("etaMax", "etaMax"),
        ):
            value = data.get(source)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                event[target] = value
        self.emit("job", event)
        project, job = self._ensure_job(data)
        if not project or not job:
            return
        delta: dict[str, Any] = {"status": "processing"}
        if isinstance(data.get("step"), (int, float)):
            delta["step"] = max(job.step, data["step"])
        if isinstance(data.get("stepCount"), (int, float)):
            delta["stepCount"] = data["stepCount"]
        if isinstance(data.get("progress"), (int, float)) and not isinstance(
            data.get("progress"), bool
        ):
            delta["externalProgress"] = data["progress"]
        if (
            isinstance(data.get("etaMin"), (int, float))
            and not isinstance(data.get("etaMin"), bool)
            and isinstance(data.get("etaMax"), (int, float))
            and not isinstance(data.get("etaMax"), bool)
            and data["etaMax"] > 0
        ):
            delta["etaRange"] = {"min": data["etaMin"], "max": data["etaMax"]}
        job._update(delta)
        if project.status != "processing":
            project._update({"status": "processing"})
        if data.get("hasImage"):
            asyncio.create_task(self._load_preview(project, job))

    async def _load_preview(self, project: Project, job: Job) -> None:
        with contextlib.suppress(Exception):
            url = await self.download_url(job_id=project.id, image_id=job.id, type="preview")
            job._update({"previewUrl": url})
            self.emit(
                "job",
                {
                    "type": "preview",
                    "projectId": project.id,
                    "jobId": job.id,
                    "url": url,
                },
            )

    def _handle_job_eta(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        self._unadmitted_requests.pop(data.get("jobID", ""), None)
        self.emit(
            "job",
            {
                "type": "jobETA",
                "projectId": data.get("jobID"),
                "jobId": data.get("imgID") or "",
                "etaSeconds": data.get("etaSeconds"),
            },
        )
        project, job = self._ensure_job(data)
        if not project or not job:
            return
        now = _now()
        eta = now + timedelta(seconds=float(data.get("etaSeconds", 0)))
        delta: dict[str, Any] = {"eta": eta, "etaSeconds": data.get("etaSeconds")}
        if not isinstance(job._data.get("etaStartedAt"), datetime):
            delta["etaStartedAt"] = now
        job._update(delta)
        project._keep_alive()
        project._update({"eta": max((item.eta for item in project.jobs if item.eta), default=None)})

    def _handle_job_result(self, data: Any) -> None:
        if isinstance(data, dict):
            self._unadmitted_requests.pop(data.get("jobID", ""), None)
            project = self._project(data.get("jobID", ""))
            if project is not None:
                project._clear_job_waiting_reason(
                    data.get("imgID", ""), _job_index(data.get("jobIndex"))
                )
            self._track_task(self._apply_job_result(data, session_version=self._session_version))

    async def _apply_job_result(
        self, data: dict[str, Any], *, session_version: int | None = None
    ) -> None:
        session_version = self._session_version if session_version is None else session_version
        if session_version != self._session_version:
            return
        project = self._project(data.get("jobID", ""))
        _, job = self._ensure_job(data) if project is not None else (None, None)
        url = _raw_result_url(data)
        # Unchanged meaning: `isNSFW` says the server withheld the media. The label
        # for media that WAS delivered is `nsfwDetected`, deliberately kept out of
        # that flag so upgrading the SDK changes no existing app's behaviour.
        # Several apps disable the filter for their own utility renders
        # (transitions, thumbnails, restorations) and drop anything flagged;
        # folding the label in here would silently delete that output.
        nsfw = bool(data.get("triggeredNSFWFilter"))
        detected = data.get("nsfwDetected") is True
        sources = (
            list(data.get("nsfwSources") or []) if isinstance(data.get("nsfwSources"), list) else []
        )
        canceled = bool(data.get("userCanceled"))
        # Withheld media has nothing to mint. Labelled-but-delivered media does.
        withheld = nsfw and not detected
        is_ming_layer = project is not None and project.params.get("modelId") == MING_LAYER_MODEL_ID
        layer_set = None
        if (project is None or is_ming_layer) and not withheld and not canceled:
            raw = data.get("layerSet")
            if raw is None and isinstance(data.get("result"), dict):
                raw = data["result"].get("layerSet")
            layer_set = ming_layers.layer_set_from_result(raw)
        if not url and not withheld and not canceled:
            evidence = result_media_evidence(data)
            kind = (
                "image"
                if layer_set
                else self._result_media_kind(
                    model_id=project.params.get("modelId") if project is not None else None,
                    project_type=project.type if project is not None else None,
                    result=evidence,
                )
            )
            if kind is None:
                # A result for a project this client does not track (another
                # client's, or one recovery has not rebuilt yet) whose frame names
                # no kind. Reading it as an image sent every such video and audio
                # result to the image endpoint; the client that tracks the
                # project mints its own URL.
                _LOGGER.debug(
                    "No media kind for result %s/%s; not requesting a download URL",
                    data.get("jobID"),
                    data.get("imgID"),
                )
            else:
                with contextlib.suppress(Exception):
                    url = await self._mint_job_result_url(
                        project_id=data.get("jobID", ""),
                        job_id=data.get("imgID", ""),
                        kind=kind,
                        audio_content_type=(
                            _audio_content_type_for(project.params)
                            if project is not None
                            else (evidence or {}).get("contentType")
                        ),
                        image_content_type=(
                            _image_content_type_for(project.params) if project is not None else None
                        ),
                    )
        if session_version != self._session_version:
            return
        steps = data.get("performedStepCount")
        if not isinstance(steps, (int, float)):
            steps = (job.step_count or job.step) if job is not None else None
        seed: int | None = None
        with contextlib.suppress(KeyError, TypeError, ValueError):
            seed = int(data["lastSeed"])
        provenance = _job_provenance_from_result(data)
        layers = (
            None if is_ming_layer or layer_set else _image_layers_from_result(data.get("layers"))
        )
        export = _video_export_fields(data)
        if job is not None:
            delta: dict[str, Any] = {
                "status": "canceled" if canceled else "completed",
                "seed": seed if seed is not None else job.seed,
                "resultUrl": url,
                **export,
                "isNSFW": nsfw,
                "nsfwDetected": detected,
                "nsfwSources": sources,
                "userCanceled": canceled,
            }
            if provenance:
                delta["provenance"] = provenance
            if layer_set:
                delta["layerSet"] = layer_set
            if data.get("seedAudioArtifacts"):
                delta["seedAudioArtifacts"] = data["seedAudioArtifacts"]
            if layers:
                delta["layers"] = layers
            if isinstance(steps, (int, float)):
                delta["step"] = steps
            job._update(delta)
        event: dict[str, Any] = {
            "type": "completed",
            "projectId": data.get("jobID"),
            "jobId": data.get("imgID"),
            "resultUrl": url,
            **{
                field: export[field]
                for field in (*_VIDEO_EXPORT_FIELDS, *_SEEDANCE_DRAFT_FIELDS)
                if field in export
            },
            "isNSFW": nsfw,
            "nsfwDetected": detected,
            "nsfwSources": sources,
            "userCanceled": canceled,
        }
        if provenance:
            event["provenance"] = provenance
        if layer_set:
            event["layerSet"] = layer_set
        if data.get("seedAudioArtifacts"):
            event["seedAudioArtifacts"] = data["seedAudioArtifacts"]
        if layers:
            event["layers"] = layers
        if isinstance(steps, (int, float)):
            event["steps"] = steps
        if seed is not None:
            event["seed"] = seed
        self.emit("job", event)

    def _handle_job_error(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        symbolic = {
            "serverRestarting": 5001,
            "workerDisconnected": 5002,
            "jobTimedOut": 5003,
            "artistCanceled": 5004,
            "workerCancelled": 5005,
        }
        try:
            code = int(data.get("error"))
        except (TypeError, ValueError):
            code = None
        if not data.get("imgID") and code == MEDIA_ENCRYPTION_ERROR_CODES["UNSUPPORTED"]:
            # The cached model list said this model could encrypt; read it again.
            self._supported_models_at = 0.0
        if (
            not data.get("imgID")
            and code == _SERVER_RESTARTING_ERROR_CODE
            and self._resubmit_after_reconnect(data.get("jobID", ""), data.get("error_message"))
        ):
            return
        # A restart refusal that beats create()'s tracking still means "never
        # admitted": keep the request so create() can hand it to recovery.
        restart_while_submitting = (
            not data.get("imgID")
            and code == _SERVER_RESTARTING_ERROR_CODE
            and data.get("jobID", "") in self._submitting_refusals
        )
        project_id = data.get("jobID", "")
        if (
            not data.get("imgID")
            and (
                code == MODEL_CONSENT_REQUIRED_ERROR_CODE
                or (code == 4007 and data.get("consentVerificationUnavailable") is True)
            )
            and project_id in self._unadmitted_requests
            and self._project(project_id) is None
        ):
            self._submitting_refusals[project_id] = None
        if not restart_while_submitting:
            self._unadmitted_requests.pop(data.get("jobID", ""), None)
        if code is not None:
            error = {"code": code, "message": data.get("error_message")}
        else:
            original = str(data.get("error"))
            error = {
                "code": symbolic.get(original, 5000),
                "originalCode": original,
                "message": data.get("error_message"),
            }
        if data.get("vendorFailureCategory"):
            error["vendorFailureCategory"] = data["vendorFailureCategory"]
        if isinstance(data.get("vendorErrorCode"), str) and data["vendorErrorCode"]:
            error["vendorErrorCode"] = data["vendorErrorCode"]
        for key in ("subscriptionLimit", "requiredPlans", "feature", "limitation"):
            if data.get(key) is not None:
                error[key] = data[key]
        if isinstance(data.get("apiKeyLimit"), dict):
            error["apiKeyLimit"] = dict(data["apiKeyLimit"])
        # A model consent refusal (4103) names the agreement so apps can open it.
        consent = data.get("consentRequired")
        if isinstance(consent, dict) and isinstance(consent.get("key"), str):
            error["consentRequired"] = dict(consent)
        if not data.get("imgID"):
            self.emit(
                "project",
                {"type": "error", "projectId": data.get("jobID"), "error": error},
            )
        else:
            self.emit(
                "job",
                {
                    "type": "error",
                    "projectId": data.get("jobID"),
                    "jobId": data.get("imgID"),
                    "error": error,
                },
            )
        project_id = data.get("jobID", "")
        project = self._project(project_id)
        if not project:
            if not data.get("imgID") and project_id in self._submitting_refusals:
                self._submitting_refusals[project_id] = error
            return
        if not data.get("imgID"):
            project._update({"status": "failed", "error": error})
            return
        _, job = self._ensure_job(data)
        if not job or job.finished:
            return
        job._update({"status": "failed", "error": error})
        all_started = len(project.jobs) >= project.params.get("numberOfMedia", 1)
        if project.params.get("numberOfMedia", 1) == 1 or (
            all_started and all(item.status == "failed" for item in project.jobs)
        ):
            project._update({"status": "failed", "error": error})

    def _should_defer_project_timeouts(self, project_id: str | None = None) -> bool:
        """A transport gap is not a generation failure.

        The server keeps rendering while the socket is down. A project whose
        admission is being confirmed is checked by recovery, not the watchdog.
        """

        check = (
            self._admission_checks.get(project_id)
            if project_id is not None and project_id in self._unadmitted_requests
            else None
        )
        return self._transport_disconnected or (
            check is not None and asyncio.get_running_loop().time() < check["confirm_at"]
        )

    def _track_task(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    def _handle_transport_lost(self, _data: Any = None) -> None:
        # A dropped socket used to fail every in-flight project. It no longer
        # does: generation continues on the Supernet and the server hands the
        # project back on reconnect, so hold the projects alive and quiet until
        # then.
        self._transport_disconnected = True
        self._transport_generation += 1
        self._clear_authenticated_timer()
        for project in self._projects:
            if not project.finished:
                project._set_queue_state({}, pay_as_you_go=None)
                project._keep_alive()

    def _handle_disconnect(self, _data: Any) -> None:
        self._handle_transport_lost()
        self._set_available_models([])

    def _forget_submission(self, project_id: str) -> None:
        self._unadmitted_requests.pop(project_id, None)
        self._submitted_at.pop(project_id, None)
        self._resubmitted_at.pop(project_id, None)
        self._sent_on_generation.pop(project_id, None)
        self._submission_connections.pop(project_id, None)
        self._admission_checks.pop(project_id, None)

    def _resubmit_after_reconnect(self, project_id: str, message: Any) -> bool:
        """The socket refused this project because it was shutting down.

        It never ran and nothing was charged. Send the same request again once
        the client has reconnected, once per project. Returns ``False`` when the
        project cannot be resubmitted and the error should surface as usual.
        """

        session_version = self._session_version
        request = self._unadmitted_requests.get(project_id)
        project = self._project(project_id)
        if (
            request is None
            or project is None
            or project.finished
            or project_id in self._resubmitted_at
        ):
            return False
        # One resubmit per project: a second refusal surfaces as an error.
        del self._unadmitted_requests[project_id]
        self._awaiting_resubmit.add(project_id)
        project._keep_alive()
        _LOGGER.info(
            "Project %s reached the server while it was restarting; resubmitting after reconnect",
            project_id,
        )

        def fail(error: BaseException) -> None:
            if session_version != self._session_version:
                return
            self._awaiting_resubmit.discard(project_id)
            _LOGGER.warning(
                "Resubmitting project %s failed", project_id, exc_info=(type(error), error, None)
            )
            failure = {"code": _SERVER_RESTARTING_ERROR_CODE, "message": message}
            self.emit("project", {"type": "error", "projectId": project_id, "error": failure})
            if not project.finished:
                project._update({"status": "failed", "error": failure})

        async def resend() -> None:
            if session_version != self._session_version:
                return
            try:
                await self._send_job_request(project_id, request, recovery=True)
            except Exception as error:
                fail(error)
                return
            if session_version != self._session_version:
                return
            self._awaiting_resubmit.discard(project_id)
            if project.finished:
                return
            self._resubmitted_at[project_id] = time.time()
            project._keep_alive()
            self._schedule_recheck(float(self._recovery_tuning["recently_created_grace_seconds"]))

        # The refusal arrives just before the server closes this socket, so wait
        # for the next connection instead of writing into the closing one.
        def on_connected(_data: Any) -> None:
            remove_connected()
            timer.cancel()
            if project.finished:
                self._awaiting_resubmit.discard(project_id)
                return
            self._track_task(resend())

        def timed_out() -> None:
            remove_connected()
            fail(ConnectionError("No connection to resubmit on"))

        remove_connected = self.client.on("connected", on_connected)
        timer = asyncio.get_running_loop().call_later(
            _RESUBMIT_RECONNECT_TIMEOUT_SECONDS, timed_out
        )
        return True

    def _schedule_recheck(self, delay_seconds: float) -> None:
        """Reconcile again once projects that were too new (or still being
        resubmitted) at the last sync can be judged.

        Without this a project whose request died with the old socket is only
        caught by the slow staleness watchdog, minutes later.
        """

        loop = asyncio.get_running_loop()
        delay = max(0.0, delay_seconds) + _RECHECK_PADDING_SECONDS
        # An earlier recheck already covers this one: it schedules the next.
        if self._recheck_timer is not None and self._recheck_at <= loop.time() + delay:
            return
        if self._recheck_timer is not None:
            self._recheck_timer.cancel()
        self._recheck_at = loop.time() + delay

        def elapsed() -> None:
            self._recheck_timer = None

            async def run() -> None:
                try:
                    await self.sync("recheck")
                except Exception:
                    _LOGGER.warning("Project recheck sync failed", exc_info=True)

            self._track_task(run())

        self._recheck_timer = loop.call_later(delay, elapsed)

    def _last_submitted_at(self, project: Project) -> float:
        return max(
            self._submitted_at.get(project.id, project.started_at.timestamp()),
            self._resubmitted_at.get(project.id, 0.0),
        )

    def _handle_connect(self, _data: Any) -> None:
        self._transport_disconnected = False
        self._connected_at = time.time()
        for project in self._projects:
            if not project.finished:
                project._keep_alive()
        # The socket that authenticated receives `authenticated` right away; a
        # client sharing that socket only sees the replayed `connected`. If no
        # frame arrives shortly, pull the snapshot instead.
        self._clear_authenticated_timer()
        with contextlib.suppress(RuntimeError):
            self._authenticated_timer = asyncio.get_running_loop().call_later(
                float(self._recovery_tuning["authenticated_grace_seconds"]),
                self._authenticated_grace_elapsed,
            )

    def _clear_authenticated_timer(self) -> None:
        if self._authenticated_timer is not None:
            self._authenticated_timer.cancel()
            self._authenticated_timer = None

    def _authenticated_grace_elapsed(self) -> None:
        self._authenticated_timer = None

        async def run() -> None:
            try:
                await self.sync("connected")
            except Exception:
                _LOGGER.warning("Project sync after connect failed", exc_info=True)

        self._track_task(run())

    def _handle_socket_authenticated(self, data: Any) -> None:
        self._clear_authenticated_timer()
        if not isinstance(data, dict):
            data = {}
        client_type = data.get("clientType")
        if client_type and client_type != "artist":
            return
        snapshot = {
            "activeProjects": data.get("activeProjects")
            if isinstance(data.get("activeProjects"), list)
            else [],
            "unclaimedCompletedProjects": data.get("unclaimedCompletedProjects")
            if isinstance(data.get("unclaimedCompletedProjects"), list)
            else [],
        }
        requested_at = self._connected_at or time.time()
        queue_revisions = self._queue_revisions()

        async def run() -> None:
            try:
                await self._queue_sync(snapshot, "authenticated", requested_at, queue_revisions)
            except Exception:
                _LOGGER.error("Project recovery after authentication failed", exc_info=True)

        self._track_task(run())

    def _schedule_gc(self) -> None:
        async def collect() -> None:
            await asyncio.sleep(30)
            self._projects = [project for project in self._projects if not project.finished]

        asyncio.create_task(collect())
