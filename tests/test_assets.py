from __future__ import annotations

import asyncio
import base64
import hashlib
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from sogni_client import SogniClient
from sogni_client.assets import ReusableUploads
from sogni_client.auth import ApiKeyAuthManager
from sogni_client.chat import ChatToolsApi
from sogni_client.errors import ApiError, SogniError
from sogni_client.events import EventEmitter
from sogni_client.projects import (
    ProjectsApi,
    _custom_image_size_bounds,
    _saved_upload_binding,
    create_job_request_message,
)
from sogni_client.transport import RestClient
from tests.test_projects import FakeSocket

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
MP3 = b"ID3" + b"\0" * 16


class AssetsRest:
    """Scripted REST double for saved uploads (ReusableUploads contract)."""

    def __init__(self, *, enabled: bool = True, prepare: Any = None, put_status: int = 200) -> None:
        self.auth = EventEmitter()
        self.enabled = enabled
        self.prepare = prepare
        self.put_status = put_status
        self.calls: list[tuple[str, str, Any]] = []

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        self.calls.append(("GET", path, params))
        if path == "/v1/assets/capabilities":
            return {"status": "success", "data": {"enabled": self.enabled}}
        if path == "/v1/assets":
            return {"status": "success", "data": {"assets": [], "limits": {}}}
        if path in {"/v1/image/uploadUrl", "/v1/media/uploadUrl"}:
            return {"data": {"uploadUrl": f"https://upload.example{path}"}}
        raise AssertionError(f"Unexpected GET {path}")

    async def post(self, path: str, body: Any = None, **_: Any) -> Any:
        self.calls.append(("POST", path, body))
        if path == "/v1/assets/prepare":
            if isinstance(self.prepare, Exception):
                raise self.prepare
            prepared = self.prepare or {"id": "asset-1", "state": "ready"}
            return {"status": "success", "data": {"name": body["name"], **prepared}}
        if path.endswith("/finalize"):
            return {"status": "success", "data": {"id": "asset-1", "state": "ready"}}
        if path.endswith("/bind"):
            return {"status": "success", "data": {}}
        raise AssertionError(f"Unexpected POST {path}")

    async def put_signed(self, url: str, data: bytes, *, headers: dict[str, str]) -> int:
        self.calls.append(("PUT_SIGNED", url, headers))
        return self.put_status

    async def put_bytes(self, url: str, data: bytes, *, content_type: str | None = None) -> None:
        self.calls.append(("PUT", url, content_type))

    async def delete(self, path: str) -> Any:
        self.calls.append(("DELETE", path, None))
        return {}


def paths(rest: AssetsRest) -> list[str]:
    return [f"{method} {path}" for method, path, _ in rest.calls]


async def test_reused_saved_upload_binds_without_uploading_bytes_again() -> None:
    rest = AssetsRest(prepare={"id": "asset-1", "state": "ready", "reused": True})
    uploads = ReusableUploads(rest)
    binding = {"projectId": "project-1", "type": "startingImage"}

    assert await uploads.try_bind_file(PNG, "image/png", binding) is True
    prepare = next(body for method, path, body in rest.calls if path == "/v1/assets/prepare")
    assert prepare == {
        "sha256": hashlib.sha256(PNG).hexdigest(),
        "bytes": len(PNG),
        "contentType": "image/png",
        "name": "Saved upload",
    }
    assert ("POST", "/v1/assets/asset-1/bind", binding) in rest.calls
    assert not any(method.startswith("PUT") for method, _, _ in rest.calls)


async def test_new_saved_upload_puts_signed_bytes_then_finalizes_and_binds() -> None:
    headers = {"Content-Type": "image/png", "If-None-Match": "*", "x-amz-checksum-sha256": "abc"}
    rest = AssetsRest(
        prepare={
            "id": "asset-1",
            "state": "uploading",
            "uploadUrl": "https://s3.example/put",
            "uploadHeaders": headers,
        }
    )
    assert await ReusableUploads(rest).try_bind_file(
        PNG, "image/png", {"projectId": "p", "type": "cnImage"}
    )
    assert paths(rest) == [
        "GET /v1/assets/capabilities",
        "POST /v1/assets/prepare",
        "PUT_SIGNED https://s3.example/put",
        "POST /v1/assets/asset-1/finalize",
        "POST /v1/assets/asset-1/bind",
    ]
    assert rest.calls[2][2] == headers


async def test_write_once_conflict_is_verified_by_finalize_not_treated_as_failure() -> None:
    rest = AssetsRest(
        prepare={
            "id": "asset-1",
            "state": "uploading",
            "uploadUrl": "https://s3.example/put",
            "uploadHeaders": {"a": "b"},
        },
        put_status=412,
    )
    assert await ReusableUploads(rest).try_bind_file(
        PNG, "image/png", {"projectId": "p", "type": "cnImage"}
    )


@pytest.mark.parametrize("status", [400, 403, 404, 409, 410, 503])
async def test_unavailable_saved_storage_falls_back_before_any_transfer(status: int) -> None:
    rest = AssetsRest(prepare=ApiError(status, {"message": "unavailable"}))
    assert (
        await ReusableUploads(rest).try_bind_file(
            PNG, "image/png", {"projectId": "p", "type": "cnImage"}
        )
        is False
    )


async def test_quota_fallback_suppresses_repeated_automatic_prepare_until_reset() -> None:
    rest = AssetsRest(
        prepare=ApiError(
            409, {"message": "Your saved upload library is full. Remove an upload and try again."}
        )
    )
    uploads = ReusableUploads(rest)
    binding = {"projectId": "p", "type": "cnImage"}

    assert await uploads.try_bind_file(PNG, "image/png", binding) is False
    assert await uploads.try_bind_file(PNG, "image/png", binding) is False
    assert paths(rest).count("POST /v1/assets/prepare") == 1

    rest.auth.emit("updated", False)
    assert await uploads.try_bind_file(PNG, "image/png", binding) is False
    assert paths(rest).count("POST /v1/assets/prepare") == 2

    await uploads.remove("asset-1")
    assert await uploads.try_bind_file(PNG, "image/png", binding) is False
    assert paths(rest).count("POST /v1/assets/prepare") == 3


async def test_quota_fallback_stops_automatic_prepares_queued_behind_active_lanes() -> None:
    rest = AssetsRest(
        prepare=ApiError(
            409, {"message": "Your saved upload library is full. Remove an upload and try again."}
        )
    )
    uploads = ReusableUploads(rest)

    results = await asyncio.gather(
        *(
            uploads.try_bind_file(
                f"image-{index}".encode(),
                "image/png",
                {"projectId": f"p-{index}", "type": "cnImage"},
            )
            for index in range(8)
        )
    )

    assert results == [False] * 8
    assert paths(rest).count("POST /v1/assets/prepare") <= 2


async def test_transfer_failure_after_preparation_surfaces_instead_of_uploading_elsewhere() -> None:
    rest = AssetsRest(
        prepare={
            "id": "asset-1",
            "state": "uploading",
            "uploadUrl": "https://s3.example/put",
            "uploadHeaders": {"a": "b"},
        },
        put_status=500,
    )
    with pytest.raises(ApiError, match="Could not upload the selected file"):
        await ReusableUploads(rest).try_bind_file(
            PNG, "image/png", {"projectId": "p", "type": "cnImage"}
        )


async def test_disabled_unsupported_or_oversized_inputs_use_ordinary_uploads() -> None:
    disabled = AssetsRest(enabled=False)
    assert (
        await ReusableUploads(disabled).try_bind_file(
            PNG, "image/png", {"projectId": "p", "type": "cnImage"}
        )
        is False
    )
    other = AssetsRest()
    uploads = ReusableUploads(other)
    assert (
        await uploads.try_bind_file(b"GIF89a", "image/gif", {"projectId": "p", "type": "cnImage"})
        is False
    )
    assert (
        await uploads.try_bind_file(
            b"\0" * (100 * 1024 * 1024 + 1), "image/png", {"projectId": "p", "type": "cnImage"}
        )
        is False
    )
    assert other.calls == []
    with pytest.raises(ApiError, match="no larger than 100 MiB"):
        await uploads.upload(b"", "image/png")


async def test_capability_is_cached_and_cleared_when_the_account_changes() -> None:
    rest = AssetsRest(enabled=False)
    uploads = ReusableUploads(rest)
    for _ in range(3):
        await uploads.try_bind_file(PNG, "image/png", {"projectId": "p", "type": "cnImage"})
    assert paths(rest).count("GET /v1/assets/capabilities") == 1
    rest.auth.emit("updated", False)
    await uploads.try_bind_file(PNG, "image/png", {"projectId": "p", "type": "cnImage"})
    assert paths(rest).count("GET /v1/assets/capabilities") == 2


async def test_identical_concurrent_uploads_share_one_preparation() -> None:
    rest = AssetsRest()
    original = rest.post
    gate = asyncio.Event()

    async def slow_post(path: str, body: Any = None, **kwargs: Any) -> Any:
        if path == "/v1/assets/prepare":
            await gate.wait()
        return await original(path, body, **kwargs)

    rest.post = slow_post  # type: ignore[method-assign]
    uploads = ReusableUploads(rest)
    first = asyncio.ensure_future(uploads.upload(PNG, "image/png"))
    second = asyncio.ensure_future(uploads.upload(PNG, "image/png"))
    await asyncio.sleep(0)
    gate.set()
    assert (await first)["id"] == (await second)["id"] == "asset-1"
    assert paths(rest).count("POST /v1/assets/prepare") == 1


async def test_account_change_mid_upload_fails_instead_of_binding_to_the_new_account() -> None:
    rest = AssetsRest()
    uploads = ReusableUploads(rest)
    original = rest.post

    async def switch_accounts(path: str, body: Any = None, **kwargs: Any) -> Any:
        result = await original(path, body, **kwargs)
        if path == "/v1/assets/prepare":
            rest.auth.emit("updated", True)
        return result

    rest.post = switch_accounts  # type: ignore[method-assign]
    with pytest.raises(SogniError, match="The account changed"):
        await uploads.try_bind_file(PNG, "image/png", {"projectId": "p", "type": "cnImage"})
    assert not any(path.endswith("/bind") for _, path, _ in rest.calls)


async def test_same_file_bindings_share_preparation_and_leave_other_files_free() -> None:
    rest = AssetsRest()
    uploads = ReusableUploads(rest)
    original = rest.post
    entered = asyncio.Event()
    release = asyncio.Event()
    active = 0
    max_active = 0

    async def controlled_post(path: str, body: Any = None, **kwargs: Any) -> Any:
        nonlocal active, max_active
        if path == "/v1/assets/prepare":
            result = await original(path, body, **kwargs)
            result["data"]["id"] = body["name"]
            return result
        if path == "/v1/assets/same/bind":
            active += 1
            max_active = max(max_active, active)
            entered.set()
            try:
                await release.wait()
                return await original(path, body, **kwargs)
            finally:
                active -= 1
        return await original(path, body, **kwargs)

    rest.post = controlled_post  # type: ignore[method-assign]
    first = asyncio.create_task(
        uploads.try_bind_file(PNG, "image/png", {"projectId": "first"}, name="same")
    )
    await asyncio.wait_for(entered.wait(), 1)
    followers = [
        asyncio.create_task(
            uploads.try_bind_file(PNG, "image/png", {"projectId": str(i)}, name="same")
        )
        for i in range(5)
    ]
    try:
        # This transfer follows the duplicate files in the upload lanes. It must
        # complete even while every binding of the first file is still waiting.
        assert await asyncio.wait_for(
            uploads.try_bind_file(
                PNG + b"other", "image/png", {"projectId": "other"}, name="other"
            ),
            1,
        )
        assert paths(rest).count("POST /v1/assets/prepare") == 2
        assert not first.done()
    finally:
        release.set()
        results = await asyncio.gather(first, *followers)
    assert results == [True] * 6
    assert max_active == 1
    assert paths(rest).count("POST /v1/assets/same/bind") == 6


async def test_account_change_cancels_queued_bindings_before_the_next_request() -> None:
    rest = AssetsRest()
    uploads = ReusableUploads(rest)
    original = rest.post
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked_post(path: str, body: Any = None, **kwargs: Any) -> Any:
        result = await original(path, body, **kwargs)
        if path.endswith("/bind") and body["projectId"] == "first":
            entered.set()
            await release.wait()
        return result

    rest.post = blocked_post  # type: ignore[method-assign]
    first = asyncio.create_task(uploads.bind("asset-1", {"projectId": "first"}))
    await asyncio.wait_for(entered.wait(), 1)
    queued = asyncio.create_task(uploads.bind("asset-1", {"projectId": "queued"}))
    await asyncio.sleep(0)
    rest.auth.emit("updated", False)
    release.set()
    results = await asyncio.gather(first, queued, return_exceptions=True)
    assert all(isinstance(result, SogniError) for result in results)
    assert paths(rest).count("POST /v1/assets/asset-1/bind") == 1
    await uploads.bind("asset-1", {"projectId": "new-account"})
    assert paths(rest).count("POST /v1/assets/asset-1/bind") == 2


async def test_failed_binding_does_not_block_the_next_binding_of_that_file() -> None:
    rest = AssetsRest()
    uploads = ReusableUploads(rest)
    original = rest.post

    async def failing_post(path: str, body: Any = None, **kwargs: Any) -> Any:
        if path.endswith("/bind") and body["projectId"] == "first":
            await asyncio.sleep(0)
            raise ApiError(500, {"message": "Copy failed"})
        return await original(path, body, **kwargs)

    rest.post = failing_post  # type: ignore[method-assign]
    results = await asyncio.gather(
        uploads.bind("asset-1", {"projectId": "first"}),
        uploads.bind("asset-1", {"projectId": "next"}),
        return_exceptions=True,
    )
    assert isinstance(results[0], ApiError)
    assert results[1] is None
    assert paths(rest).count("POST /v1/assets/asset-1/bind") == 1


def test_media_slots_bind_in_the_typescript_client_wire_shape() -> None:
    assert _saved_upload_binding("p", "referenceAudio2") == {
        "projectId": "p",
        "type": "referenceAudio",
        "id": "referenceAudio2",
    }
    assert _saved_upload_binding("p", "referenceAudio10") == {
        "projectId": "p",
        "type": "referenceAudio",
        "id": "referenceAudio10",
    }
    assert _saved_upload_binding("p", "referenceVideo2") == {
        "projectId": "p",
        "type": "referenceVideo",
        "id": "referenceVideo2",
    }
    assert _saved_upload_binding("p", "referenceVideo10") == {
        "projectId": "p",
        "type": "referenceVideo",
        "id": "referenceVideo10",
    }
    assert _saved_upload_binding("p", "referenceVideo") == {
        "projectId": "p",
        "type": "referenceVideo",
    }
    assert _saved_upload_binding("p", "referenceSubtitle") == {
        "projectId": "p",
        "type": "referenceSubtitle",
    }
    assert _saved_upload_binding("p", "contextImage3") == {
        "projectId": "p",
        "type": "contextImage3",
    }


class FakeClient(EventEmitter):
    def __init__(self, rest: AssetsRest) -> None:
        super().__init__()
        self.rest = rest
        self.socket = FakeSocket()
        self.app_source = "pytest"


async def test_project_inputs_reuse_saved_uploads_instead_of_presigned_uploads() -> None:
    rest = AssetsRest(prepare={"id": "asset-1", "state": "ready"})
    api = ProjectsApi(FakeClient(rest))
    api.get_model_options = AsyncMock(
        return_value={
            "type": "video",
            "sampler": {"allowed": [], "default": None},
            "scheduler": {"allowed": [], "default": None},
        }
    )

    project = await api.create(
        type="video",
        model_id="ltx23-22b-fp8_i2v_distilled",
        positive_prompt="portrait speaking",
        number_of_media=1,
        duration=1,
        reference_image=PNG,
        reference_audio_identity=MP3,
    )

    binds = [body for method, path, body in rest.calls if path.endswith("/bind")]
    assert binds == [
        {"projectId": project.id, "type": "referenceImage"},
        {"projectId": project.id, "type": "referenceAudio"},
    ]
    assert not any(path.endswith("uploadUrl") for _, path, _ in rest.calls)
    keyframe = api.client.socket.sent[-1][1]["keyFrames"][0]
    assert keyframe["referenceImageContentType"] == "image/png"
    assert keyframe["referenceAudioContentType"] == "audio/mpeg"


def gpt_request(**params: Any) -> dict[str, Any]:
    options = {
        "type": "image",
        "sampler": {"allowed": [], "default": None},
        "scheduler": {"allowed": [], "default": None},
    }
    message = create_job_request_message(
        "project-1",
        {"type": "image", "positivePrompt": "a mug", "numberOfMedia": 1, **params},
        options,
    )
    return message["keyFrames"][0]


@pytest.mark.parametrize(
    "model_id", ["gpt-image-2", "gpt-image-2.5-sunburst", "gpt-image-2.5-flare"]
)
def test_gpt_image_models_share_reference_and_size_limits(model_id: str) -> None:
    assert _custom_image_size_bounds(model_id) == (256, 3840)
    with pytest.raises(ApiError, match="up to 16 non-empty references"):
        gpt_request(modelId=model_id, contextImages=[PNG] * 17)


def test_flux3_image_klein_takes_sizes_up_to_4096() -> None:
    assert _custom_image_size_bounds("flux3_image_klein_sd_int8_convrot") == (256, 4096)
    keyframe = gpt_request(modelId="flux3_image_klein_sd_int8_convrot", width=4096, height=4096)
    assert (keyframe["width"], keyframe["height"]) == (4096, 4096)
    with pytest.raises(ValueError, match="Width"):
        gpt_request(modelId="flux3_image_klein_sd_int8_convrot", width=4112, height=1024)


@pytest.mark.parametrize(
    "model_id", ["moss_image_sft_int8_convrot", "moss_image_sft_dmd8_int8_convrot"]
)
def test_moss_image_uses_comfy_sampler_and_refuses_reference_assets(model_id: str) -> None:
    assert _custom_image_size_bounds(model_id) == (512, 2048)
    frame = create_job_request_message(
        "moss-wire",
        {
            "type": "image",
            "modelId": model_id,
            "positivePrompt": "山海",
            "width": 1024,
            "height": 1024,
            "sampler": "euler",
            "scheduler": "sgm_uniform",
        },
        {
            "type": "image",
            "sampler": {"allowed": ["euler"], "default": "euler"},
            "scheduler": {"allowed": ["sgm_uniform"], "default": "sgm_uniform"},
        },
    )["keyFrames"][0]
    assert frame["comfySampler"] == "euler"
    assert frame["comfyScheduler"] == "sgm_uniform"
    for assets in ({"startingImage": PNG}, {"contextImages": [PNG]}):
        with pytest.raises(ApiError, match="does not accept guide or reference images"):
            gpt_request(modelId=model_id, **assets)


def test_moss_rope_scales_are_optional_and_match_js_wire_fields() -> None:
    model = "moss_image_sft_int8_convrot"
    base = {"modelId": model, "type": "image", "positivePrompt": "portrait"}
    frame = create_job_request_message(
        "scaled", {**base, "mossRopeScaleX": 0.5, "mossRopeScaleY": 0}, {"type": "image"}
    )["keyFrames"][0]
    assert frame["mossRopeScaleX"] == 0.5
    assert frame["mossRopeScaleY"] == 0
    neutral = create_job_request_message(
        "neutral", {**base, "mossRopeScaleX": 1}, {"type": "image"}
    )["keyFrames"][0]
    assert "mossRopeScaleX" not in neutral
    for value in (-1, 101, float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(ApiError, match="must be a finite number between 0 and 100"):
            create_job_request_message(
                "invalid", {**base, "mossRopeScaleX": value}, {"type": "image"}
            )


def test_gpt_image_quality_background_and_compression_follow_the_model() -> None:
    with pytest.raises(ApiError, match=r"auto\. Choose low, medium or high, xhigh or max\."):
        gpt_request(modelId="gpt-image-2.5-flare", gptImageQuality="auto")
    with pytest.raises(ApiError, match=r"auto\. Choose low, medium or high\.$"):
        gpt_request(modelId="gpt-image-2", gptImageQuality="auto")
    with pytest.raises(ApiError, match="Unsupported quality for gpt-image-2: xhigh"):
        gpt_request(modelId="gpt-image-2", gptImageQuality="xhigh")
    assert (
        gpt_request(modelId="gpt-image-2.5-sunburst", gptImageQuality="max")["gptImageQuality"]
        == "max"
    )
    with pytest.raises(ApiError, match="Unsupported background for gpt-image-2: transparent"):
        gpt_request(modelId="gpt-image-2", gptImageBackground="transparent")
    with pytest.raises(ApiError, match="requires PNG or WebP"):
        gpt_request(
            modelId="gpt-image-2.5-flare", gptImageBackground="transparent", outputFormat="jpg"
        )
    with pytest.raises(ApiError, match="requires JPEG or WebP"):
        gpt_request(modelId="gpt-image-2.5-flare", gptImageOutputCompression=80, outputFormat="png")
    with pytest.raises(ApiError, match="integer from 0 to 100"):
        gpt_request(
            modelId="gpt-image-2.5-flare", gptImageOutputCompression=101, outputFormat="jpg"
        )
    keyframe = gpt_request(
        modelId="gpt-image-2.5-flare", gptImageOutputCompression=80, outputFormat="webp"
    )
    assert keyframe["gptImageOutputCompression"] == 80


def test_gpt_image_masks_need_a_gpt_model_and_a_first_reference() -> None:
    with pytest.raises(ApiError, match="GPT Image masks require a GPT Image model"):
        gpt_request(modelId="flux1-schnell-fp8", gptImageMaskUrl="https://example.test/mask.png")
    with pytest.raises(ApiError, match="mask requires a mask URL and a first reference image"):
        gpt_request(modelId="gpt-image-2.5-flare", gptImageMaskUrl="https://example.test/mask.png")
    with pytest.raises(ApiError, match="Provide one GPT Image mask"):
        gpt_request(
            modelId="gpt-image-2.5-flare",
            contextImages=[PNG],
            gptImageMask=PNG,
            gptImageMaskUrl="https://x/m.png",
        )
    keyframe = gpt_request(modelId="gpt-image-2.5-flare", contextImages=[PNG], gptImageMask=PNG)
    assert keyframe["hasReferenceMask"] is True
    assert keyframe["referenceMaskContentType"] == "image/png"


async def test_gpt_image_mask_data_uri_uploads_in_the_reference_mask_slot() -> None:
    rest = AssetsRest(enabled=False)
    api = ProjectsApi(FakeClient(rest))
    api.get_model_options = AsyncMock(
        return_value={
            "type": "image",
            "sampler": {"allowed": [], "default": None},
            "scheduler": {"allowed": [], "default": None},
        }
    )
    await api.create(
        type="image",
        model_id="gpt-image-2.5-flare",
        positive_prompt="edit the cup",
        number_of_media=1,
        context_images=[PNG],
        gpt_image_mask_url="data:image/png;base64," + base64.b64encode(PNG).decode(),
    )
    uploads = [
        params["type"] for method, path, params in rest.calls if path == "/v1/image/uploadUrl"
    ]
    assert uploads == ["contextImage1", "referenceMask"]
    keyframe = api.client.socket.sent[-1][1]["keyFrames"][0]
    assert keyframe["hasReferenceMask"] is True
    assert "gptImageMaskUrl" not in keyframe


def test_chat_selectors_route_gpt_image_25_names() -> None:
    selectors = ChatToolsApi._IMAGE_SELECTORS
    assert selectors["gpt-image-2.5"] == selectors["flare"] == "gpt-image-2.5-flare"
    assert selectors["sunburst"] == "gpt-image-2.5-sunburst"
    assert ChatToolsApi._EDIT_SELECTORS["gpt-image-2.5-sunburst"] == "gpt-image-2.5-sunburst"


async def test_duplicate_stalled_uploads_do_not_wedge_global_upload_lanes() -> None:
    rest = AssetsRest(enabled=True)
    stalled_started = asyncio.Event()
    release_stalled = asyncio.Event()
    stalled_released = False
    stalled_puts = 0
    stalled_sha: str | None = None
    bindings: list[tuple[str, Any]] = []

    async def scripted_post(path: str, body: Any = None, **_: Any) -> Any:
        nonlocal stalled_sha
        rest.calls.append(("POST", path, body))
        if path == "/v1/assets/prepare":
            if stalled_sha is None:
                stalled_sha = body["sha256"]
            is_stalled = body["sha256"] == stalled_sha
            return {
                "status": "success",
                "data": {
                    "id": "stalled-asset" if is_stalled else f"other-{body['sha256'][:8]}",
                    "state": "uploading",
                    "reused": False,
                    "uploadUrl": (
                        "https://uploads.example.test/stalled"
                        if is_stalled
                        else "https://uploads.example.test/fast"
                    ),
                    "uploadHeaders": {"Content-Type": "image/png", "If-None-Match": "*"},
                },
            }
        if path.endswith("/finalize"):
            asset_id = path.split("/")[3]
            return {"status": "success", "data": {"id": asset_id, "state": "ready"}}
        if path.endswith("/bind"):
            bindings.append((path, body))
            return {"status": "success", "data": {}}
        raise AssertionError(f"Unexpected POST {path}")

    async def scripted_put_signed(url: str, data: bytes, *, headers: dict[str, str]) -> int:
        nonlocal stalled_puts
        rest.calls.append(("PUT_SIGNED", url, headers))
        if url == "https://uploads.example.test/stalled":
            stalled_puts += 1
            stalled_started.set()
            await release_stalled.wait()
        return 200

    rest.post = scripted_post  # type: ignore[method-assign]
    rest.put_signed = scripted_put_signed  # type: ignore[method-assign]
    uploads = ReusableUploads(rest)

    stalled_file = PNG + b"stalled-frame"
    first_stalled = asyncio.create_task(
        uploads.try_bind_file(
            stalled_file, "image/png", {"projectId": "stalled-1", "type": "referenceImage"}
        )
    )
    await asyncio.wait_for(stalled_started.wait(), 1)
    duplicate_stalled = [
        asyncio.create_task(
            uploads.try_bind_file(
                stalled_file,
                "image/png",
                {"projectId": f"stalled-{index + 2}", "type": "referenceImage"},
            )
        )
        for index in range(5)
    ]
    await asyncio.sleep(0)

    # Multiple unrelated files must finish while the stalled file and its 5 duplicates are in flight.
    for index in range(4):
        ok = await asyncio.wait_for(
            uploads.try_bind_file(
                PNG + f"unrelated-{index}".encode(),
                "image/png",
                {"projectId": f"unrelated-{index}", "type": "referenceImage"},
            ),
            1,
        )
        assert ok is True

    assert stalled_released is False
    assert not first_stalled.done()
    stalled_released = True
    release_stalled.set()
    results = await asyncio.wait_for(asyncio.gather(first_stalled, *duplicate_stalled), 1)
    assert results == [True] * 6
    assert stalled_puts == 1
    assert len(bindings) == 10


async def test_saved_uploads_opt_out_on_client_and_per_project_overrides() -> None:
    rest = AssetsRest(enabled=True, prepare={"id": "asset-1", "state": "ready"})
    api = ProjectsApi(FakeClient(rest), saved_uploads=False)
    api.get_model_options = AsyncMock(
        return_value={
            "type": "video",
            "sampler": {"allowed": [], "default": None},
            "scheduler": {"allowed": [], "default": None},
        }
    )

    project = await api.create(
        type="video",
        model_id="ltx23-22b-fp8_i2v_distilled",
        positive_prompt="plain upload",
        number_of_media=1,
        duration=1,
        reference_image=PNG,
        reference_audio_identity=MP3,
    )
    assert project.id
    assert not any(path.startswith("/v1/assets") for _, path, _ in rest.calls)
    assert ("GET", "/v1/image/uploadUrl") in [(m, p) for m, p, _ in rest.calls]
    assert ("GET", "/v1/media/uploadUrl") in [(m, p) for m, p, _ in rest.calls]
    sent_payload = api.client.socket.sent[-1][1]
    assert "savedUploads" not in sent_payload
    assert "saved_uploads" not in sent_payload

    # Explicit library API still works when automatic saved uploads are disabled.
    listing = await api.assets.list()
    assert listing == {"assets": [], "limits": {}}

    # Per-project saved_uploads=True re-enables saved uploads on an opted-out client.
    rest.calls.clear()
    await api.create(
        type="video",
        model_id="ltx23-22b-fp8_i2v_distilled",
        positive_prompt="opt back in",
        number_of_media=1,
        duration=1,
        reference_image=PNG,
        saved_uploads=True,
    )
    assert any(path.endswith("/bind") for _, path, _ in rest.calls)
    assert not any(path.endswith("uploadUrl") for _, path, _ in rest.calls)
    assert "savedUploads" not in api.client.socket.sent[-1][1]


async def test_saved_uploads_per_project_opt_out_and_concurrent_mixed_overrides() -> None:
    rest = AssetsRest(enabled=True, prepare={"id": "asset-1", "state": "ready"})
    api = ProjectsApi(FakeClient(rest))
    api.get_model_options = AsyncMock(
        return_value={
            "type": "image",
            "sampler": {"allowed": [], "default": None},
            "scheduler": {"allowed": [], "default": None},
        }
    )

    # Per-project opt-out via both snake_case and camelCase keys.
    for key in ("saved_uploads", "savedUploads"):
        rest.calls.clear()
        await api.create(
            {
                "type": "image",
                "modelId": "flux1-schnell-fp8",
                "positivePrompt": "skip saved uploads",
                "numberOfMedia": 1,
                "startingImage": PNG,
                key: False,
            }
        )
        assert not any(path.startswith("/v1/assets") for _, path, _ in rest.calls)
        assert any(path == "/v1/image/uploadUrl" for _, path, _ in rest.calls)
        assert "savedUploads" not in api.client.socket.sent[-1][1]

    # Concurrent mixed overrides on one client stay isolated.
    rest.calls.clear()
    opt_out, opt_in = await asyncio.gather(
        api.create(
            type="image",
            model_id="flux1-schnell-fp8",
            positive_prompt="direct",
            number_of_media=1,
            starting_image=PNG,
            saved_uploads=False,
        ),
        api.create(
            type="image",
            model_id="flux1-schnell-fp8",
            positive_prompt="saved",
            number_of_media=1,
            starting_image=PNG,
            saved_uploads=True,
        ),
    )
    direct_ids = [
        params["jobId"] for _, path, params in rest.calls if path == "/v1/image/uploadUrl"
    ]
    bound_ids = [body["projectId"] for _, path, body in rest.calls if path.endswith("/bind")]
    assert direct_ids == [opt_out.id]
    assert bound_ids == [opt_in.id]


async def test_job_enhance_propagates_project_saved_uploads_opt_out() -> None:
    rest = AssetsRest(enabled=True, prepare={"id": "asset-1", "state": "ready"})
    api = ProjectsApi(FakeClient(rest))
    api.get_model_options = AsyncMock(
        return_value={
            "type": "image",
            "sampler": {"allowed": [], "default": None},
            "scheduler": {"allowed": [], "default": None},
        }
    )
    project = await api.create(
        type="image",
        model_id="flux1-schnell-fp8",
        positive_prompt="base image",
        number_of_media=1,
        starting_image=PNG,
        saved_uploads=False,
    )
    job = project._add_job({"id": "job-1", "projectId": project.id, "status": "completed"})
    job._update({"status": "completed", "resultUrl": "https://result.example/out.png"})
    job.get_result_data = AsyncMock(return_value=PNG)  # type: ignore[method-assign]

    captured: list[dict[str, Any]] = []
    original_create = api.create

    async def capture_create(params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        captured.append(dict(params or {}, **kwargs))
        enhanced = await original_create(params, **kwargs)
        enhanced.wait_for_completion = AsyncMock(return_value=["https://result.example/enh.png"])  # type: ignore[method-assign]
        return enhanced

    api.create = capture_create  # type: ignore[method-assign]
    rest.calls.clear()
    await job.enhance("light")
    assert captured[-1]["savedUploads"] is False
    assert not any(path.startswith("/v1/assets") for _, path, _ in rest.calls)
    assert any(path == "/v1/image/uploadUrl" for _, path, _ in rest.calls)

    rest.calls.clear()
    await job.enhance("light", saved_uploads=True)
    assert captured[-1]["savedUploads"] is True
    assert any(path.endswith("/bind") for _, path, _ in rest.calls)


async def test_client_create_wires_and_validates_saved_uploads() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "success", "data": {}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client_snake = await SogniClient.create(
            disable_socket=True, saved_uploads=False, http_client=http
        )
        assert client_snake.projects._saved_uploads is False
        await client_snake.aclose()

        client_camel = await SogniClient.create(
            {"disableSocket": True, "savedUploads": False}, http_client=http
        )
        assert client_camel.projects._saved_uploads is False
        await client_camel.aclose()

        # Explicit saved_uploads kwarg must override config mapping (both snake & camel keys).
        client_override = await SogniClient.create(
            {"disableSocket": True, "savedUploads": True},
            saved_uploads=False,
            http_client=http,
        )
        assert client_override.projects._saved_uploads is False
        await client_override.aclose()

        client_override_true = await SogniClient.create(
            {"disableSocket": True, "savedUploads": False},
            saved_uploads=True,
            http_client=http,
        )
        assert client_override_true.projects._saved_uploads is True
        await client_override_true.aclose()

        client_default = await SogniClient.create(disable_socket=True, http_client=http)
        assert client_default.projects._saved_uploads is True
        await client_default.aclose()

        with pytest.raises(ValueError, match="saved_uploads must be a boolean"):
            await SogniClient.create(
                disable_socket=True,
                saved_uploads="false",
                http_client=http,  # type: ignore[arg-type]
            )

    rest = AssetsRest(enabled=True)
    with pytest.raises(ValueError, match="saved_uploads must be a boolean"):
        ProjectsApi(FakeClient(rest), saved_uploads="false")  # type: ignore[arg-type]
    api = ProjectsApi(FakeClient(rest))
    with pytest.raises(ValueError, match="saved_uploads must be a boolean"):
        await api.create(
            type="image",
            model_id="flux1-schnell-fp8",
            positive_prompt="bad flag",
            number_of_media=1,
            saved_uploads="false",
        )


async def test_put_bytes_and_put_signed_omit_client_credentials_cookies_and_redirects() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"Location": "https://attacker.example/steal"})
        return httpx.Response(200)

    auth = ApiKeyAuthManager()
    await auth.authenticate("example-key")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        headers={
            "Authorization": "Bearer secret-token",
            "Cookie": "header-cookie=secret",
            "api-key": "secret-api-key",
        },
        cookies={"jar-cookie": "secret-jar"},
        auth=httpx.BasicAuth("user", "pass"),
        follow_redirects=True,
    ) as http:
        rest = RestClient("https://api.example", auth, http_client=http)

        await rest.put_bytes("https://upload.example/direct", PNG, content_type="image/png")
        status = await rest.put_signed(
            "https://upload.example/saved",
            PNG,
            headers={"Content-Type": "image/png", "If-None-Match": "*"},
        )
        assert status == 200

        with pytest.raises(ApiError) as exc_info:
            await rest.put_bytes("https://upload.example/redirect", PNG, content_type="image/png")
        assert exc_info.value.status == 302
        assert (
            await rest.put_signed(
                "https://upload.example/redirect",
                PNG,
                headers={"Content-Type": "image/png"},
            )
            == 302
        )

    assert [str(req.url) for req in seen] == [
        "https://upload.example/direct",
        "https://upload.example/saved",
        "https://upload.example/redirect",
        "https://upload.example/redirect",
    ]
    for req in seen:
        lower_headers = {k.lower() for k in req.headers}
        assert "authorization" not in lower_headers
        assert "cookie" not in lower_headers
        assert "api-key" not in lower_headers


async def test_saved_uploads_opt_out_still_encrypts_direct_uploads() -> None:
    uploaded_bodies: list[bytes] = []

    class RecordingRest(AssetsRest):
        async def put_bytes(
            self, url: str, data: bytes, *, content_type: str | None = None
        ) -> None:
            uploaded_bodies.append(data)
            await super().put_bytes(url, data, content_type=content_type)

    class FakeProjectEncryption:
        async def encrypt(self, body: bytes, content_type: str) -> bytes:
            return b"ENCRYPTED:" + body

        def wire(self) -> dict[str, Any]:
            return {"version": 1, "mode": "test"}

    class FakeMediaEncryption:
        _opted_in = True

        async def _create_project_encryption(self) -> FakeProjectEncryption:
            return FakeProjectEncryption()

    rest = RecordingRest(enabled=True, prepare={"id": "asset-1", "state": "ready"})
    api = ProjectsApi(
        FakeClient(rest),
        media_encryption=FakeMediaEncryption(),  # type: ignore[arg-type]
        saved_uploads=False,
    )
    api.get_supported_models = AsyncMock(
        return_value=[{"id": "flux1-schnell-fp8", "supportsMediaEncryption": True}]
    )
    api.get_model_options = AsyncMock(
        return_value={
            "type": "image",
            "sampler": {"allowed": [], "default": None},
            "scheduler": {"allowed": [], "default": None},
        }
    )

    await api.create(
        type="image",
        model_id="flux1-schnell-fp8",
        network="fast",
        positive_prompt="encrypted direct upload",
        number_of_media=1,
        starting_image=PNG,
        media_encryption=True,
    )
    assert not any(path.startswith("/v1/assets") for _, path, _ in rest.calls)
    assert uploaded_bodies == [b"ENCRYPTED:" + PNG]
    sent_payload = api.client.socket.sent[-1][1]
    assert sent_payload["mediaEncryption"] == {"version": 1, "mode": "test"}


async def test_cancelled_caller_and_failed_shielded_upload_release_lanes_cleanly() -> None:
    rest = AssetsRest(enabled=True)
    started = asyncio.Event()
    fail_now = asyncio.Event()

    async def failing_prepare(path: str, body: Any = None, **_: Any) -> Any:
        rest.calls.append(("POST", path, body))
        if path == "/v1/assets/prepare":
            if body["sha256"] == hashlib.sha256(PNG + b"cancel-me").hexdigest():
                started.set()
                await fail_now.wait()
                raise ApiError(500, {"message": "Upstream storage error"})
            return {"status": "success", "data": {"id": "ok-asset", "state": "ready"}}
        if path.endswith("/bind"):
            return {"status": "success", "data": {}}
        raise AssertionError(f"Unexpected POST {path}")

    rest.post = failing_prepare  # type: ignore[method-assign]
    uploads = ReusableUploads(rest)

    task = asyncio.create_task(
        uploads.try_bind_file(
            PNG + b"cancel-me", "image/png", {"projectId": "p-cancel", "type": "referenceImage"}
        )
    )
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Let the shielded background transfer fail after the caller cancelled.
    fail_now.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    # Both global upload lanes must be released and usable afterwards.
    ok1, ok2 = await asyncio.wait_for(
        asyncio.gather(
            uploads.try_bind_file(
                PNG + b"after-1", "image/png", {"projectId": "p-1", "type": "referenceImage"}
            ),
            uploads.try_bind_file(
                PNG + b"after-2", "image/png", {"projectId": "p-2", "type": "referenceImage"}
            ),
        ),
        1,
    )
    assert (ok1, ok2) == (True, True)


async def test_stale_session_quota_409_does_not_block_new_session_automatic_saves() -> None:
    rest = AssetsRest(enabled=True)
    entered = asyncio.Event()
    release_409 = asyncio.Event()

    async def scripted_post(path: str, body: Any = None, **_: Any) -> Any:
        rest.calls.append(("POST", path, body))
        if path == "/v1/assets/prepare":
            if not entered.is_set():
                entered.set()
                await release_409.wait()
                raise ApiError(409, {"message": "Your saved upload library is full."})
            return {"status": "success", "data": {"id": "new-session-asset", "state": "ready"}}
        if path.endswith("/bind"):
            return {"status": "success", "data": {}}
        raise AssertionError(f"Unexpected POST {path}")

    rest.post = scripted_post  # type: ignore[method-assign]
    uploads = ReusableUploads(rest)

    old_task = asyncio.create_task(
        uploads.try_bind_file(
            PNG + b"old-acct", "image/png", {"projectId": "old-p", "type": "referenceImage"}
        )
    )
    await asyncio.wait_for(entered.wait(), 1)
    # Switch accounts before the old session's 409 quota error arrives.
    rest.auth.emit("updated", True)
    release_409.set()
    # Old task returns False (or rejects on session change) without poisoning the new session.
    assert await old_task is False
    assert uploads._automatic_save_blocked_until == 0.0
    ok = await asyncio.wait_for(
        uploads.try_bind_file(
            PNG + b"new-acct", "image/png", {"projectId": "new-p", "type": "referenceImage"}
        ),
        1,
    )
    assert ok is True
