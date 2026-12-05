"""Regression tests for Ming Image 0.2 Design, Kandinsky ImageSR 2.0, MOSS Steppe 2x, and vendor scrub."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import sogni_client
from sogni_client import (
    KANDINSKY_IMAGESR2_DEFAULT_VARIANT,
    KANDINSKY_IMAGESR2_MAX_TILES,
    KANDINSKY_IMAGESR2_MODEL_ID,
    KANDINSKY_IMAGESR2_VARIANTS,
    MING_IMAGE_DESIGN_MODEL_ID,
    MING_IMAGE_DESIGN_RECIPE,
    MOSS_IMAGE_STEPPE_2X_MODEL_ID,
    ApiError,
    ChatToolsApi,
    Job,
    Project,
    ProjectsApi,
    create_job_request_message,
    is_moss_image_model,
    kandinsky_tile_count,
    project_params_from_recovered_project,
    requires_starting_image,
)


def _image_options() -> dict:
    return {
        "type": "image",
        "sampler": {"allowed": ["euler", "dpmpp_2m"], "default": "euler"},
        "scheduler": {"allowed": ["simple", "sgm_uniform"], "default": "simple"},
    }


class _FakeSocket:
    def __init__(self) -> None:
        self.get = AsyncMock(
            return_value={
                "quote": {
                    "project": {
                        "costInToken": 1.0,
                        "costInUSD": 0.01,
                        "costInSpark": 1.0,
                        "costInSogni": 0.1,
                    }
                }
            }
        )

    def on(self, *_args: object, **_kwargs: object) -> None:
        return None


class _FakeClient:
    def __init__(self) -> None:
        self.socket = _FakeSocket()

    def on(self, *_args: object, **_kwargs: object) -> None:
        return None


def test_ming_image_design_fixed_recipe_and_transparency() -> None:
    msg = create_job_request_message(
        "ming-1",
        {
            "type": "image",
            "modelId": MING_IMAGE_DESIGN_MODEL_ID,
            "positivePrompt": "Minimalist geometric poster with bold Swiss typography",
            "width": 1024,
            "height": 1024,
            "transparentBackground": True,
        },
        _image_options(),
    )
    frame = msg["keyFrames"][0]
    assert frame["steps"] == MING_IMAGE_DESIGN_RECIPE["steps"] == 12
    assert frame["guidanceScale"] == MING_IMAGE_DESIGN_RECIPE["guidance"] == 1
    assert frame["comfySampler"] == "euler"
    assert frame["comfyScheduler"] == "simple"
    assert "negativePrompt" not in frame
    assert msg["transparentBackground"] is True

    # Single-image opaque edit succeeds and sets hasContextImage1 without transparentBackground.
    edit_msg = create_job_request_message(
        "ming-edit",
        {
            "type": "image",
            "modelId": MING_IMAGE_DESIGN_MODEL_ID,
            "positivePrompt": "Update the poster title to CAFÉ",
            "width": 1024,
            "height": 1024,
            "contextImages": [b"png"],
        },
        _image_options(),
    )
    edit_frame = edit_msg["keyFrames"][0]
    assert edit_frame["hasContextImage1"] is True
    assert edit_frame["hasContextImage2"] is False
    assert edit_frame["steps"] == 12
    assert edit_frame["guidanceScale"] == 1
    assert "transparentBackground" not in edit_msg


@pytest.mark.parametrize(
    ("bad_params", "match"),
    [
        ({"startingImage": b"png"}, "startingImage or controlNet"),
        ({"controlNet": {"name": "canny"}}, "startingImage or controlNet"),
        ({"contextImages": [b"png", b"png2"]}, "at most 1 non-empty context image"),
        ({"contextImages": [None]}, "at most 1 non-empty context image"),
        (
            {"contextImages": [b"png"], "transparentBackground": True},
            "Ming Image 0.2 Design edits are opaque; transparent background is text to image only",
        ),
        ({"negativePrompt": "blurry"}, "negative prompts or LoRAs"),
        ({"loras": ["style"]}, "negative prompts or LoRAs"),
        ({"steps": 20}, "exactly 12 steps"),
        ({"guidance": 4}, "fixed guidance of 1"),
        ({"sampler": "dpmpp_2m"}, "euler sampler"),
        ({"scheduler": "sgm_uniform"}, "simple scheduler"),
        ({"width": 1000, "height": 1000}, "aligned to 16"),
        ({"width": 2048, "height": 2048}, "1,048,576"),
        ({"width": 1024}, "aligned to 16"),
    ],
)
def test_ming_image_design_validation_rejects_invalid_inputs(bad_params: dict, match: str) -> None:
    params = {
        "type": "image",
        "modelId": MING_IMAGE_DESIGN_MODEL_ID,
        "positivePrompt": "Design icon",
        **bad_params,
    }
    with pytest.raises(ValueError, match=match):
        create_job_request_message("ming-bad", params, _image_options())


@pytest.mark.asyncio
async def test_ming_image_design_estimate_cost_uses_fixed_v3_recipe() -> None:
    client = _FakeClient()
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=_image_options())

    await api.estimate_cost(
        network="fast",
        model=MING_IMAGE_DESIGN_MODEL_ID,
        image_count=1,
        step_count=50,
        preview_count=0,
        width=1024,
        height=768,
    )
    path, _query = client.socket.get.await_args.args
    assert (
        path
        == f"/api/v3/job/estimate/spark/fast/{MING_IMAGE_DESIGN_MODEL_ID}/1/12/0/0/0/1024/768/1/euler/0"
    )

    await api.estimate_cost(
        network="fast",
        model=MING_IMAGE_DESIGN_MODEL_ID,
        image_count=1,
        step_count=12,
        preview_count=0,
        width=1024,
        height=768,
        context_images=1,
    )
    path_edit, _ = client.socket.get.await_args.args
    assert (
        path_edit
        == f"/api/v3/job/estimate/spark/fast/{MING_IMAGE_DESIGN_MODEL_ID}/1/12/0/0/0/1024/768/1/euler/1"
    )

    with pytest.raises(ValueError, match="at most 1 non-empty context image"):
        await api.estimate_cost(
            network="fast",
            model=MING_IMAGE_DESIGN_MODEL_ID,
            image_count=1,
            step_count=12,
            preview_count=0,
            width=1024,
            height=768,
            context_images=2,
        )

    with pytest.raises(ValueError, match="aligned to 16"):
        await api.estimate_cost(
            network="fast",
            model=MING_IMAGE_DESIGN_MODEL_ID,
            image_count=1,
            step_count=12,
            preview_count=0,
            width=1000,
            height=1000,
        )


def test_moss_image_steppe_2x_validation_and_helpers() -> None:
    assert is_moss_image_model(MOSS_IMAGE_STEPPE_2X_MODEL_ID) is True
    assert is_moss_image_model("moss_image_sft_int8_convrot") is True

    msg = create_job_request_message(
        "steppe-1",
        {
            "type": "image",
            "modelId": MOSS_IMAGE_STEPPE_2X_MODEL_ID,
            "positivePrompt": "Architectural study",
            "width": 2048,
            "height": 2048,
            "sampler": "euler",
            "scheduler": "sgm_uniform",
        },
        _image_options(),
    )
    frame = msg["keyFrames"][0]
    assert frame["width"] == 2048
    assert frame["height"] == 2048
    assert frame["comfySampler"] == "euler"
    assert frame["comfyScheduler"] == "sgm_uniform"

    with pytest.raises(ValueError, match="delivers 1024x1024 or 2048x2048"):
        create_job_request_message(
            "steppe-bad-size",
            {
                "type": "image",
                "modelId": MOSS_IMAGE_STEPPE_2X_MODEL_ID,
                "positivePrompt": "Architectural study",
                "width": 1536,
                "height": 1536,
            },
            _image_options(),
        )

    with pytest.raises(ApiError, match="only supported by MOSS-Image"):
        create_job_request_message(
            "steppe-rope",
            {
                "type": "image",
                "modelId": MOSS_IMAGE_STEPPE_2X_MODEL_ID,
                "positivePrompt": "Architectural study",
                "width": 1024,
                "height": 1024,
                "mossRopeScaleX": 2.0,
            },
            _image_options(),
        )

    with pytest.raises(ApiError, match="does not accept guide or reference images"):
        create_job_request_message(
            "steppe-img",
            {
                "type": "image",
                "modelId": MOSS_IMAGE_STEPPE_2X_MODEL_ID,
                "positivePrompt": "Architectural study",
                "startingImage": b"png",
            },
            _image_options(),
        )


def test_kandinsky_imagesr2_validation_tiles_and_recovery() -> None:
    assert requires_starting_image(KANDINSKY_IMAGESR2_MODEL_ID) is True
    assert KANDINSKY_IMAGESR2_DEFAULT_VARIANT == "x2"
    assert KANDINSKY_IMAGESR2_VARIANTS == {"x1": 1, "x2": 2, "x4": 4}
    assert KANDINSKY_IMAGESR2_MAX_TILES == {"x1": 9, "x2": 25, "x4": 121}
    assert kandinsky_tile_count("x1", 2048, 2048) == 9
    assert kandinsky_tile_count("x2", 2048, 2048) == 25
    assert kandinsky_tile_count("x4", 2048, 2048) == 121

    msg = create_job_request_message(
        "kand-1",
        {
            "type": "image",
            "modelId": KANDINSKY_IMAGESR2_MODEL_ID,
            "positivePrompt": "",
            "startingImage": b"png",
            "width": 1024,
            "height": 1024,
        },
        _image_options(),
    )
    frame = msg["keyFrames"][0]
    assert frame["templateVariant"] == "x2"
    assert frame["hasStartingImage"] is True
    assert "comfySampler" in frame
    assert "comfyScheduler" in frame

    with pytest.raises(ValueError, match="requires startingImage"):
        create_job_request_message(
            "kand-no-img",
            {
                "type": "image",
                "modelId": KANDINSKY_IMAGESR2_MODEL_ID,
                "positivePrompt": "",
            },
            _image_options(),
        )

    with pytest.raises(ValueError, match="templateVariant must be one of"):
        create_job_request_message(
            "kand-bad-var",
            {
                "type": "image",
                "modelId": KANDINSKY_IMAGESR2_MODEL_ID,
                "positivePrompt": "",
                "startingImage": b"png",
                "templateVariant": "x8",
            },
            _image_options(),
        )

    with pytest.raises(ValueError, match="each at least 64"):
        create_job_request_message(
            "kand-small",
            {
                "type": "image",
                "modelId": KANDINSKY_IMAGESR2_MODEL_ID,
                "positivePrompt": "",
                "startingImage": b"png",
                "width": 32,
                "height": 512,
            },
            _image_options(),
        )

    with pytest.raises(ValueError, match="accepts sources up to 25 tiles"):
        create_job_request_message(
            "kand-too-many-tiles",
            {
                "type": "image",
                "modelId": KANDINSKY_IMAGESR2_MODEL_ID,
                "positivePrompt": "",
                "startingImage": b"png",
                "templateVariant": "x2",
                "width": 4096,
                "height": 4096,
            },
            _image_options(),
        )

    client_req = base64.b64encode(
        json.dumps(
            {
                "keyFrames": [
                    {
                        "modelID": KANDINSKY_IMAGESR2_MODEL_ID,
                        "templateVariant": "x4",
                        "positivePrompt": "",
                    }
                ]
            }
        ).encode()
    ).decode()
    recovered = project_params_from_recovered_project(
        {
            "modelType": "image",
            "width": 512,
            "height": 512,
            "clientRequestData": client_req,
        }
    )
    assert recovered["templateVariant"] == "x4"


@pytest.mark.asyncio
async def test_kandinsky_estimate_cost_and_enhancement_size() -> None:
    client = _FakeClient()
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(return_value=_image_options())

    await api.estimate_cost(
        network="fast",
        model=KANDINSKY_IMAGESR2_MODEL_ID,
        image_count=1,
        step_count=1,
        preview_count=0,
        width=512,
        height=512,
        template_variant="x4",
    )
    _path, query = client.socket.get.await_args.args
    assert query["templateVariant"] == "x4"

    project = Project(
        {
            "id": "proj-kand",
            "type": "image",
            "modelId": KANDINSKY_IMAGESR2_MODEL_ID,
            "width": 512,
            "height": 512,
            "templateVariant": "x4",
            "numberOfMedia": 1,
            "positivePrompt": "",
        },
        api,
    )
    job = Job({"id": "job-kand", "projectId": "proj-kand", "status": "completed"}, project, api)
    assert await job._enhancement_size() == (2048, 2048)


@pytest.mark.asyncio
async def test_chat_tools_keeps_ming_steppe_kandinsky_opt_in() -> None:
    api = ProjectsApi(_FakeClient())
    api.wait_for_models = AsyncMock(
        return_value=[
            {"id": "z_image_turbo_bf16", "media": "image", "workerCount": 5},
            {"id": MING_IMAGE_DESIGN_MODEL_ID, "media": "image", "workerCount": 50},
            {"id": MOSS_IMAGE_STEPPE_2X_MODEL_ID, "media": "image", "workerCount": 50},
            {"id": KANDINSKY_IMAGESR2_MODEL_ID, "media": "image", "workerCount": 100},
        ]
    )
    submitted: list[dict] = []

    async def fake_create(params: dict) -> Project:
        submitted.append(params)
        proj = Project({"id": "p1", **params}, api)
        proj.wait_for_completion = AsyncMock(return_value=["https://example.com/out.png"])
        return proj

    api.create = fake_create
    tools = ChatToolsApi(api)

    # Plain generate_image must NOT auto-pick Ming, Steppe, or Kandinsky even with higher workerCount.
    res = await tools.execute(
        {
            "id": "tc-1",
            "function": {
                "name": "generate_image",
                "arguments": json.dumps({"prompt": "A bright red kite"}),
            },
        }
    )
    assert res["success"] is True
    assert submitted[-1]["modelId"] == "z_image_turbo_bf16"

    # Explicit ming-image-design with transparentBackground succeeds.
    res2 = await tools.execute(
        {
            "id": "tc-2",
            "function": {
                "name": "generate_image",
                "arguments": json.dumps(
                    {
                        "prompt": "Minimalist sticker",
                        "model": "ming-image-design",
                        "transparentBackground": True,
                    }
                ),
            },
        }
    )
    assert res2["success"] is True
    assert submitted[-1]["modelId"] == MING_IMAGE_DESIGN_MODEL_ID
    assert submitted[-1]["transparentBackground"] is True

    # Ming refuses image inputs on generate_image in ChatTools.
    res3 = await tools.execute(
        {
            "id": "tc-3",
            "function": {
                "name": "generate_image",
                "arguments": json.dumps(
                    {
                        "prompt": "Minimalist sticker",
                        "model": "ming-image-design",
                        "sourceImageIndex": 0,
                    }
                ),
            },
        }
    )
    assert res3["success"] is False
    assert "takes text only" in res3["content"]

    # Ming edit_image allows 1 reference image and refuses transparency or 2+ images.
    res_edit = await tools.execute(
        {
            "id": "tc-edit-1",
            "function": {
                "name": "edit_image",
                "arguments": json.dumps(
                    {
                        "prompt": "Change the banner to navy blue",
                        "model": "ming-image-design",
                        "sourceImageIndex": 0,
                    }
                ),
            },
        }
    )
    assert res_edit["success"] is True
    assert submitted[-1]["modelId"] == MING_IMAGE_DESIGN_MODEL_ID

    res_edit_alpha = await tools.execute(
        {
            "id": "tc-edit-2",
            "function": {
                "name": "edit_image",
                "arguments": json.dumps(
                    {
                        "prompt": "Make background transparent",
                        "model": "ming-image-design",
                        "sourceImageIndex": 0,
                        "transparentBackground": True,
                    }
                ),
            },
        }
    )
    assert res_edit_alpha["success"] is False
    assert (
        "Ming Image 0.2 Design edits are opaque; transparent background is text to image only"
        in res_edit_alpha["content"]
    )

    res_edit_two = await tools.execute(
        {
            "id": "tc-edit-3",
            "function": {
                "name": "edit_image",
                "arguments": json.dumps(
                    {
                        "prompt": "Combine two posters",
                        "model": "ming-image-design",
                        "sourceImageIndex": 0,
                        "referenceImageIndices": [1],
                    }
                ),
            },
        }
    )
    assert res_edit_two["success"] is False
    assert "at most 1 non-empty context image" in res_edit_two["content"]

    # Explicit moss-steppe-2x resolves cleanly.
    res4 = await tools.execute(
        {
            "id": "tc-4",
            "function": {
                "name": "generate_image",
                "arguments": json.dumps(
                    {
                        "prompt": "Architectural poster",
                        "model": "moss-steppe-2x",
                        "width": 1024,
                        "height": 1024,
                    }
                ),
            },
        }
    )
    assert res4["success"] is True
    assert submitted[-1]["modelId"] == MOSS_IMAGE_STEPPE_2X_MODEL_ID


def test_hosted_tools_json_has_no_upstream_vendor_mentions() -> None:
    hosted_tools = Path(sogni_client.__file__).parent / "data" / "hosted_tools.json"
    text = hosted_tools.read_text(encoding="utf-8").lower()
    assert "byteplus" not in text
    assert "modelark" not in text
    assert "volcengine" not in text
    assert "runware" not in text
