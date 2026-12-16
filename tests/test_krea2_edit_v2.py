"""Tests for Krea 2 Edit V2 and Dark Beast Edit V2 support."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from sogni_client.chat import ChatToolsApi
from sogni_client.errors import ApiError
from sogni_client.projects import (
    ProjectsApi,
    _custom_image_size_bounds,
    _is_krea_edit_model,
)
from tests.test_projects import PNG, FakeClient, model_options

V2_MODEL_IDS = (
    "krea2_identity_edit_v2",
    "krea2_general_edit_v2",
    "dark_beast_krea2_identity_edit_v2",
    "dark_beast_krea2_general_edit_v2",
)

V2_SELECTORS = (
    "krea-identity-edit-v2",
    "krea-general-edit-v2",
    "dark-beast-krea2-identity-edit-v2",
    "dark-beast-krea2-general-edit-v2",
)


@pytest.mark.parametrize("model_id", V2_MODEL_IDS)
def test_v2_models_size_bounds_and_helper(model_id: str) -> None:
    assert _is_krea_edit_model(model_id) is True
    assert _custom_image_size_bounds(model_id) == (512, 2048)


@pytest.mark.parametrize("model_id", V2_MODEL_IDS)
@pytest.mark.asyncio
async def test_v2_models_accept_up_to_two_context_images_and_reject_three(model_id: str) -> None:
    client = FakeClient(
        [
            {"data": {"uploadUrl": "https://upload.example/1"}},
            {"data": {"uploadUrl": "https://upload.example/2"}},
        ]
    )
    api = ProjectsApi(client)
    api.get_model_options = AsyncMock(
        return_value=model_options(
            "image",
            steps={"default": 8, "min": 8, "max": 12},
            guidance={"default": 1, "min": 1, "max": 1},
            sampler={"allowed": ["euler"], "default": "euler"},
            scheduler={"allowed": ["simple"], "default": "simple"},
        )
    )

    await api.create(
        type="image",
        model_id=model_id,
        positive_prompt="Change the jacket to red.",
        number_of_media=1,
        width=1024,
        height=1024,
        steps=8,
        guidance=1,
        sampler="euler",
        scheduler="simple",
        token_type="spark",
        context_images=[PNG, PNG],
    )

    request_type, request = client.socket.sent[-1]
    assert request_type == "jobRequest"
    keyframe = request["keyFrames"][0]
    assert keyframe["modelID"] == model_id
    assert keyframe["comfySampler"] == "euler"
    assert keyframe["comfyScheduler"] == "simple"
    assert keyframe["hasContextImage1"] is True
    assert keyframe["hasContextImage2"] is True
    assert keyframe["hasContextImage3"] is False

    with pytest.raises(ApiError, match="Up to 2 context images"):
        await api.create(
            type="image",
            model_id=model_id,
            positive_prompt="Too many context images.",
            number_of_media=1,
            context_images=[PNG, PNG, PNG],
        )


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        ("krea-identity-edit", "krea2_identity_edit_v1_2"),
        ("krea2-identity-edit", "krea2_identity_edit_v1_2"),
        ("krea-2-identity-edit", "krea2_identity_edit_v1_2"),
        ("dark-beast-krea2-identity-edit", "dark_beast_krea2_identity_edit_v1_2"),
        ("dark-beast-krea-2-identity-edit", "dark_beast_krea2_identity_edit_v1_2"),
        ("krea-identity-edit-v2", "krea2_identity_edit_v2"),
        ("krea2-identity-edit-v2", "krea2_identity_edit_v2"),
        ("krea-2-identity-edit-v2", "krea2_identity_edit_v2"),
        ("krea2_identity_edit_v2", "krea2_identity_edit_v2"),
        ("krea-general-edit-v2", "krea2_general_edit_v2"),
        ("krea2-general-edit-v2", "krea2_general_edit_v2"),
        ("krea-2-general-edit-v2", "krea2_general_edit_v2"),
        ("krea2_general_edit_v2", "krea2_general_edit_v2"),
        ("dark-beast-krea2-identity-edit-v2", "dark_beast_krea2_identity_edit_v2"),
        ("dark-beast-krea-identity-edit-v2", "dark_beast_krea2_identity_edit_v2"),
        ("dark_beast_krea2_identity_edit_v2", "dark_beast_krea2_identity_edit_v2"),
        ("dark-beast-krea2-general-edit-v2", "dark_beast_krea2_general_edit_v2"),
        ("dark-beast-krea-general-edit-v2", "dark_beast_krea2_general_edit_v2"),
        ("dark_beast_krea2_general_edit_v2", "dark_beast_krea2_general_edit_v2"),
    ],
)
def test_chat_edit_selector_resolution(selector: str, expected: str) -> None:
    assert ChatToolsApi._resolve_model("edit_image", {"model": selector}) == expected


def test_hosted_tools_json_includes_krea2_edit_v2_selectors_and_lora_compatibility() -> None:
    data = json.loads(
        (
            Path(__file__).resolve().parents[1] / "sogni_client" / "data" / "hosted_tools.json"
        ).read_text(encoding="utf-8")
    )
    by_name = {entry["function"]["name"]: entry["function"] for entry in data["tools"]}

    edit_props = by_name["edit_image"]["parameters"]["properties"]
    gen_props = by_name["generate_image"]["parameters"]["properties"]

    for sel in (*V2_SELECTORS, "krea-identity-edit", "dark-beast-krea2-identity-edit"):
        assert sel in edit_props["model"]["enum"]
        assert sel in edit_props["model"]["description"]
        assert sel in edit_props["loras"]["description"]

    for model_id in (
        *V2_MODEL_IDS,
        "krea2_identity_edit_v1_2",
        "dark_beast_krea2_identity_edit_v1_2",
    ):
        assert model_id in gen_props["loras"]["description"]
