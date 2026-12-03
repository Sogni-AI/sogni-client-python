"""Public contracts from sogni-client 5.95.1's check-ming-image-layers.cjs."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest

from sogni_client import MING_LAYER_MODEL_ID, ChatToolsApi, ProjectsApi, SogniTools
from sogni_client.ming_layers import layer_set_from_result
from sogni_client.projects import create_job_request_message
from sogni_client.utils import b64_json_decode, b64_json_encode
from tests.test_chat import FakeProjects, tool_call
from tests.test_minimax_h3_control import BASELINE as VIDEO_BASELINE
from tests.test_projects import PNG, FakeClient, model_options
from tests.test_seedream import BASELINE as IMAGE_BASELINE

MODEL = MING_LAYER_MODEL_ID
PARAMS = {
    "type": "image",
    "modelId": MODEL,
    "startingImage": True,
    "numberOfMedia": 1,
    "positivePrompt": "",
}
OPTIONS = model_options("image", mingLayerCounts={512: [6]})
PARTS = [{"description": f"  Part {i} — 青  ", "name": f"Part {i}"} for i in range(1, 7)]
BOXES = [{**part, "box": [0, 1, 998, 999]} for part in PARTS[:-1]] + PARTS[-1:]
LAYER_SET = {
    "primaryRole": "composite",
    "width": 448,
    "height": 544,
    "layers": [
        {"index": i, "zIndex": 7 - i, "name": part["name"]} for i, part in enumerate(PARTS, 1)
    ],
}
COMPOSITE = "https://fixture.invalid/composite.png"
RAW = {
    "imgID": "img",
    "status": "jobCompleted",
    "reason": "jobCompleted",
    "resultUrl": COMPOSITE,
    "result": {"layerSet": LAYER_SET},
}


def request(**params):
    return create_job_request_message("job", {**PARAMS, **params}, OPTIONS)


@pytest.fixture
def api():
    projects = ProjectsApi(FakeClient())
    projects.get_model_options = AsyncMock(return_value=OPTIONS)
    projects.client.socket.get = AsyncMock(
        return_value={
            "quote": {
                "project": {
                    "costInToken": "1",
                    "costInUSD": "1",
                    "costInSpark": "5.94",
                    "costInSogni": "1",
                }
            }
        }
    )
    return projects


def test_fixed_recipe_and_ordered_inputs():
    plain = request(numberOfPreviews=3)
    assert (plain["numberOfImages"], plain["previews"], plain["outputFormat"]) == (1, 0, "png")
    frame = plain["keyFrames"][0]
    assert [
        frame[k]
        for k in (
            "hasStartingImage",
            "steps",
            "guidanceScale",
            "comfySampler",
            "comfyScheduler",
            "seed",
            "strengthIsEnabled",
        )
    ] == [True, 12, 2, "euler", "simple", 42, False]
    assert not {"mingLayers"} & plain.keys()
    assert not {"negativePrompt", "strength"} & frame.keys()
    assert request(seed=0)["keyFrames"][0]["seed"] == 0
    for options in (
        {},
        {"layerCount": 6},
        {"mode": "general", "layers": PARTS},
        {"mode": "rigging", "bucket": 512, "layerCount": 6, "layers": PARTS},
        {"mode": "boxes", "layers": BOXES},
    ):
        assert request(mingLayers=options) == {**plain, "mingLayers": options}


@pytest.mark.parametrize(
    ("params", "message"),
    [
        *[
            ({"outputFormat": fmt}, "outputs transparent PNG layers")
            for fmt in ("jpg", "jpeg", "webp", "gif")
        ],
        *[
            ({"startingImage": source}, "requires exactly one starting image")
            for source in (False, [True], {}, "invalid", b"")
        ],
        *[
            ({key: value}, "requires exactly one starting image")
            for key, value in (
                ("contextImages", [True]),
                ("controlNet", {}),
                ("gptImageMask", True),
                ("gptImageMaskUrl", "url"),
            )
        ],
        ({"sampler": "heun"}, "uses the euler sampler"),
        ({"scheduler": "karras"}, "uses the simple scheduler"),
        ({"numberOfMedia": True}, "requires one output job"),
        ({"numberOfMedia": 2}, "requires one output job"),
        ({"steps": 13}, "uses 12 steps"),
        ({"guidance": 3}, "uses guidance 2"),
        ({"startingImageStrength": 0}, "does not take starting image strength"),
        *[
            ({field: value}, "does not support negative prompts or LoRAs")
            for field, value in (
                ("negativePrompt", "noise"),
                ("loras", ["adapter"]),
                ("loraStrengths", [0.4]),
            )
        ],
    ],
)
def test_invalid_recipe(params, message):
    with pytest.raises(ValueError) as error:
        request(**params)
    assert str(error.value) == f"Ming Image 0.2 Design-Layer {message}"


def first(**part):
    return [{**PARTS[0], **part}, *PARTS[1:]]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        *[(v, "Invalid mingLayers options") for v in (None, [], {"size": 512})],
        ({"mode": "flat"}, "mingLayers.mode must be general, rigging or boxes"),
        ({"bucket": "512"}, "mingLayers.bucket must be 512 or 1024"),
        (
            {"bucket": 1024},
            "Ming Image 0.2 Design-Layer has no qualified price for bucket 1024 with 6 layers",
        ),
        *[
            (
                {"layerCount": n},
                "mingLayers.layerCount must be a positive integer matching the ordered list",
            )
            for n in (0, 2.5, True, None, 10**400)
        ],
        *[
            ({"layers": v}, "mingLayers.layers must be a nonempty ordered list")
            for v in ([], None, "text")
        ],
        *[
            ({"mode": mode}, f"mingLayers {mode} mode requires an ordered layer list")
            for mode in ("rigging", "boxes")
        ],
        (
            {"layerCount": 5, "layers": PARTS},
            "mingLayers.layerCount must be a positive integer matching the ordered list",
        ),
        (
            {"layerCount": 7},
            "Count-only requests support up to 6 layers. Supply an ordered list for more.",
        ),
        ({"layerCount": 2}, "Ming Image 0.2 Design-Layer supports 3 to 8 layers"),
        *[
            ({"layers": [v, *PARTS[1:]]}, "Invalid description or name for layer 1")
            for v in (
                None,
                {},
                {"description": " \ufeff "},
                {"name": 4, "description": "x"},
                {"role": "bad", "description": "x"},
            )
        ],
        ({"mode": "boxes", "layers": PARTS}, "Missing foreground box for layer 1"),
        ({"mode": "rigging", "layers": BOXES}, "Invalid xyxy box for layer 1"),
        *[
            ({"mode": "boxes", "layers": first(box=b)}, "Invalid xyxy box for layer 1")
            for b in (
                [0, 0, 1000, 1],
                [-1, 0, 5, 4],
                [0, 0.5, 5, 4],
                [5, 0, 5, 8],
                [0, 5, 8, 5],
                [0, 0, 2],
                None,
                [False, 1, 5, 8],
            )
        ],
    ],
)
async def test_estimate_and_submission_reject_same_options(api, options, message):
    with pytest.raises(ValueError) as submit:
        await api.create({**PARAMS, "mingLayers": options})
    with pytest.raises(ValueError) as quote:
        await api.estimate_cost(model=MODEL, image_count=1, ming_layers=options)
    assert str(submit.value) == str(quote.value) == message
    assert not api.client.socket.sent
    api.client.socket.get.assert_not_awaited()


@pytest.mark.parametrize(
    "name",
    ["x" * 1022, "😀" * 255 + "ab", '"' * 511, "\\" * 511, "\n" * 511, "\ud800" * 170 + "ab"],
)
async def test_quoted_utf8_name_boundaries_before_send(api, name):
    layers = [*PARTS[:-1], {"description": "back", "name": name}]
    await api.estimate_cost(model=MODEL, image_count=1, ming_layers={"layers": layers})
    await api.create({**PARAMS, "mingLayers": {"layers": layers}})
    sent = b64_json_decode(b64_json_encode(api.client.socket.sent[0][1]))
    assert sent["mingLayers"]["layers"][-1]["name"] == name
    layers[-1]["name"] += "a"
    for action in (
        api.create({**PARAMS, "mingLayers": {"layers": layers}}),
        api.estimate_cost(model=MODEL, image_count=1, ming_layers={"layers": layers}),
    ):
        with pytest.raises(ValueError, match="^Name for layer 6 exceeds 1024 encoded bytes$"):
            await action
    assert len(api.client.socket.sent) == api.client.socket.get.await_count == 1


@pytest.mark.parametrize("network,spark", [("fast", "5.94"), ("relaxed", "2.97")])
async def test_plan_and_compact_estimate(api, network, spark):
    plan = {
        "source_image_url": "https://fixture.invalid/one.png",
        "mode": "rigging",
        "layerCount": 6,
    }
    api.client.rest.post = AsyncMock(return_value={"layers": PARTS})
    response = await api.plan_layers(
        source_image_url=plan["source_image_url"], mode="rigging", layer_count=6
    )
    api.client.rest.post.assert_awaited_once_with("/v1/image/planLayers", plan)
    assert response == {"layers": PARTS}
    api.client.socket.get.return_value["quote"]["project"]["costInSpark"] = spark
    quote = {"model": MODEL, "image_count": 1, "network": network, "output_format": "png"}
    for options, pricing in (
        (
            {"bucket": 512, "mode": "rigging", "layers": response["layers"]},
            {
                "bucket": 512,
                "mode": "rigging",
                "layerCount": 6,
                "hasOrderedList": True,
                "hasBoxes": False,
            },
        ),
        (
            {"mode": "boxes", "layers": BOXES},
            {"mode": "boxes", "layerCount": 6, "hasOrderedList": True, "hasBoxes": True},
        ),
        ({"layer_count": 6}, {"layerCount": 6, "hasOrderedList": False, "hasBoxes": False}),
        ({}, {"hasOrderedList": False, "hasBoxes": False}),
    ):
        assert (await api.estimate_cost(**quote, ming_layers=options))["spark"] == spark
        path, query = api.client.socket.get.await_args.args
        assert path == f"/api/v3/job/estimate/spark/{network}/{MODEL}/1/12/0/0/0/0/0/2/euler/0"
        assert query == {
            "mingLayers": json.dumps(pricing, separators=(",", ":")),
            "outputFormat": "png",
        }
    await api.estimate_cost(**quote)
    assert api.client.socket.get.await_args.args[1] == {"outputFormat": "png"}
    for params, message in (
        ({"output_format": "webp"}, "outputs transparent PNG layers"),
        ({"starting_image_strength": 0}, "does not take starting image strength"),
        ({"cn_enabled": True}, "requires exactly one startingImage"),
        ({"context_images": 1}, "requires exactly one startingImage"),
    ):
        with pytest.raises(ValueError) as exc:
            await api.estimate_cost(**{**quote, **params})
        assert str(exc.value) == f"Ming Image 0.2 Design-Layer {message}"
    assert api.client.socket.get.await_count == 5


async def test_catalog_drives_qualified_bucket_count_pairs():
    api = ProjectsApi(FakeClient())
    api.get_supported_models = AsyncMock(return_value=[{"id": MODEL, "tier": "layer"}])
    tier = {"type": "image"}
    api._get_model_tiers = AsyncMock(return_value={"layer": tier})
    opts = await api.get_model_options(MODEL)
    assert opts["mingLayerModes"] == [] and opts["mingLayerPlan"] is False
    assert "mingLayerCounts" not in opts
    table = {"512": {"6": 15.7544}}
    tier["mingLayerPricing"] = {"warmSecondsByBucketAndLayerCount": table}
    assert (await api.get_model_options(MODEL))["mingLayerCounts"] == {512: [6]}
    table.update(
        {
            "512": {"8": 17.85, "3": 10.61, "6": 15.03, "4": 0, "5": None, "7": True},
            "1024": {"6": 63.76},
        }
    )
    tier.update(mingLayerModes=["general", "boxes"], mingLayerPlan=True)
    opts = await api.get_model_options(MODEL)
    assert opts["mingLayerCounts"] == {512: [3, 6, 8], 1024: [6]}
    assert opts["mingLayerModes"] == ["general", "boxes"] and opts["mingLayerPlan"] is True
    for supplied in (
        {"bucket": 1024, "layerCount": 6},
        {"bucket": 512, "layers": PARTS + PARTS[:2]},
        {"layerCount": 4},
    ):
        assert (
            create_job_request_message("job", {**PARAMS, "mingLayers": supplied}, opts)[
                "mingLayers"
            ]
            == supplied
        )


async def test_composite_event_and_fresh_per_layer_urls(api):
    project = await api.create({**PARAMS, "numberOfPreviews": 5, "ming_layers": {"layer_count": 6}})
    assert project.params["numberOfPreviews"] == 0 and project.params["steps"] == 12
    assert api.client.socket.sent[0][1]["mingLayers"] == {"layerCount": 6}
    events, completed = [], []
    api.on("job", events.append)
    project.on("jobCompleted", completed.append)
    await api._apply_job_result(
        {"jobID": project.id, "imgID": "img", "resultUrl": COMPOSITE, "layerSet": LAYER_SET}
    )
    api._handle_job_state({"type": "jobCompleted", "jobID": project.id})
    assert await project.wait_for_completion(1) == [COMPOSITE]
    job = project.job("img")
    assert completed == [job] and job.layers is None and job.layer_set == LAYER_SET
    assert [e["layerSet"] for e in events if e["type"] == "completed"] == [LAYER_SET]
    assert await job.get_result_url() == COMPOSITE
    api.client.rest.get = AsyncMock(
        side_effect=[{"data": {"downloadUrl": f"url-{i}"}} for i in range(7)]
    )
    for i, member in enumerate(LAYER_SET["layers"]):
        assert await job.get_layer_url(member["zIndex"]) == f"url-{i}"
    assert await job.getLayerUrl(6) == "url-6"
    for i in (0, 7, 1.5, "1", True):
        with pytest.raises(RuntimeError, match="Layer is not available"):
            await job.get_layer_url(i)
    assert [call.args for call in api.client.rest.get.await_args_list] == [
        (
            "/v1/image/downloadUrl",
            {"jobId": project.id, "imageId": "img", "type": "complete", "layerIndex": z},
        )
        for z in (6, 5, 4, 3, 2, 1, 6)
    ]


async def test_untracked_composite(api):
    api.client.rest.get = AsyncMock(return_value={"data": {"downloadUrl": COMPOSITE}})
    events = []
    api.on("job", events.append)
    await api._apply_job_result(
        {"jobID": "other", "imgID": "img", "result": {"layerSet": LAYER_SET}}
    )
    assert events[-1]["layerSet"] == LAYER_SET and events[-1]["resultUrl"] == COMPOSITE
    path, query = api.client.rest.get.await_args.args
    assert path == "/v1/image/downloadUrl" and "layerIndex" not in query


async def test_rest_hydration_owner_lookup_and_snapshot_replay(api):
    project = await api.create(PARAMS)
    snapshot = {
        "id": project.id,
        "model": {"id": MODEL, "type": "image"},
        "status": "completed",
        "finished": True,
        "reason": "allJobsCompleted",
        "completedWorkerJobs": [RAW],
        "clientRequestData": b64_json_encode({"mingLayers": {"layerCount": 6}}),
    }
    hydrated = []
    project.on("jobStarted", lambda job: hydrated.append(job.layer_set))
    await project._sync_to_server(snapshot)
    assert hydrated == [LAYER_SET]
    job = project.job("img")
    assert job.layerSet == LAYER_SET
    restored = {**LAYER_SET, "layers": [{**p, "name": "restored"} for p in LAYER_SET["layers"]]}
    await job._sync_with_rest_data({**RAW, "result": {"layerSet": restored}})
    assert job.layer_set == restored
    api.get_status = AsyncMock(return_value=snapshot)
    assert (await api.get_result(project.id))["jobs"][0]["layerSet"] == LAYER_SET
    api.get_status.return_value = {
        **snapshot,
        "completedWorkerJobs": [{**RAW, "status": "completed"}],
    }
    assert (await api.get_result(project.id))["jobs"][0]["layerSet"] == LAYER_SET
    recovered = api._rehydrate_project({**snapshot, "id": "other"})
    api._projects.append(recovered)
    assert recovered.params["mingLayers"] == {"layerCount": 6}
    await api._replay_recovered_project(recovered, snapshot)
    assert recovered.job("img").layer_set == LAYER_SET
    assert await recovered.wait_for_completion(1) == [COMPOSITE]


@pytest.mark.parametrize(
    "bad",
    [
        {"width": 0},
        {"height": True},
        {"primaryRole": "layer"},
        {"layers": []},
        {"layers": LAYER_SET["layers"][1:]},
        {"layers": LAYER_SET["layers"][::-1]},
        {"layers": [{**p, "zIndex": 1} for p in LAYER_SET["layers"]]},
        {"layers": [{"index": True, "zIndex": 1}]},
        {"layers": [{"index": 1, "zIndex": 1, "name": None}]},
    ],
)
def test_invalid_manifest_omitted_as_a_whole(bad):
    assert layer_set_from_result({**LAYER_SET, **bad}) is None


@pytest.mark.parametrize(
    "model,changes",
    [
        (MODEL, {"reason": "artistCanceled"}),
        (MODEL, {"triggeredNSFWFilter": True}),
        (MODEL, {"status": "jobError"}),
        ("seedream-5-5", {}),
    ],
)
async def test_unavailable_layer_sets_are_omitted(api, model, changes):
    project = await api.create({**PARAMS, "modelId": model})
    snapshot = {
        "id": project.id,
        "model": {"id": model},
        "status": "completed",
        "finished": True,
        "completedWorkerJobs": [{**RAW, **changes}],
    }
    await project._sync_to_server(snapshot)
    assert project.job("img").layer_set is None
    # Owner lookup uses the stored terminal status. Canceled renders are jobError records.
    if changes.get("reason") == "artistCanceled":
        snapshot["completedWorkerJobs"][0]["status"] = "jobError"
    api.get_status = AsyncMock(return_value=snapshot)
    assert "layerSet" not in (await api.get_result(project.id))["jobs"][0]


async def test_hosted_decomposition_is_explicit_and_never_an_ordinary_image_worker():
    assert MODEL == "ming_image_02_design_layer_int8_convrot"
    assert SogniTools.decomposeImage == SogniTools.decompose_image
    assert SogniTools.decompose_image not in SogniTools.all
    assert (
        ChatToolsApi._resolve_model("decompose_image", {"model": "ming-image-design-layer"})
        == MODEL
    )
    projects = FakeProjects()
    projects.wait_for_models = AsyncMock(
        return_value=[{"id": MODEL, "media": "image", "workerCount": 100}]
    )
    tools = ChatToolsApi(projects)
    for args, message in (
        ({}, "No compatible image models currently available on the network"),
        (
            {"model": "ming-image-design-layer"},
            "Use decompose_image with a source image for Ming Image 0.2 Design-Layer",
        ),
    ):
        reply = await tools.execute(
            tool_call("generate_image", json.dumps({"prompt": "A poster", **args}))
        )
        assert reply["success"] is False and message in str(reply)
    assert projects.created == []


@pytest.mark.parametrize("source_kind", ["bytes", "path", "stream"])
async def test_local_media_submits_one_starting_image(api, tmp_path, source_kind):
    from io import BytesIO

    path = tmp_path / "source.png"
    path.write_bytes(PNG)
    source = {"bytes": PNG, "path": path, "stream": BytesIO(PNG)}[source_kind]
    api._upload_asset = AsyncMock()
    await api.create({**PARAMS, "startingImage": source})
    assert api._upload_asset.await_args.args[1:] == ("startingImage", PNG)


def test_ordinary_image_and_video_request_bytes_ignore_ming_layers():
    for baseline in (IMAGE_BASELINE, VIDEO_BASELINE):
        for name, case in baseline["requests"].items():
            for extra in ({}, {"mingLayers": None}, {"mingLayers": {"ignored": True}}):
                msg = create_job_request_message(
                    f"baseline-{name}", {**case["params"], **extra}, baseline["options"]
                )
                assert b64_json_encode(msg) == b64_json_encode(case["message"]), name


async def test_ordinary_quote_urls_ignore_ming_layers(api):
    for case in IMAGE_BASELINE["estimates"].values():
        expected = httpx.URL(case["path"], params=case["query"]).raw_path
        for extras in ({}, {"mingLayers": None}, {"mingLayers": {"ignored": True}}):
            await api.estimate_cost({**case["request"], **extras})
            path, query = api.client.socket.get.await_args.args
            assert httpx.URL(path, params=query).raw_path == expected
