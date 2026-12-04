"""Coverage for project recovery: reconnect survival, resync, and replay."""

from __future__ import annotations

import asyncio
import contextlib
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock

import pytest

from sogni_client.auth import CLIENT_CLOSED_MESSAGE, RequestSessionError
from sogni_client.chat import ChatApi
from sogni_client.errors import ApiError, ProjectError
from sogni_client.events import EventEmitter
from sogni_client.projects import Project, ProjectsApi
from sogni_client.recovery import (
    PROJECT_LOST_ORIGINAL_CODE,
    is_llm_recovered_project,
    is_project_lost_error,
    media_type_from_recovered_project,
    project_params_from_recovered_project,
)
from sogni_client.utils import b64_json_encode


@pytest.mark.parametrize("enabled", [True, False])
def test_recovery_retains_priority_mode(enabled: bool) -> None:
    params = project_params_from_recovered_project(
        {"model": {"id": "flux", "type": "image"}, "priorityMode": enabled}
    )
    assert params["priorityMode"] is enabled


class FakeRest:
    def __init__(self, responses: list[Any] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        self.calls.append({"path": path, "params": params})
        if not self.responses:
            raise AssertionError(f"Unexpected REST call: {path}")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeSocket(EventEmitter):
    def __init__(self, responses: dict[str, Any] | None = None, app_id: str = "app-self") -> None:
        super().__init__()
        self.app_id = app_id
        self.responses = responses or {}
        self.get_calls: list[tuple[str, dict[str, Any] | None]] = []
        self.sent: list[dict[str, Any]] = []

    async def send(self, message_type: str, data: Any) -> None:
        self.sent.append({"type": message_type, "data": data})

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        self.get_calls.append((path, params))
        if path not in self.responses:
            raise AssertionError(f"Unexpected socket GET: {path}")
        response = self.responses[path]
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient(EventEmitter):
    def __init__(
        self,
        rest_responses: list[Any] | None = None,
        socket_responses: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.rest = FakeRest(rest_responses)
        self.socket = FakeSocket(socket_responses)
        self.app_source = "pytest"


def recovered_project(**overrides: Any) -> dict[str, Any]:
    request = {
        "numberOfImages": 2,
        "network": "fast",
        "tokenType": "spark",
        "keyFrames": [
            {
                "modelID": "minimax-h3-fl2va-fp8_flf2v_turbo",
                "positivePrompt": "a paper boat",
                "seed": 7,
                "frames": 124,
                "fps": 24,
            }
        ],
    }
    base: dict[str, Any] = {
        "id": "PROJ-1",
        "appId": "app-self",
        "modelType": "video",
        "status": "active",
        "stepCount": 4,
        "width": 768,
        "height": 768,
        "clientRequestData": b64_json_encode(request),
        "workerJobs": [],
        "completedWorkerJobs": [],
    }
    base.update(overrides)
    return base


def test_recovered_params_are_rebuilt_from_the_original_request() -> None:
    params = project_params_from_recovered_project(recovered_project())

    assert params["type"] == "video"
    assert params["modelId"] == "minimax-h3-fl2va-fp8_flf2v_turbo"
    assert params["numberOfMedia"] == 2
    assert params["positivePrompt"] == "a paper boat"
    assert params["steps"] == 4
    assert params["seed"] == 7
    assert params["network"] == "fast"
    assert params["tokenType"] == "spark"
    assert params["width"] == 768 and params["height"] == 768
    assert params["frames"] == 124 and params["fps"] == 24
    # Asset inputs are not recoverable and must not be invented.
    assert "referenceImage" not in params


def test_recovered_params_survive_a_missing_or_malformed_request_blob() -> None:
    params = project_params_from_recovered_project(
        {"id": "P", "model": {"id": "flux1-schnell-fp8", "type": "image"}}
    )
    assert params == {
        "type": "image",
        "modelId": "flux1-schnell-fp8",
        "numberOfMedia": 1,
        "positivePrompt": "",
    }

    garbled = project_params_from_recovered_project(
        {"id": "P", "modelType": "audio", "clientRequestData": "not-base64-json"}
    )
    assert garbled["type"] == "audio"
    assert garbled["modelId"] == ""


def test_llm_projects_and_media_types_are_classified() -> None:
    assert is_llm_recovered_project({"jobType": "llm"}) is True
    assert is_llm_recovered_project({"model": {"type": "llm"}}) is True
    assert is_llm_recovered_project({"modelType": "video"}) is False
    assert media_type_from_recovered_project({"modelType": "music"}) == "audio"
    assert media_type_from_recovered_project({}) == "image"


def test_project_lost_error_is_recognizable() -> None:
    assert is_project_lost_error({"originalCode": PROJECT_LOST_ORIGINAL_CODE}) is True
    assert is_project_lost_error({"originalCode": "genfailure"}) is False
    assert is_project_lost_error(None) is False


async def test_a_dropped_socket_no_longer_fails_in_flight_projects() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project(
        {"type": "video", "modelId": "minimax-h3-fl2va-fp8_flf2v_turbo", "numberOfMedia": 1},
        api,
    )
    api._projects.append(project)

    client.emit("disconnected", {"code": 1006, "reason": "network blip"})

    # Generation keeps running on the Supernet; the project must stay alive.
    assert project.status == "pending"
    assert project.finished is False
    assert project.error is None
    # And its staleness timer must not fire while the transport is down.
    assert api._should_defer_project_timeouts() is True
    await project._check_for_timeout()
    assert project.finished is False

    client.emit("connected", {"network": "fast"})
    assert api._should_defer_project_timeouts() is False
    api._clear_authenticated_timer()


async def test_sync_rehydrates_untracked_projects_and_replays_completed_jobs() -> None:
    snapshot = {
        "activeProjects": [
            recovered_project(
                workerJobs=[
                    {
                        "imgID": "JOB-1",
                        "status": "jobStarted",
                        "performedSteps": 2,
                        "worker": {"name": "worker-a"},
                    }
                ]
            ),
            # LLM requests share the registry but are not media projects.
            {"id": "LLM-1", "jobType": "llm"},
        ],
        "unclaimedCompletedProjects": [
            recovered_project(
                id="PROJ-2",
                status="completed",
                workerJobs=[],
                completedWorkerJobs=[
                    {
                        "imgID": "JOB-2",
                        "status": "jobCompleted",
                        "performedSteps": 4,
                        "seedUsed": 11,
                        "resultUrl": "https://cdn.example/done.mp4",
                        "worker": {"name": "worker-b"},
                    }
                ],
            )
        ],
    }
    client = FakeClient(socket_responses={"/api/v1/artist/projects/sync": snapshot})
    api = ProjectsApi(client)

    synced: list[dict[str, Any]] = []
    active_recovered: list[Any] = []
    completed_recovered: list[Any] = []
    api.on("projectsSynced", synced.append)
    api.on("activeProjectsRecovered", active_recovered.append)
    api.on("completedProjectsRecovered", completed_recovered.append)

    result = await api.sync()

    assert client.socket.get_calls[0] == (
        "/api/v1/artist/projects/sync",
        {"appId": "app-self"},
    )
    assert [p["id"] for p in result["recoveredActive"]] == ["PROJ-1"]
    assert [p["id"] for p in result["recoveredCompleted"]] == ["PROJ-2"]
    assert result["reason"] == "manual"
    assert synced and synced[0]["reason"] == "manual"
    assert active_recovered and completed_recovered

    tracked = {p.id: p for p in api.tracked_projects}
    assert set(tracked) == {"PROJ-1", "PROJ-2"}
    assert tracked["PROJ-1"].recovered is True
    assert tracked["PROJ-1"].job("JOB-1") is not None

    finished = tracked["PROJ-2"]
    assert finished.result_urls == ["https://cdn.example/done.mp4"]
    assert result["recoveredCompleted"][0]["resultUrls"] == ["https://cdn.example/done.mp4"]

    # The sync route is read-only, so a second pass must not re-announce it.
    client.socket.responses["/api/v1/artist/projects/sync"] = {
        "activeProjects": [],
        "unclaimedCompletedProjects": [snapshot["unclaimedCompletedProjects"][0]],
    }
    again = await api.sync()
    assert again["recoveredCompleted"] == []


async def test_missing_tracked_projects_resolve_to_finished_active_or_lost() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    api._recovery_tuning["missing_project_attempts"] = 1
    api._recovery_tuning["missing_project_retry_seconds"] = 0
    api._recovery_tuning["recently_created_grace_seconds"] = 0

    lost = Project({"type": "image", "modelId": "m", "numberOfMedia": 1}, api)
    api._projects.append(lost)

    client.rest.responses.append(ApiError(404, {"message": "not found"}))
    client.socket.responses["/api/v1/artist/projects/active"] = {"projects": []}
    # The owner-scoped live lookup does not know it either.
    client.rest.responses.append(ApiError(404, {"message": "not found"}))

    errors: list[dict[str, Any]] = []
    api.on("project", lambda event: errors.append(event) if event["type"] == "error" else None)

    result = await api._reconcile(
        {"activeProjects": [], "unclaimedCompletedProjects": []}, "manual", 10**10
    )

    assert result["lost"] == [lost.id]
    assert errors and is_project_lost_error(errors[0]["error"])

    # A project the socket still lists is in flight, not lost.
    live = Project({"type": "image", "modelId": "m", "numberOfMedia": 1}, api)
    api._projects.append(live)
    client.rest.responses.append(ApiError(404, {"message": "not found"}))
    client.socket.responses["/api/v1/artist/projects/active"] = {"projects": [{"id": live.id}]}
    resolved = await api.resolve_missing([live.id])
    assert resolved[live.id] == {"state": "active"}

    # A transport error yields no verdict rather than a false "lost".
    client.rest.responses.append(ApiError(500, {"message": "boom"}))
    unknown = await api.resolve_missing(["OTHER"])
    assert unknown["OTHER"]["state"] == "unknown"


async def test_live_lookup_only_rescues_projects_the_socket_cannot_vouch_for() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    api._recovery_tuning["missing_project_attempts"] = 1
    api._recovery_tuning["missing_project_retry_seconds"] = 0
    # The socket's live list is unavailable, so only the live lookup can help.
    client.socket.responses["/api/v1/artist/projects/active"] = ApiError(503, {"message": "down"})
    jobs = {"workerJobs": [], "completedWorkerJobs": []}
    ids = ["QUEUED", "PROCESSING", "GONE", "ANON", "SETTLED", "MISMATCH"]
    client.rest.responses.extend([ApiError(404, {"message": "not found"})] * len(ids))
    client.rest.responses.extend(
        [
            {"data": {"project": {"id": "QUEUED", "status": "queued", "finished": False, **jobs}}},
            {
                "data": {
                    "project": {
                        "id": "PROCESSING",
                        "status": "processing",
                        "finished": False,
                        **jobs,
                    }
                }
            },
            ApiError(404, {"message": "not found"}),
            ApiError(401, {"message": "unauthorized"}),
            {
                "data": {
                    "project": {"id": "SETTLED", "status": "completed", "finished": True, **jobs}
                }
            },
            {
                "data": {
                    "project": {"id": "SOMEONE-ELSE", "status": "queued", "finished": False, **jobs}
                }
            },
        ]
    )

    resolved = await api.resolve_missing(ids)

    assert list(resolved) == ids, "results keep the caller's order"
    assert resolved["QUEUED"] == {"state": "active"}
    assert resolved["PROCESSING"] == {"state": "active"}
    assert resolved["GONE"]["state"] == "unknown"
    assert resolved["ANON"]["state"] == "unknown"
    assert resolved["SETTLED"]["state"] == "unknown"
    assert resolved["MISMATCH"]["state"] == "unknown"
    lookups = [call["path"] for call in client.rest.calls if call["path"].startswith("/v2/")]
    assert lookups == [f"/v2/projects/{project_id}" for project_id in ids]


async def test_a_project_the_socket_lists_is_not_looked_up_again() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    api._recovery_tuning["missing_project_attempts"] = 1
    client.rest.responses.append(ApiError(404, {"message": "not found"}))
    client.socket.responses["/api/v1/artist/projects/active"] = {"projects": [{"id": "LATE"}]}

    assert await api.resolve_missing(["LATE"]) == {"LATE": {"state": "active"}}
    assert [call["path"] for call in client.rest.calls] == ["/v1/projects/LATE"]


@pytest.mark.parametrize("status", ["failed", "canceled"])
async def test_missing_project_accepts_confirmed_terminal_status(status: str) -> None:
    snapshot = {"id": "P", "status": status, "finished": True}
    client = FakeClient(
        [ApiError(404, {}), {"data": {"project": snapshot}}],
        {"/api/v1/artist/projects/active": {"projects": []}},
    )
    api = ProjectsApi(client)

    assert await api.resolve_missing(["P"], attempts=1) == {
        "P": {"state": "terminal", "project": snapshot}
    }


@pytest.mark.parametrize(
    ("snapshot", "expected"),
    [
        ({"id": "P", "status": "completed", "finished": True}, "unknown"),
        # An answer that does not settle the project is not proof of absence.
        ({"id": "P", "status": "failed", "finished": False}, "unknown"),
        ({"id": "P", "status": "canceled", "finished": False}, "unknown"),
        ({"id": "OTHER", "status": "failed", "finished": True}, "unknown"),
        ({}, "unknown"),
        ({"id": "P", "status": "processing", "finished": False}, "active"),
    ],
)
async def test_missing_project_requires_matching_confirmed_terminal_status(
    snapshot: dict[str, Any], expected: str
) -> None:
    client = FakeClient(
        [ApiError(404, {}), {"data": {"project": snapshot}}],
        {"/api/v1/artist/projects/active": {"projects": []}},
    )
    api = ProjectsApi(client)
    assert (await api.resolve_missing(["P"], attempts=1))["P"]["state"] == expected


@pytest.mark.parametrize("status", ["failed", "canceled"])
@pytest.mark.parametrize("compact", [True, False])
async def test_terminal_recovery_settles_known_jobs_and_preserves_results(
    status: str, compact: bool
) -> None:
    client = FakeClient(socket_responses={"/api/v1/artist/projects/active": {"projects": []}})
    api = ProjectsApi(client)
    api._recovery_tuning["missing_project_attempts"] = 1
    api._recovery_tuning["recently_created_grace_seconds"] = 0
    project = Project({"type": "image", "modelId": "m", "numberOfMedia": 4}, api, id="P")
    api._projects.append(project)
    for index, job_status in enumerate(["completed", "pending", "initiating", "processing"]):
        job = project._add_job({"id": f"J{index}", "projectId": "P", "status": "pending"})
        job._update({"status": job_status})
    delivered = project.jobs[0]
    delivered._update({"resultUrl": "https://cdn.example/result.png"})
    project._update({"status": "processing"})
    job_events: list[dict[str, Any]] = []
    project_events: list[dict[str, Any]] = []
    api.on("job", job_events.append)
    api.on("project", project_events.append)
    waiting = asyncio.create_task(project.wait_for_completion())
    await asyncio.sleep(0)
    snapshot = {"id": "P", "status": status, "finished": True, "reason": "allJobsCompleted"}
    if compact:
        client.rest.responses.extend([ApiError(404, {}), {"data": {"project": snapshot}}])
    else:
        client.rest.responses.append(
            {
                "data": {
                    "project": {
                        **snapshot,
                        "status": "errored" if status == "failed" else "cancelled",
                    }
                }
            }
        )

    try:
        result = await api._reconcile({}, "manual", time.time() + 1)
        assert result["completed"] == ["P"]
        assert result["unverified"] == []
        assert project.status == status
        assert [job.status for job in project.jobs] == ["completed", status, status, status]
        assert project.result_urls == ["https://cdn.example/result.png"]
        assert all(job._runtime_timeout is None for job in project.jobs)
        assert project._timeout_handle is None
        assert [event["jobId"] for event in job_events] == ["J1", "J2", "J3"]
        expected_code = "genfailure" if status == "failed" else "artistCanceled"
        assert all(event["error"]["originalCode"] == expected_code for event in job_events)
        assert project_events[-1]["error"]["originalCode"] == expected_code
        with pytest.raises(ProjectError):
            await asyncio.wait_for(asyncio.shield(waiting), timeout=0.1)

        count = len(job_events)
        await api._reconcile({}, "manual", time.time() + 2)
        assert len(job_events) == count
        for job in project.jobs:
            client.socket.emit("jobError", {"jobID": "P", "imgID": job.id, "error": "late"})
        assert [job.status for job in project.jobs] == ["completed", status, status, status]
        assert project.result_urls == ["https://cdn.example/result.png"]
    finally:
        waiting.cancel()
        with contextlib.suppress(asyncio.CancelledError, ProjectError):
            await waiting
        if project._completion.done() and not project._completion.cancelled():
            project._completion.exception()
        stop_timers(api)
        for job in project.jobs:
            job._stop_runtime_timeout()


async def test_get_status_reads_the_live_lookup_and_get_keeps_its_v1_path() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    snapshot = {
        "id": "A/B",
        "status": "queued",
        "finished": False,
        "workerJobs": [],
        "completedWorkerJobs": [],
    }
    client.rest.responses.extend(
        [{"data": {"project": snapshot}}, ApiError(404, {"message": "not found"})]
    )

    assert await api.get_status("A/B") == snapshot
    assert api.getStatus == api.get_status
    with pytest.raises(ApiError):
        await api.get("A/B")
    assert [call["path"] for call in client.rest.calls] == [
        "/v2/projects/A%2FB",
        "/v1/projects/A%2FB",
    ]


async def test_list_projects_elsewhere_excludes_this_app_and_llm_requests() -> None:
    client = FakeClient(
        socket_responses={
            "/api/v1/artist/projects/sync": {
                "activeProjects": [
                    {"id": "MINE", "appId": "app-self"},
                    {"id": "OTHER", "appId": "app-other", "appSource": "sogni-web"},
                    {"id": "OTHER-LLM", "appId": "app-other", "jobType": "llm"},
                    {"id": "NO-APP-ID"},
                ]
            }
        }
    )
    api = ProjectsApi(client)

    elsewhere = await api.list_projects_elsewhere()

    assert [p["id"] for p in elsewhere] == ["OTHER"]
    assert client.socket.get_calls[0] == ("/api/v1/artist/projects/sync", None)


async def test_replay_never_downgrades_a_locally_finished_project() -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project({"type": "image", "modelId": "m", "numberOfMedia": 1}, api)
    api._projects.append(project)
    project._update({"status": "completed"})

    await api._replay_raw_project(project, recovered_project(status="active"), True)

    assert project.status == "completed"


@pytest.mark.parametrize(
    ("status", "expected"),
    [("cancelled", "canceled"), ("queued", "queued"), ("active", "queued")],
)
async def test_replayed_project_status_maps_onto_local_state(status: str, expected: str) -> None:
    client = FakeClient()
    api = ProjectsApi(client)
    project = Project({"type": "image", "modelId": "m", "numberOfMedia": 1}, api)
    api._projects.append(project)

    await api._replay_raw_project(project, recovered_project(status=status), True)

    assert project.status == expected
    # A cancelled project settles its completion future; consume it so the loop
    # does not report an unretrieved exception.
    if project._completion.done():
        with contextlib.suppress(Exception):
            project._completion.exception()


# Socket restarts (mirrors blocks 11-13 of sogni-client
# scripts/check-project-recovery.cjs).


def settle(project: Project) -> None:
    """Consume a failed project's completion so the loop reports nothing."""

    if project._completion.done():
        with contextlib.suppress(BaseException):
            project._completion.exception()


def restart_harness(
    socket_responses: dict[str, Any] | None = None,
) -> tuple[ProjectsApi, FakeClient, list[dict[str, Any]], list[dict[str, Any]]]:
    client = FakeClient(socket_responses=socket_responses)
    api = ProjectsApi(client)
    api._recovery_tuning.update(
        {
            "authenticated_grace_seconds": 0.02,
            "recently_created_grace_seconds": 0,
            "missing_project_attempts": 2,
            "missing_project_retry_seconds": 0.005,
        }
    )

    # An available empty live list confirms absence, as in the JS harness.
    async def no_live_list() -> list[str]:
        return []

    api._list_active_project_ids = no_live_list  # type: ignore[method-assign]
    project_events: list[dict[str, Any]] = []
    api.on("project", project_events.append)
    synced: list[dict[str, Any]] = []
    api.on("projectsSynced", synced.append)
    return api, client, project_events, synced


def track(api: ProjectsApi, *, started_seconds_ago: float = 60) -> Project:
    """Track a project the way ``create()`` does once the request is sent."""

    project = Project(
        {
            "type": "image",
            "modelId": "flux1-schnell-fp8",
            "numberOfMedia": 1,
            "positivePrompt": "a lighthouse at dusk",
            "steps": 4,
        },
        api,
    )
    project._data["startedAt"] = datetime.now(timezone.utc) - timedelta(seconds=started_seconds_ago)
    api._projects.append(project)
    return project


def stop_timers(api: ProjectsApi) -> None:
    api._clear_authenticated_timer()
    if api._recheck_timer is not None:
        api._recheck_timer.cancel()
        api._recheck_timer = None
    for project in api._projects:
        if project._timeout_handle is not None:
            project._timeout_handle.cancel()


@pytest.mark.parametrize(
    ("options", "code", "restore_during_send"),
    [
        ({}, 4081, False),
        ({}, 4103, False),
        ({}, 4007, False),
        ({"retain_failure_message": True}, 4103, False),
        ({"retain_failure_message": False}, 4081, False),
        ({"retain_failure_message": 1}, 4081, False),
        ({"retain_failure_message": True}, 4081, False),
        ({"retain_failure_message": True}, 4081, True),
        ({"retain_failure_message": True}, 4079, False),
        ({"retain_failure_message": True}, 4004, False),
        ({}, 4004, False),
    ],
)
async def test_create_retains_early_consent_and_opted_in_refusals(
    options, code, restore_during_send
) -> None:
    api, client, events, _ = restart_harness()
    api.get_model_options = AsyncMock(return_value={"type": "image"})
    message = (
        "Review the likeness agreement."
        if code == 4103
        else "This feature requires a subscription."
    )
    detail = (
        {
            "consentRequired": {
                "key": "seedance-2-5-uncensored",
                "version": 2,
                "modelId": "seedance-2-5-flash",
            }
        }
        if code == 4103
        else {}
    )
    opted_in = options.get("retain_failure_message") is True
    wire_detail = {"consentVerificationUnavailable": True} if code == 4007 else detail

    async def send(message_type, wire):
        assert message_type == "jobRequest"
        assert "retain_failure_message" not in wire
        assert "retainFailureMessage" not in wire["keyFrames"][0]
        if opted_in:
            assert wire["retainFailureMessage"] is True
        else:
            assert "retainFailureMessage" not in wire
        client.socket.emit(
            "jobError",
            {"jobID": wire["jobID"], "error": str(code), "error_message": message, **wire_detail},
        )
        if restore_during_send:
            await api._reconcile(
                {"activeProjects": [recovered_project(id=wire["jobID"])]}, "reconnect", time.time()
            )

    client.socket.send = send
    project = await api.create(
        type="image", model_id="flux", positive_prompt="Clouds", number_of_media=1, **options
    )
    try:
        error = {"code": code, "message": message, **detail}
        assert events == [{"type": "error", "projectId": project.id, "error": error}]
        assert api.tracked_projects == [project]
        if opted_in or code in {4103, 4007}:
            assert project.status == "failed"
            assert project.error == error
            assert project.recovered == restore_during_send
            with pytest.raises(ProjectError) as caught:
                await project.wait_for_completion()
            assert str(caught.value) == message
        else:
            assert project.status == "pending"
    finally:
        stop_timers(api)
        settle(project)


@pytest.mark.parametrize(
    ("reason", "failure", "expected"),
    [
        ("4081", {"message": "Subscription required."}, "Subscription required."),
        ("4081", {}, "4081"),
        ("4079", {"message": "Other failure details"}, "4079"),
    ],
)
async def test_recovered_refusal_message_reaches_project_and_jobs(
    reason, failure, expected
) -> None:
    api, client, events, _ = restart_harness()
    project = track(api)
    job = project._add_job({"id": "J", "status": "pending", "projectId": project.id})
    job_events = []
    api.on("job", job_events.append)
    snapshot = {
        "id": project.id,
        "reason": reason,
        "failure": failure,
        "status": "failed",
        "finished": True,
    }
    api.get = AsyncMock(side_effect=ApiError(404, {}))
    api.get_status = AsyncMock(return_value=snapshot)
    result = await api._reconcile({}, "reconnect", time.time())
    error = {"code": int(reason), "message": expected}
    assert result["completed"] == [project.id]
    assert project.error == job.error == events[-1]["error"] == job_events[-1]["error"] == error
    settle(project)

    restored = track(api)
    await restored._sync_to_server({**snapshot, "id": restored.id, "status": "errored"})
    assert restored.error == error
    settle(restored)
    stop_timers(api)


async def test_reference_preparation_does_not_consume_admission_grace() -> None:
    api, client, _events, _synced = restart_harness()
    api._recovery_tuning["recently_created_grace_seconds"] = 5
    api.get_model_options = AsyncMock(
        return_value={
            "type": "image",
            "sampler": {"allowed": [], "default": None},
            "scheduler": {"allowed": [], "default": None},
        }
    )

    async def prepare(project: Project, _data: Any, _request: Any) -> None:
        project._data["startedAt"] = datetime.now(timezone.utc) - timedelta(seconds=60)

    api._process_assets = prepare
    resolve = AsyncMock()
    api.resolve_missing = resolve
    project = await api.create(
        {
            "type": "image",
            "modelId": "flux1-schnell-fp8",
            "numberOfMedia": 1,
            "positivePrompt": "a lighthouse at dusk",
            "steps": 4,
        }
    )
    resolve.return_value = {project.id: {"state": "lost"}}
    try:
        snapshot = {"activeProjects": [], "unclaimedCompletedProjects": []}
        fresh = await api._reconcile(snapshot, "manual", time.time())
        assert fresh["lost"] == []
        assert not project.finished
        resolve.assert_not_awaited()
        assert client.rest.calls == []
        absent = await api._reconcile(snapshot, "manual", time.time() + 6)
        assert absent["lost"] == [project.id]
        resolve.assert_awaited_once()
    finally:
        stop_timers(api)
        settle(project)


async def test_a_recoverable_drop_defers_project_timeouts_too() -> None:
    # `connecting` (the socket-deploy path) is a recoverable drop;
    # `disconnected` is only emitted for terminal closes.
    api, client, _events, _synced = restart_harness()
    track(api)

    client.emit("connecting", {"network": "fast"})
    assert api._should_defer_project_timeouts() is True, "timeouts defer while reconnecting"
    client.emit("connected", {"network": "fast"})
    assert api._should_defer_project_timeouts() is False, "timeouts resume on reconnect"
    stop_timers(api)


@pytest.mark.parametrize(
    "lookup_error",
    [
        ApiError(503, {"message": "unavailable"}),
        ApiError(429, {"message": "rate limited", "retryAfter": 30}),
        ApiError(401, {"message": "unauthorized"}),
        ConnectionError("Load failed"),
    ],
)
async def test_inconclusive_final_lookup_keeps_generation_unverified(
    lookup_error: Exception,
) -> None:
    api, client, events, synced = restart_harness()
    project = track(api)
    api.get = AsyncMock(side_effect=ApiError(404, {"message": "not found"}))
    api.get_status = AsyncMock(side_effect=lookup_error)
    api._resend_undelivered = AsyncMock(return_value=True)

    resolved = await api.resolve_missing([project.id], attempts=1, delay_seconds=0)
    assert resolved[project.id]["state"] == "unknown"
    assert resolved[project.id]["error"] is lookup_error
    await api._reconcile({"activeProjects": [], "unclaimedCompletedProjects": []}, "manual", 10**10)
    assert synced[0]["unverified"] == [project.id]
    assert synced[0]["lost"] == []
    assert project.status == "pending"
    assert events == []
    api._resend_undelivered.assert_not_awaited()
    stop_timers(api)


async def test_a_404_with_unavailable_live_list_is_inconclusive() -> None:
    api, client, _events, _synced = restart_harness()
    project = track(api)
    api._list_active_project_ids = AsyncMock(return_value=None)
    api.get = AsyncMock(side_effect=ApiError(404, {}))
    api.get_status = AsyncMock(side_effect=ApiError(404, {}))
    api._resend_undelivered = AsyncMock(return_value=True)

    resolved = await api.resolve_missing([project.id], attempts=1, delay_seconds=0)
    assert resolved[project.id]["state"] == "unknown"
    api._resend_undelivered.assert_not_awaited()
    assert project.status == "pending"
    stop_timers(api)


@pytest.mark.parametrize("status", [503, 429, 401, None])
async def test_watchdog_does_not_cancel_an_inconclusive_generation(status: int | None) -> None:
    api, client, _events, _synced = restart_harness()
    project = track(api)
    api.get = AsyncMock(side_effect=ApiError(404, {}))
    error = (
        ApiError(status, {"message": "unavailable"}) if status else ConnectionError("Load failed")
    )
    api.get_status = AsyncMock(side_effect=error)
    api._notify_project_timed_out = AsyncMock()
    project._failed_sync_attempts = 2
    for _ in range(5):
        project._last_updated = datetime.now(timezone.utc) - timedelta(minutes=3)
        await project._check_for_timeout()
    assert project.status == "pending"
    assert project._failed_sync_attempts == 0
    assert api.get_status.await_count == 5
    api._notify_project_timed_out.assert_not_awaited()
    stop_timers(api)


@pytest.mark.parametrize("status", ["queued", "failed", "canceled"])
async def test_watchdog_applies_compact_lookup_without_erasing_settings(status: str) -> None:
    api, client, _events, _synced = restart_harness()
    project = track(api)
    params = dict(project.params)
    api.get = AsyncMock(side_effect=ApiError(404, {}))
    api.get_status = AsyncMock(
        return_value={
            "id": project.id,
            "status": status,
            "finished": status != "queued",
            "workerJobs": [],
            "completedWorkerJobs": [],
        }
    )
    api._notify_project_timed_out = AsyncMock()
    project._last_updated = datetime.now(timezone.utc) - timedelta(minutes=3)
    await project._check_for_timeout()
    assert project.status == ("pending" if status == "queued" else status)
    assert project.params == params
    assert api.get.await_count == 1
    api._notify_project_timed_out.assert_not_awaited()
    stop_timers(api)


async def test_watchdog_check_cut_short_by_closing_the_client_is_not_a_failed_sync() -> None:
    api, client, _events, _synced = restart_harness()
    project = track(api)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def lookup(_project_id: str) -> dict[str, Any]:
        entered.set()
        await release.wait()
        # How the transport ends a request that outlives its client.
        raise RequestSessionError(CLIENT_CLOSED_MESSAGE, "clientClosed")

    api.get = AsyncMock(side_effect=lookup)
    api._notify_project_timed_out = AsyncMock()
    project._failed_sync_attempts = 2
    # The elapsed watchdog timer clears its handle before the check runs.
    project._timeout_handle.cancel()
    project._timeout_handle = None
    project._last_updated = datetime.now(timezone.utc) - timedelta(minutes=3)
    check = asyncio.create_task(project._check_for_timeout())
    await entered.wait()
    client.emit("closed", None)
    release.set()
    await check
    # No strike reset and no new watchdog: the project has no owner left.
    assert project._failed_sync_attempts == 2
    assert project._timeout_handle is None
    assert project.status == "pending"
    api._notify_project_timed_out.assert_not_awaited()
    stop_timers(api)


async def test_live_completion_wins_delayed_watchdog_absence() -> None:
    api, client, _events, _synced = restart_harness()
    project = track(api)
    api.get = AsyncMock(side_effect=ApiError(404, {}))
    api._notify_project_timed_out = AsyncMock()

    async def lookup(_project_id: str) -> dict[str, Any]:
        project._update({"status": "completed"})
        raise ApiError(404, {})

    api.get_status = AsyncMock(side_effect=lookup)
    project._failed_sync_attempts = 2
    project._last_updated = datetime.now(timezone.utc) - timedelta(minutes=3)
    await project._check_for_timeout()
    assert project.status == "completed"
    api._notify_project_timed_out.assert_not_awaited()
    stop_timers(api)


async def test_chat_startup_frames_do_not_emit_media_jobs() -> None:
    api, client, _events, _synced = restart_harness()
    chat = ChatApi(client, api)
    media_events: list[dict[str, Any]] = []
    chat_states: list[dict[str, Any]] = []
    api.on("job", media_events.append)
    chat.on("jobState", chat_states.append)
    stream = await chat.completions.create(
        model="model-1", messages=[{"role": "user", "content": "hello"}], stream=True
    )
    job_id = stream.job_id
    client.socket.emit("jobState", {"type": "initiatingModel", "jobID": job_id})
    client.socket.emit(
        "jobState", {"type": "jobStarted", "jobID": job_id, "workerName": "chat-worker"}
    )
    client.socket.emit(
        "jobState", {"type": "jobStarted", "jobID": "OTHER-TAB-CHAT", "workerName": "chat-worker"}
    )
    assert [state["type"] for state in chat_states] == ["initiatingModel", "jobStarted"]
    assert media_events == []
    client.socket.emit("jobTokens", {"jobID": job_id, "content": "hello"})
    client.socket.emit("llmJobResult", {"jobID": job_id, "timeTaken": 1})
    assert stream.final_result["content"] == "hello"
    assert stream.final_result["workerName"] == "chat-worker"

    project = track(api)
    for kind in ("initiatingModel", "jobStarted"):
        client.socket.emit(
            "jobState",
            {"type": kind, "jobID": project.id, "imgID": "IMG-START", "workerName": "media-worker"},
        )
    assert len(project.jobs) == 1
    assert project.jobs[0].id == "IMG-START"
    assert project.jobs[0].status == "processing"
    client.socket.emit(
        "jobState",
        {
            "type": "jobStarted",
            "jobID": "UNTRACKED-MEDIA",
            "imgID": "IMG-UNTRACKED",
            "workerName": "media-worker",
        },
    )
    assert len(media_events) == 3
    assert media_events[-1]["jobId"] == "IMG-UNTRACKED"
    stop_timers(api)


async def test_a_request_refused_while_the_socket_restarts_is_resubmitted_once() -> None:
    # A request refused while the socket restarts (jobError 1001, no imgID) is
    # not a failure: it is sent again, unchanged, on the next connection.
    api, client, events, _synced = restart_harness()
    project = track(api)
    request = {"jobID": project.id, "keyFrames": [{"modelID": "flux1-schnell-fp8"}]}
    api._unadmitted_requests[project.id] = request
    refusal = {
        "jobID": project.id,
        "isFromWorker": False,
        "error": "1001",
        "error_message": "Server is restarting",
    }

    client.socket.emit("jobError", refusal)

    assert project.status == "pending", "a refusal during restart does not fail the project"
    assert client.socket.sent == [], "nothing is written into the closing socket"
    # Until it is re-sent, a reconcile does not judge it missing (no lookup).
    result = await api._reconcile(
        {"activeProjects": [], "unclaimedCompletedProjects": []}, "manual", time.time()
    )
    assert result["lost"] == [] and client.rest.calls == []
    assert api._recheck_timer is None

    client.emit("connecting", {"network": "fast"})
    client.emit("connected", {"network": "fast"})
    await asyncio.sleep(0.01)

    assert client.socket.sent == [{"type": "jobRequest", "data": request}], "resubmitted once"
    assert [e for e in events if e["type"] == "error"] == [], "no error surfaced"
    assert project.id not in api._awaiting_resubmit
    assert project.id not in api._unadmitted_requests, "the one resubmission is used"
    assert api._recheck_timer is not None, "the re-sent project is re-checked after its grace"

    # A second refusal is not retried again: it surfaces.
    client.socket.emit("jobError", refusal)
    assert project.status == "failed", "a request with nothing left to resubmit fails"
    assert project.error == {"code": 1001, "message": "Server is restarting"}
    settle(project)
    stop_timers(api)


async def test_a_project_too_new_to_judge_is_rechecked_after_its_grace() -> None:
    # A project too new to judge at the reconnect sync is re-checked once the
    # grace ends, instead of waiting minutes for the staleness watchdog.
    api, client, events, synced = restart_harness(
        socket_responses={
            "/api/v1/artist/projects/sync": {"activeProjects": [], "unclaimedCompletedProjects": []}
        }
    )
    api._recovery_tuning["recently_created_grace_seconds"] = 0.04
    project = track(api, started_seconds_ago=0)
    # The recheck's lookups: two REST attempts, then the owner-scoped live lookup.
    client.rest.responses.extend([ApiError(404, {"message": "not found"})] * 3)

    client.emit("connected", {"network": "fast"})
    client.socket.emit(
        "authenticated",
        {"clientType": "artist", "activeProjects": [], "unclaimedCompletedProjects": []},
    )
    await asyncio.sleep(0.02)
    assert len(synced) == 1
    assert synced[0]["lost"] == [], "too new to judge on the first sync"

    await asyncio.sleep(0.4)
    recheck = next((r for r in synced if r["reason"] == "recheck"), None)
    assert recheck is not None, "a recheck sync ran after the grace"
    assert recheck["lost"] == [project.id], "the recheck resolves it"
    # A lost verdict fails the project, as in the JS SDK.
    assert project.status == "failed"
    assert is_project_lost_error(project.error)
    assert [e["projectId"] for e in events if e["type"] == "error"] == [project.id]
    settle(project)
    stop_timers(api)


@pytest.mark.parametrize("dropped", [True, False])
async def test_a_request_lost_to_a_socket_drop_is_resent_once(dropped: bool) -> None:
    # A request written on a connection that dropped before the server read it
    # is unknown everywhere after the reconnect. It is sent again, once, instead
    # of failing as lost; a second disappearance does fail. With no drop in
    # between, absence still means lost and nothing is resent.
    api, client, _events, _synced = restart_harness()
    project = track(api)
    request = {"jobID": project.id, "keyFrames": [{"modelID": "flux1-schnell-fp8"}]}
    # What create() records once the send completes.
    api._unadmitted_requests[project.id] = request
    api._sent_on_generation[project.id] = api._transport_generation
    if dropped:
        client.emit("connecting", {"network": "fast"})
        client.emit("connected", {"network": "fast"})
        api._clear_authenticated_timer()
    # Two REST attempts, then the owner-scoped live lookup, all empty.
    client.rest.responses.extend([ApiError(404, {"message": "not found"})] * 3)

    first = await api.resolve_missing([project.id])

    if not dropped:
        assert first[project.id] == {"state": "lost"}
        assert client.socket.sent == [], "no drop: nothing is resent"
        stop_timers(api)
        return
    assert first[project.id] == {"state": "active"}, "a dropped request is not lost"
    assert client.socket.sent == [{"type": "jobRequest", "data": request}], "resent once"
    assert api._recheck_timer is not None, "the resent project is re-checked after its grace"

    client.rest.responses.extend([ApiError(404, {"message": "not found"})] * 3)
    second = await api.resolve_missing([project.id])
    assert second[project.id] == {"state": "lost"}, "a resent request that vanishes is lost"
    assert len(client.socket.sent) == 1, "only one resend per project"
    stop_timers(api)


# Submission recovery from JS SDK 5.91.1 and 5.91.2 (sogni-client
# scripts/check-project-recovery.cjs and check-project-admission-recovery.cjs).


async def test_a_restart_refusal_during_submission_is_sent_once_more() -> None:
    # A 1001 refusal that reaches the SDK before create() tracks the project means
    # it was never admitted: the project stays pending and recovery sends it again.
    # This socket fake has no connection tracking, so the resend is immediate;
    # on the SDK's own socket an opted-in request first waits out the admission
    # window (tests/test_admission_recovery.py).
    api, client, events, _ = restart_harness()
    api.get_model_options = AsyncMock(return_value={"type": "image"})
    sends: list[dict[str, Any]] = []

    async def send(message_type: str, wire: dict[str, Any]) -> None:
        sends.append(wire)
        if len(sends) == 1:
            client.socket.emit(
                "jobError",
                {"jobID": wire["jobID"], "error": "1001", "error_message": "Server restarting"},
            )

    client.socket.send = send
    project = await api.create(
        type="image",
        model_id="flux",
        positive_prompt="Clouds",
        number_of_media=1,
        retain_failure_message=True,
    )
    try:
        assert project.status == "pending"
        assert project.error is None
        assert api._recheck_timer is not None, "recovery looks at it after the grace"
        assert await api._resend_undelivered(project.id) is True
        assert len(sends) == 2 and sends[1] is sends[0], "the same request, once more"
        assert await api._resend_undelivered(project.id) is False
        assert len(sends) == 2
    finally:
        stop_timers(api)
        settle(project)


async def test_a_restart_refusal_after_a_recovery_resend_fails_the_project() -> None:
    api, client, events, _ = restart_harness()
    project = track(api)
    request = {"jobID": project.id, "keyFrames": [{"modelID": "flux1-schnell-fp8"}]}
    api._unadmitted_requests[project.id] = request
    api._sent_on_generation[project.id] = api._transport_generation
    client.emit("connecting", {"network": "fast"})
    client.emit("connected", {"network": "fast"})
    api._clear_authenticated_timer()
    client.rest.responses.extend([ApiError(404, {"message": "not found"})] * 3)
    assert (await api.resolve_missing([project.id]))[project.id] == {"state": "active"}
    assert len(client.socket.sent) == 1

    client.socket.emit(
        "jobError", {"jobID": project.id, "error": "1001", "error_message": "Server restarting"}
    )
    client.emit("connected", {"network": "fast"})
    await asyncio.sleep(0.02)
    try:
        assert project.status == "failed", "the retry already used the one resubmission"
        assert project.error == {"code": 1001, "message": "Server restarting"}
        assert len(client.socket.sent) == 1, "a restart refusal cannot cause a third write"
    finally:
        stop_timers(api)
        settle(project)


@pytest.mark.parametrize(
    ("event", "data"),
    [
        ("jobProgress", {"imgID": "IMG", "progress": 0.5}),
        ("jobETA", {"imgID": "IMG", "etaSeconds": 4}),
        ("jobResult", {"imgID": "IMG", "userCanceled": True}),
        ("projectQueue", {"position": 2}),
        ("jobRetry", {"imgID": "IMG", "jobIndex": 0}),
    ],
)
async def test_any_server_frame_for_a_request_acknowledges_it(event: str, data: Any) -> None:
    # Once the server has mentioned a request, it was admitted: it can never be
    # resent, whatever happens to the connection afterwards.
    api, client, _events, _ = restart_harness()
    api._unadmitted_requests["P-ACK"] = {"jobID": "P-ACK"}
    api._sent_on_generation["P-ACK"] = -1
    client.socket.emit(event, {"jobID": "P-ACK", **data})
    await asyncio.sleep(0)
    try:
        assert "P-ACK" not in api._unadmitted_requests
        assert await api._resend_undelivered("P-ACK") is False
        assert client.socket.sent == []
    finally:
        for task in tuple(api._background_tasks):
            task.cancel()
        stop_timers(api)


@pytest.mark.parametrize("known_by", ["record", "live list", "status lookup"])
async def test_an_affirmative_lookup_rules_out_a_later_resend(known_by: str) -> None:
    client = FakeClient(socket_responses={"/api/v1/artist/projects/active": {"projects": []}})
    api = ProjectsApi(client)
    api._recovery_tuning.update(
        {"missing_project_attempts": 1, "recently_created_grace_seconds": 0}
    )
    project = track(api)
    request = {"jobID": project.id, "keyFrames": [{"modelID": "flux1-schnell-fp8"}]}
    api._unadmitted_requests[project.id] = request
    api._sent_on_generation[project.id] = -1
    try:
        if known_by == "record":
            client.rest.responses.append({"data": {"project": {"id": project.id}}})
            assert (await api.resolve_missing([project.id]))[project.id]["state"] == "finished"
        elif known_by == "live list":
            client.rest.responses.append(ApiError(404, {}))
            client.socket.responses["/api/v1/artist/projects/active"] = {
                "projects": [{"id": project.id}]
            }
            assert await api.resolve_missing([project.id]) == {project.id: {"state": "active"}}
            client.socket.responses["/api/v1/artist/projects/active"] = {"projects": []}
        else:
            client.rest.responses.append(ApiError(404, {}))
            client.rest.responses.append(
                {"data": {"project": {"id": project.id, "status": "queued", "finished": False}}}
            )
            assert await api.resolve_missing([project.id]) == {project.id: {"state": "active"}}
        assert project.id not in api._unadmitted_requests
        # A later pass that finds nothing cannot replay an admitted request.
        client.emit("connecting", {"network": "fast"})
        client.emit("connected", {"network": "fast"})
        api._clear_authenticated_timer()
        client.rest.responses.extend([ApiError(404, {})] * 2)
        assert await api.resolve_missing([project.id]) == {project.id: {"state": "lost"}}
        assert client.socket.sent == []
    finally:
        stop_timers(api)


async def test_a_completed_project_in_the_snapshot_acknowledges_its_request() -> None:
    api, _client, _events, _ = restart_harness()
    completed = recovered_project(id="DONE", status="completed")
    snapshot = {"activeProjects": [], "unclaimedCompletedProjects": [completed]}
    try:
        await api._reconcile(snapshot, "manual", 0)
        # Listed again by a later snapshot, after its request was recorded.
        api._unadmitted_requests["DONE"] = {"jobID": "DONE"}
        await api._reconcile(snapshot, "manual", 0)
        assert "DONE" not in api._unadmitted_requests
    finally:
        stop_timers(api)


async def test_a_request_acknowledged_during_the_lookups_is_active_not_resent() -> None:
    api, client, _events, _ = restart_harness()
    project = track(api)
    api._unadmitted_requests[project.id] = {"jobID": project.id}
    api._sent_on_generation[project.id] = -1

    async def absent(_project_id: str) -> dict[str, Any]:
        # A live frame lands while the REST lookups are in flight.
        client.socket.emit("jobState", {"jobID": project.id, "type": "queued"})
        raise ApiError(404, {})

    api.get = absent  # type: ignore[method-assign]
    api.get_status = AsyncMock(side_effect=ApiError(404, {}))
    try:
        assert await api.resolve_missing([project.id], attempts=1) == {
            project.id: {"state": "active"}
        }
        assert client.socket.sent == []
    finally:
        stop_timers(api)


async def test_an_incomplete_live_list_is_unknown_not_empty() -> None:
    client = FakeClient(
        socket_responses={
            "/api/v1/artist/projects/active": {"projects": [{"id": "A"}, {"name": "no id"}]}
        }
    )
    api = ProjectsApi(client)
    assert await api._list_active_project_ids() is None


async def test_an_earlier_recheck_is_never_pushed_back() -> None:
    api, _client, _events, _ = restart_harness()
    try:
        api._schedule_recheck(0.05)
        first = api._recheck_timer
        assert first is not None
        api._schedule_recheck(10)
        assert api._recheck_timer is first, "a later request keeps the earlier recheck"
        api._schedule_recheck(0.01)
        assert api._recheck_timer is not None and api._recheck_timer.when() < first.when()
        assert first.cancelled()
    finally:
        stop_timers(api)


async def test_the_recheck_runs_when_the_first_deferred_project_can_be_judged() -> None:
    api, _client, _events, _ = restart_harness()
    api._recovery_tuning["recently_created_grace_seconds"] = 5
    loop = asyncio.get_running_loop()
    newer = track(api, started_seconds_ago=0)
    older = track(api, started_seconds_ago=0)
    api._submitted_at[newer.id] = time.time()
    api._submitted_at[older.id] = time.time() - 3
    try:
        result = await api._reconcile(
            {"activeProjects": [], "unclaimedCompletedProjects": []}, "manual", time.time()
        )
        assert result["lost"] == []
        assert api._recheck_timer is not None
        assert api._recheck_timer.when() - loop.time() < 3, "judged as soon as the older can be"
    finally:
        stop_timers(api)
