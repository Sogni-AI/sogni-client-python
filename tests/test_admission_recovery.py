"""Recovery of opted-in submissions the server never admitted.

Mirrors the standalone-socket scenarios of sogni-client
scripts/check-project-admission-recovery.cjs against a local WebSocket server.
The JS file's shared-socket scenarios cover browser tabs forwarding writes to
each other, which a Python client does not have.

A request sent with ``retain_failure_message=True`` is tied to the
authenticated connection that wrote it. When the server still knows nothing of
it after the admission window, the SDK retires that connection, confirms the
absence again on the replacement, and only then sends the identical request
once more.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock

import pytest
from websockets.asyncio.server import ServerConnection, serve
from websockets.protocol import State

from sogni_client.errors import ApiError
from sogni_client.projects import ProjectsApi
from sogni_client.transport import ApiClient
from sogni_client.utils import b64_json_decode, b64_json_encode

PARAMS = {
    "type": "image",
    "model_id": "flux1-schnell-fp8",
    "positive_prompt": "a lighthouse at dusk",
    "number_of_media": 1,
    "steps": 4,
    "retain_failure_message": True,
}
ACTIVE = "/api/v1/artist/projects/active"


def frame(message_type: str, data: Any) -> str:
    return json.dumps({"type": message_type, "data": b64_json_encode(data)})


class AdmissionServer:
    """Records jobRequests. By default a received request is live at once."""

    def __init__(
        self,
        on_request: Callable[[dict[str, Any], ServerConnection], Awaitable[None]] | None = None,
    ) -> None:
        self.on_request = on_request
        self.received: list[dict[str, Any]] = []
        self.peers: list[ServerConnection] = []
        self.live: set[str] = set()
        self.state: dict[str, Any] = {"activeProjects": [], "unclaimedCompletedProjects": []}
        self._server: Any = None

    async def __aenter__(self) -> AdmissionServer:
        self._server = await serve(self._handle, "127.0.0.1", 0)
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        self._server.close()
        await self._server.wait_closed()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def _handle(self, ws: ServerConnection) -> None:
        self.peers.append(ws)
        await ws.send(frame("authenticated", {"clientType": "artist", **self.state}))
        async for raw in ws:
            message = json.loads(raw)
            if message["type"] != "jobRequest":
                continue
            request = json.loads(base64.b64decode(message["data"]))
            self.received.append(request)
            if self.on_request is not None:
                await self.on_request(request, ws)
            else:
                self.live.add(request["jobID"])


class Session:
    def __init__(self, client: ApiClient, api: ProjectsApi) -> None:
        self.client = client
        self.api = api
        self.lookups: list[str] = []
        self.socket_gets: list[str] = []


class _NoHttp:
    async def aclose(self) -> None:
        pass


async def open_session(server: AdmissionServer) -> Session:
    client = ApiClient(
        base_url="https://api.sogni.ai",
        socket_url=server.url,
        app_id="admission-test",
        network="fast",
        auth_type="apiKey",
        http_client=_NoHttp(),  # type: ignore[arg-type]
        socket_http_client=_NoHttp(),  # type: ignore[arg-type]
    )
    api = ProjectsApi(client)
    api._recovery_tuning.update(
        {
            "authenticated_grace_seconds": 0.04,
            "recently_created_grace_seconds": 0.01,
            "admission_confirmation_seconds": 0.08,
            "missing_project_attempts": 1,
            "missing_project_retry_seconds": 0,
        }
    )
    api.get_model_options = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "type": "image",
            "sampler": {"allowed": [], "default": None},
            "scheduler": {"allowed": [], "default": None},
        }
    )
    session = Session(client, api)

    async def socket_get(path: str, params: dict[str, Any] | None = None) -> Any:
        session.socket_gets.append(path)
        if path.endswith("/sync"):
            return dict(server.state)
        assert path == ACTIVE
        return {"projects": [{"id": project_id} for project_id in server.live]}

    async def rest_get(path: str, params: dict[str, Any] | None = None) -> Any:
        session.lookups.append(path)
        raise ApiError(404, {"message": "not found"})

    client.socket.get = socket_get  # type: ignore[method-assign]
    client.rest.get = rest_get  # type: ignore[method-assign]
    authenticated = asyncio.get_running_loop().create_future()
    client.socket.once("authenticated", lambda data: authenticated.set_result(data))
    await client.auth.authenticate("key")
    await asyncio.wait_for(authenticated, 2)
    return session


async def close_session(session: Session) -> None:
    api = session.api
    api._clear_authenticated_timer()
    if api._recheck_timer is not None:
        api._recheck_timer.cancel()
    for task in tuple(api._background_tasks):
        task.cancel()
    projects = list(api._projects)
    await session.client.aclose()
    for project in projects:
        if project._timeout_handle is not None:
            project._timeout_handle.cancel()
        if project._completion.done():
            with contextlib.suppress(BaseException):
                project._completion.exception()


def drop_writes(session: Session) -> list[dict[str, Any]]:
    """The open socket accepts writes that never reach the server."""

    physical = session.client.socket._socket
    writes: list[dict[str, Any]] = []

    async def swallow(message: str) -> None:
        envelope = json.loads(message)
        if envelope["type"] == "jobRequest":
            writes.append(b64_json_decode(envelope["data"]))

    physical.send = swallow
    return writes


async def wait_for(predicate: Callable[[], bool], description: str, polls: int = 400) -> None:
    """Poll every 10 ms, for up to four seconds by default."""

    for _ in range(polls):
        if predicate():
            return
        await asyncio.sleep(0.01)
    assert predicate(), description


@pytest.fixture(autouse=True)
def fast_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sogni_client.transport.WS_RECONNECT_BASE_DELAY", 0.01)


async def test_a_missing_request_is_resubmitted_once_on_a_replacement_connection() -> None:
    async with AdmissionServer() as server:
        session = await open_session(server)
        api = session.api
        try:
            writes = drop_writes(session)
            project = await api.create(PARAMS)
            assert len(writes) == 1, "the open socket accepted the write"
            assert server.received == []
            await asyncio.sleep(0.025)
            await api.sync()
            assert not project.finished, "the first absence keeps the project pending"
            await wait_for(lambda: len(server.received) == 1, "server received the recovery write")
            assert server.received == writes, "the identical request"
            assert len(server.peers) == 2, "exactly one replacement connection"
            assert f"/v2/projects/{project.id}" in session.lookups

            server.live.clear()  # even a second disappearance cannot trigger a third write
            await asyncio.sleep(0.02)
            await asyncio.gather(
                api.resolve_missing([project.id]), api.resolve_missing([project.id])
            )
            assert len(server.received) == 1
            assert len(server.peers) == 2
        finally:
            await close_session(session)


@pytest.mark.parametrize("known_by", ["live list", "status lookup", "invalid status response"])
async def test_a_known_request_never_replaces_its_socket_or_repeats_its_write(
    known_by: str,
) -> None:
    async with AdmissionServer() as server:
        session = await open_session(server)
        api, client = session.api, session.client
        try:
            project = await api.create(PARAMS)
            await wait_for(lambda: len(server.received) == 1, "original reached the server")
            if known_by != "live list":
                server.live.clear()
                api.get_status = AsyncMock(  # type: ignore[method-assign]
                    return_value={"id": project.id, "status": "queued", "finished": False}
                    if known_by == "status lookup"
                    else {}
                )
            await asyncio.sleep(0.02)
            result = await api.sync()
            assert result["lost"] == []
            verdict = "unverified" if known_by == "invalid status response" else "active"
            assert result[verdict] == [project.id]
            assert len(server.peers) == 1
            if known_by != "invalid status response":
                server.live.clear()
                api.get_status = AsyncMock(side_effect=ApiError(404, {}))  # type: ignore[method-assign]
                # A later pass sees a transport loss and no server record. The
                # earlier affirmative lookup still rules out a replay.
                client.emit("connecting", {"network": "fast"})
                client.emit("connected", {"network": "fast"})
                gone = await api.resolve_missing([project.id])
                assert gone[project.id]["state"] == "lost", "no longer eligible for retry"
                assert len(server.peers) == 1
            assert len(server.received) == 1
        finally:
            await close_session(session)


async def test_an_admission_found_on_the_replacement_connection_cancels_the_retry() -> None:
    async with AdmissionServer() as server:
        session = await open_session(server)
        api, socket = session.api, session.client.socket
        try:
            writes = drop_writes(session)
            project = await api.create(PARAMS)
            await asyncio.sleep(0.02)
            loop = asyncio.get_running_loop()
            closing, ready = loop.create_future(), loop.create_future()
            socket.once("disconnected", lambda data: closing.set_result(data))
            socket.once("authenticated", lambda data: ready.set_result(data))
            await api.sync()
            assert project.finished is False
            await asyncio.wait_for(closing, 2)
            # The original reached admission after all.
            server.live.add(project.id)
            await asyncio.wait_for(ready, 2)
            await api.sync()
            assert len(server.peers) == 2
            assert len(writes) == 1
            assert server.received == [], "nothing written on the replacement"
        finally:
            await close_session(session)


async def test_a_slow_admission_becomes_visible_without_a_duplicate_write() -> None:
    async def admit_later(_request: dict[str, Any], _ws: ServerConnection) -> None:
        return None

    async with AdmissionServer(admit_later) as server:
        session = await open_session(server)
        api, client = session.api, session.client
        try:
            project = await api.create(PARAMS)
            await wait_for(lambda: len(server.received) == 1, "the server received the original")
            await asyncio.sleep(0.02)
            await api.sync()
            assert client.socket._socket.state is State.OPEN, "the healthy writer stays open"
            reads = len(session.lookups) + len(session.socket_gets)
            assert (await api.sync())["active"] == [project.id], "callers can skip a lookup"
            assert len(session.lookups) + len(session.socket_gets) == reads + 1, "snapshot only"
            project._last_updated = datetime(1970, 1, 1, tzinfo=timezone.utc)
            await project._check_for_timeout()
            assert len(session.lookups) + len(session.socket_gets) == reads + 1, (
                "the watchdog waits for the confirmation"
            )
            server.live.add(project.id)
            await wait_for(
                lambda: session.socket_gets.count(ACTIVE) == 2,
                "the scheduled confirmation checked the live list",
            )
            async with api._sync_lock:
                pass
            assert client.auth.is_authenticated is True
            assert project.finished is False
            assert len(server.peers) == 1
            assert [request["jobID"] for request in server.received] == [project.id]
        finally:
            await close_session(session)


async def test_a_duplicate_recovery_write_reconnects_and_keeps_the_session() -> None:
    accepted: set[str] = set()
    duplicates: list[str] = []
    server = AdmissionServer()

    async def admit_once(request: dict[str, Any], ws: ServerConnection) -> None:
        if request["jobID"] in accepted:
            duplicates.append(request["jobID"])
            server.state["activeProjects"] = [
                {
                    "id": request["jobID"],
                    "appId": "admission-test",
                    "modelType": "image",
                    "status": "active",
                    "workerJobs": [],
                    "completedWorkerJobs": [],
                }
            ]
            await ws.close(4037, "Project ID already used")
        accepted.add(request["jobID"])

    server.on_request = admit_once
    async with server:
        session = await open_session(server)
        api, client = session.api, session.client
        try:
            project = await api.create(PARAMS)
            recovered = asyncio.get_running_loop().create_future()

            def on_synced(result: dict[str, Any]) -> None:
                listed = [item["id"] for item in result["snapshot"]["activeProjects"]]
                if result["reason"] == "authenticated" and project.id in listed:
                    if not recovered.done():
                        recovered.set_result(project.id in result["active"])

            api.on("projectsSynced", on_synced)
            await asyncio.sleep(0.02)
            await api.sync()
            assert await asyncio.wait_for(recovered, 4) is True, "recovered from the snapshot"
            assert duplicates == [project.id]
            assert len(server.peers) == 3
            assert [request["jobID"] for request in server.received] == [project.id] * 2
            assert client.auth.is_authenticated is True
            assert project.finished is False

            # The newest socket never wrote a recovery request.
            await server.peers[2].close(4037, "Project ID already used")
            await wait_for(
                lambda: not client.auth.is_authenticated,
                "an unrelated duplicate still ends the session",
            )
        finally:
            await close_session(session)


async def test_a_wrapped_socket_send_still_carries_every_job_request() -> None:
    # Apps and tests wrap `socket.send`; the SDK's own writes still go through it.
    async with AdmissionServer() as server:
        session = await open_session(server)
        api, socket = session.api, session.client.socket
        seen: list[str] = []
        original = socket.send

        async def logging_send(message_type: str, data: Any) -> None:
            seen.append(message_type)
            await original(message_type, data)

        socket.send = logging_send  # type: ignore[method-assign]
        try:
            project = await api.create(PARAMS)
            assert seen == ["jobRequest"]
            assert api._submission_connections[project.id] == socket._admission_connection
        finally:
            await close_session(session)


async def test_a_request_settled_during_its_write_leaves_no_recovery_state() -> None:
    async with AdmissionServer() as server:
        session = await open_session(server)
        api, socket = session.api, session.client.socket
        original = socket.send

        async def settle_then_send(message_type: str, data: Any) -> None:
            # What a finishing project does while the write is in flight.
            api._forget_submission(data["jobID"])
            await original(message_type, data)

        socket.send = settle_then_send  # type: ignore[method-assign]
        try:
            project = await api.create(PARAMS)
            assert project.id not in api._submission_connections
            assert socket._job_write_receipts == {}
        finally:
            await close_session(session)
