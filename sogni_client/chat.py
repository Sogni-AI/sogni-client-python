"""Socket chat, hosted chat, durable chat runs, and tool helpers."""

from __future__ import annotations

import asyncio
import base64
import binascii
import ipaddress
import json
import os
import re
import socket
from collections.abc import AsyncIterator, Mapping
from copy import deepcopy
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpcore
import httpx

from .attribution import workload_attribution_to_wire_fields
from .errors import ApiError, ChatJobError, extract_chat_job_error_fields
from .events import EventEmitter
from .ming_layers import MING_LAYER_MODEL_ID
from .projects import (
    HAPPYHORSE_RETIRED_MESSAGE,
    ProjectsApi,
    _validate_ming_image_size,
)
from .transport import SWITCH_CONNECTION, ApiClient
from .utils import (
    KANDINSKY_IMAGESR2_MODEL_ID,
    MING_IMAGE_DESIGN_MODEL_ID,
    MOSS_IMAGE_STEPPE_2X_MODEL_ID,
    SEEDREAM_5_5_MODEL_ID,
    SEEDREAM_5_5_UNCENSORED_MODEL_ID,
    SEEDREAM_5_PRO_MODEL_ID,
    SEEDREAM_5_PRO_UNCENSORED_MODEL_ID,
    _is_finite_number,
    _is_safe_integer,
    is_happywan_model,
    is_minimax_h3_model,
    is_minimax_h3_prism_model,
    is_minimax_h3_reference_model,
    is_minimax_h3_singularity_v3_model,
    is_pixverse_model,
    is_seedance26_model,
    is_seedream_model,
    is_wan3_model,
    new_id,
    normalize_params,
    parse_sse_chunk,
)

# How long a stream that was open when the socket dropped may stay silent before
# it is failed as `transport_lost`. The server keeps an in-flight LLM job for 30 s
# after its artist disconnects and rebinds it if the same app-id returns; after
# that the job is gone. Newer servers answer sooner by listing the surviving jobs
# in the `authenticated` frame.
LLM_TRANSPORT_GRACE_SECONDS = 35.0
TRANSPORT_LOST_MESSAGE = (
    "The connection to Sogni dropped and this request did not survive it. Send it again."
)

HOSTED_TOOL_NAMES = (
    "image_to_3d",
    "remove_background",
    "segment_image",
    "decompose_image",
    "generate_image",
    "generate_video",
    "generate_music",
    "generate_speech",
    "edit_image",
    "apply_style",
    "restore_photo",
    "upscale_image",
    "upscale_video",
    "refine_result",
    "animate_photo",
    "change_angle",
    "video_to_video",
    "stitch_video",
    "orbit_video",
    "dance_montage",
    "sound_to_video",
    "extend_video",
    "replace_video_segment",
    "overlay_video",
    "add_subtitles",
    "enhance_prompt",
    "compose_lyrics",
    "compose_instrumental",
    "compose_script",
    "compose_workflow",
    "compose_workflow_template",
)


def _resolve_attribution(client: Any, override: Any, operation_id: str) -> dict[str, str] | None:
    resolver = getattr(client, "resolve_workload_attribution", None)
    return resolver(override, operation_id) if callable(resolver) else None


def _attribution_headers(
    client: Any, app_source: str | None, override: Any, operation_id: str
) -> dict[str, str]:
    builder = getattr(client, "attribution_headers", None)
    return builder(app_source, override, operation_id) if callable(builder) else {}


def _load_hosted_tools() -> dict[str, dict[str, Any]]:
    resource = files("sogni_client").joinpath("data/hosted_tools.json")
    with resource.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    tools = manifest.get("tools") if isinstance(manifest, dict) else None
    if not isinstance(tools, list):  # pragma: no cover - packaging integrity guard
        raise RuntimeError("Bundled hosted-tools manifest is invalid")
    definitions = {
        tool.get("function", {}).get("name"): tool
        for tool in tools
        if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
    }
    if set(definitions) != set(HOSTED_TOOL_NAMES):  # pragma: no cover - integrity guard
        raise RuntimeError("Bundled hosted-tools manifest does not match the SDK surface")
    return definitions


_HOSTED_TOOLS = _load_hosted_tools()


def _tool_definition(name: str) -> dict[str, Any]:
    return deepcopy(_HOSTED_TOOLS[name])


class _SogniTools:
    _aliases = {
        "imageTo3d": "image_to_3d",
        "removeBackground": "remove_background",
        "segmentImage": "segment_image",
        "decomposeImage": "decompose_image",
        "generateImage": "generate_image",
        "editImage": "edit_image",
        "generateVideo": "generate_video",
        "soundToVideo": "sound_to_video",
        "videoToVideo": "video_to_video",
        "generateMusic": "generate_music",
        "generateSpeech": "generate_speech",
        "applyStyle": "apply_style",
        "restorePhoto": "restore_photo",
        "upscaleImage": "upscale_image",
        "upscaleVideo": "upscale_video",
        "refineResult": "refine_result",
        "changeAngle": "change_angle",
        "animatePhoto": "animate_photo",
        "stitchVideo": "stitch_video",
        "orbitVideo": "orbit_video",
        "danceMontage": "dance_montage",
        "extendVideo": "extend_video",
        "replaceVideoSegment": "replace_video_segment",
        "overlayVideo": "overlay_video",
        "addSubtitles": "add_subtitles",
        "enhancePrompt": "enhance_prompt",
        "composeLyrics": "compose_lyrics",
        "composeInstrumental": "compose_instrumental",
        "composeScript": "compose_script",
        "composeWorkflow": "compose_workflow",
        "composeWorkflowTemplate": "compose_workflow_template",
    }

    def __getattr__(self, name: str) -> dict[str, Any]:
        resolved = self._aliases.get(name, name)
        if resolved not in HOSTED_TOOL_NAMES:
            raise AttributeError(name)
        return _tool_definition(resolved)

    @property
    def all(self) -> list[dict[str, Any]]:
        return [_tool_definition(name) for name in HOSTED_TOOL_NAMES if name != "decompose_image"]


SogniTools = _SogniTools()


def is_sogni_tool_call(tool_call: dict[str, Any]) -> bool:
    return tool_call.get("function", {}).get("name") in HOSTED_TOOL_NAMES


isSogniToolCall = is_sogni_tool_call


def parse_tool_call_arguments(tool_call: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(tool_call.get("function", {}).get("arguments", "{}"))
        return value if isinstance(value, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


parseToolCallArguments = parse_tool_call_arguments


_MAX_VISION_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_BASE64_PAYLOAD_CHARS = ((_MAX_VISION_IMAGE_BYTES // 3) + 1) * 4
_REMOTE_IMAGE_TIMEOUT_SECONDS = 20.0
_UNSUPPORTED_IMAGE_URL_MESSAGE = (
    "Only inline base64-encoded data URIs or Sogni media HTTPS URLs are supported for image "
    "inputs; remote URLs are not allowed"
)
_SOGNI_R2_MEDIA_HOSTS = frozenset(
    {
        "generation-output-production.234df6a88ee221ecac622f8b1a9609e0.r2.cloudflarestorage.com",
        "generation-output-staging.234df6a88ee221ecac622f8b1a9609e0.r2.cloudflarestorage.com",
        "generation-input-production.234df6a88ee221ecac622f8b1a9609e0.r2.cloudflarestorage.com",
        "generation-input-staging.234df6a88ee221ecac622f8b1a9609e0.r2.cloudflarestorage.com",
        "sogni-user-assets-production.234df6a88ee221ecac622f8b1a9609e0.r2.cloudflarestorage.com",
        "sogni-user-assets-staging.234df6a88ee221ecac622f8b1a9609e0.r2.cloudflarestorage.com",
    }
)
_SOGNI_SUBDOMAIN_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+sogni\.ai$")
_SOGNI_S3_MEDIA_HOST_RE = re.compile(
    r"^(?:complete-images|artist-upload|preview-images|sogni-user-assets)-(?:production|staging)"
    r"\.(?:s3(?:\.[a-z0-9-]+)?|s3-accelerate(?:\.dualstack)?)\.amazonaws\.com$"
)
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_NON_PATH_SCHEMES = (
    "http:",
    "https:",
    "file:",
    "ftp:",
    "gopher:",
    "ws:",
    "wss:",
    "blob:",
    "javascript:",
    "mailto:",
)


def _split_base64_data_uri(value: str) -> tuple[str, str] | None:
    comma = value.find(",")
    if comma < 0 or comma == len(value) - 1:
        return None
    header = value[:comma]
    if len(header) <= 12:
        return None
    if header[:5].lower() != "data:" or header[-7:].lower() != ";base64":
        return None
    mime_type = header[5:-7].lower()
    if not mime_type or ";" in mime_type:
        return None
    return mime_type, value[comma + 1 :]


def _validate_inline_image_data_uri(trimmed: str) -> str:
    parsed = _split_base64_data_uri(trimmed)
    if parsed is None:
        raise ValueError(_UNSUPPORTED_IMAGE_URL_MESSAGE)
    mime_type, raw_b64 = parsed
    if mime_type not in {"image/png", "image/jpeg", "image/jpg"}:
        raise ValueError("Vision chat supports PNG and JPEG images only")
    sanitized = "".join(raw_b64.split())
    if not sanitized or not sanitized.isascii():
        raise ValueError("Invalid base64 payload")
    remainder = len(sanitized) % 4
    if remainder == 1:
        raise ValueError("Invalid base64 payload")
    padded = sanitized + ("=" * ((4 - remainder) % 4))
    if len(padded) > _MAX_BASE64_PAYLOAD_CHARS:
        chunk_size = 65536
        for offset in range(0, len(padded), chunk_size):
            piece = padded[offset : offset + chunk_size]
            is_last = offset + chunk_size >= len(padded)
            if not is_last and "=" in piece:
                raise ValueError("Invalid base64 payload")
            try:
                decoded_piece = base64.b64decode(piece, validate=True)
            except binascii.Error as error:
                raise ValueError("Invalid base64 payload") from error
            if is_last and base64.b64encode(decoded_piece).decode("ascii") != piece:
                raise ValueError("Invalid base64 payload")
        raise ValueError("image input exceeds 10MB limit")
    try:
        decoded = base64.b64decode(padded, validate=True)
    except binascii.Error as error:
        raise ValueError("Invalid base64 payload") from error
    if not decoded or base64.b64encode(decoded).decode("ascii") != padded:
        raise ValueError("Invalid base64 payload")
    if len(decoded) > _MAX_VISION_IMAGE_BYTES:
        raise ValueError("image input exceeds 10MB limit")
    return trimmed


def _is_trusted_sogni_media_host(host: str) -> bool:
    return bool(
        host == "cdn.sogni.ai"
        or _SOGNI_SUBDOMAIN_RE.fullmatch(host)
        or host in _SOGNI_R2_MEDIA_HOSTS
        or _SOGNI_S3_MEDIA_HOST_RE.fullmatch(host)
    )


def _trusted_remote_media_url(value: str) -> httpx.URL | None:
    trimmed = value.strip()
    try:
        parts = urlsplit(trimmed)
        if parts.scheme.lower() != "https":
            return None
        if not parts.hostname or "@" in parts.netloc or parts.username or parts.password:
            return None
        _ = parts.port
        url = httpx.URL(trimmed)
    except (ValueError, httpx.InvalidURL):
        return None
    if url.scheme != "https" or not url.host or url.username or url.password:
        return None
    host = parts.hostname.lower()
    if url.host.lower() != host:
        return None
    return url if _is_trusted_sogni_media_host(host) else None


_NON_GLOBAL_IPV6_NETWORKS = (
    ipaddress.IPv6Network("::/96"),
    ipaddress.IPv6Network("64:ff9b::/96"),
    ipaddress.IPv6Network("64:ff9b:1::/48"),
    ipaddress.IPv6Network("100::/64"),
    ipaddress.IPv6Network("2001::/23"),
    ipaddress.IPv6Network("2001:db8::/32"),
    ipaddress.IPv6Network("2002::/16"),
)


def _is_global_ip_obj(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return _is_global_ip_obj(addr.ipv4_mapped)
        if addr.sixtofour is not None or addr.teredo is not None:
            return False
        if any(addr in network for network in _NON_GLOBAL_IPV6_NETWORKS):
            return False
    return bool(
        addr.is_global
        and not addr.is_loopback
        and not addr.is_private
        and not addr.is_link_local
        and not addr.is_reserved
        and not addr.is_multicast
        and not addr.is_unspecified
    )


def _is_global_ip(raw_ip: str) -> bool:
    ip_text = raw_ip.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(ip_text)
    except ValueError:
        return False
    return _is_global_ip_obj(addr)


def _env_var(name: str) -> str:
    return (os.environ.get(name.lower()) or os.environ.get(name) or "").strip()


def _host_matches_no_proxy(host: str, port: int, no_proxy: str) -> bool:
    host_lower = host.lower()
    for raw_entry in no_proxy.split(","):
        entry = raw_entry.strip().lower()
        if not entry:
            continue
        if entry == "*":
            return True
        if "://" in entry:
            entry = urlsplit(entry).netloc or entry
        entry_host, sep, entry_port = entry.rpartition(":")
        if sep and entry_port.isdigit():
            if int(entry_port) != port:
                continue
            target = entry_host
        else:
            target = entry
        target = target.lstrip(".")
        if not target:
            continue
        if host_lower == target or host_lower.endswith(f".{target}"):
            return True
    return False


def _uses_https_proxy(url: httpx.URL) -> bool:
    if not (_env_var("HTTPS_PROXY") or _env_var("ALL_PROXY")):
        return False
    no_proxy = _env_var("NO_PROXY")
    if no_proxy and _host_matches_no_proxy(url.host, url.port or 443, no_proxy):
        return False
    return True


async def _resolve_global_remote_ips(url: httpx.URL) -> tuple[str, ...]:
    port = url.port or 443
    infos = await asyncio.to_thread(socket.getaddrinfo, url.host, port, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError(_UNSUPPORTED_IMAGE_URL_MESSAGE)
    resolved: list[str] = []
    for _family, _socktype, _proto, _canonname, sockaddr in infos:
        raw_ip = str(sockaddr[0])
        if not _is_global_ip(raw_ip):
            raise ValueError(_UNSUPPORTED_IMAGE_URL_MESSAGE)
        clean_ip = raw_ip.split("%", 1)[0]
        if clean_ip not in resolved:
            resolved.append(clean_ip)
    return tuple(resolved)


class _ResolvedAddressBackend(httpcore.AsyncNetworkBackend):
    """Connect directly to the resolved addresses validated for a single host."""

    def __init__(
        self,
        inner: httpcore.AsyncNetworkBackend,
        expected_host: str,
        addresses: tuple[str, ...],
    ) -> None:
        self._inner = inner
        self._expected_host = expected_host.lower()
        self._addresses = addresses

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        if host.lower() != self._expected_host or not self._addresses:
            raise ValueError(_UNSUPPORTED_IMAGE_URL_MESSAGE)
        last_error: Exception | None = None
        for address in self._addresses:
            try:
                return await self._inner.connect_tcp(
                    address,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except Exception as error:
                last_error = error
        assert last_error is not None
        raise last_error

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:  # pragma: no cover - HTTPS TCP only
        return await self._inner.connect_unix_socket(
            path, timeout=timeout, socket_options=socket_options
        )

    async def sleep(self, seconds: float) -> None:  # pragma: no cover - passthrough
        await self._inner.sleep(seconds)


def _attach_resolved_addresses(
    client: httpx.AsyncClient, host: str, addresses: tuple[str, ...]
) -> None:
    transport = getattr(client, "_transport", None)
    pool = getattr(transport, "_pool", None)
    if isinstance(transport, httpx.AsyncHTTPTransport) and isinstance(
        pool, httpcore.AsyncConnectionPool
    ):
        pool._network_backend = _ResolvedAddressBackend(pool._network_backend, host, addresses)


def _looks_like_url(value: str) -> bool:
    lower = value.lower()
    return bool(_URL_SCHEME_RE.match(value) or lower.startswith(_NON_PATH_SCHEMES))


def _read_local_image_bytes(value: str) -> bytes:
    path = Path(value).expanduser()
    if path.stat().st_size > _MAX_VISION_IMAGE_BYTES:
        raise ValueError("image input exceeds 10MB limit")
    with path.open("rb") as handle:
        raw = handle.read(_MAX_VISION_IMAGE_BYTES + 1)
    if len(raw) > _MAX_VISION_IMAGE_BYTES:
        raise ValueError("image input exceeds 10MB limit")
    return raw


def _detect_image_mime(raw: bytes) -> str:
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    raise ValueError("Vision chat supports PNG and JPEG images only")


async def _inline_image(value: str) -> str:
    trimmed = value.strip()
    if trimmed[:5].lower() == "data:":
        return _validate_inline_image_data_uri(trimmed)
    if _looks_like_url(trimmed):
        remote_url = _trusted_remote_media_url(trimmed)
        if remote_url is None:
            raise ValueError(_UNSUPPORTED_IMAGE_URL_MESSAGE)
        use_proxy = _uses_https_proxy(remote_url)
        resolved_ips = () if use_proxy else await _resolve_global_remote_ips(remote_url)
        async with httpx.AsyncClient(
            timeout=_REMOTE_IMAGE_TIMEOUT_SECONDS, follow_redirects=False
        ) as client:
            if not use_proxy:
                _attach_resolved_addresses(client, remote_url.host, resolved_ips)
            async with client.stream("GET", str(remote_url)) as response:
                if 300 <= response.status_code < 400:
                    raise ValueError(
                        f"Remote image redirects are not allowed (HTTP {response.status_code})"
                    )
                response.raise_for_status()
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        declared_length = int(content_length.strip())
                    except ValueError:
                        declared_length = None
                    if declared_length is not None and declared_length > _MAX_VISION_IMAGE_BYTES:
                        raise ValueError("image input exceeds 10MB limit")
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > _MAX_VISION_IMAGE_BYTES:
                        raise ValueError("image input exceeds 10MB limit")
                    chunks.append(chunk)
                raw = b"".join(chunks)
    else:
        raw = await asyncio.to_thread(_read_local_image_bytes, trimmed)
    mime = _detect_image_mime(raw)
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


async def normalize_vision_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    image_count = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            result.append(dict(message))
            continue
        normalized_parts: list[dict[str, Any]] = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                normalized_parts.append(part)
                continue
            image_count += 1
            if image_count > 20:
                raise ValueError("A maximum of 20 vision images is allowed per request")
            image = part.get("image_url", {})
            normalized_parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": await _inline_image(str(image.get("url", ""))),
                        **({"detail": image["detail"]} if image.get("detail") else {}),
                    },
                }
            )
        result.append({**message, "content": normalized_parts})
    return result


def _assert_external_url(value: Any, path: str, violations: list[str]) -> None:
    if not isinstance(value, str) or not value.strip():
        return
    if not value.strip().lower().startswith(("http://", "https://")):
        violations.append(path)


def assert_chat_run_external_media(params: dict[str, Any]) -> None:
    violations: list[str] = []
    for message_index, message in enumerate(params.get("messages", [])):
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            continue
        for part_index, part in enumerate(message["content"]):
            if isinstance(part, dict) and part.get("type") == "image_url":
                _assert_external_url(
                    part.get("image_url", {}).get("url"),
                    f"messages[{message_index}].content[{part_index}].image_url.url",
                    violations,
                )
    references = params.get("mediaReferences") or params.get("media_references") or []
    for index, reference in enumerate(references):
        if not isinstance(reference, dict):
            continue
        _assert_external_url(reference.get("url"), f"mediaReferences[{index}].url", violations)
        if reference.get("dataUri") or reference.get("data_uri"):
            violations.append(f"mediaReferences[{index}].dataUri")
    context = params.get("mediaContext") or params.get("media_context") or {}
    for field in (
        "images",
        "videos",
        "audio",
        "uploadedImages",
        "uploadedVideos",
        "uploadedAudio",
    ):
        for index, value in enumerate(context.get(field, []) if isinstance(context, dict) else []):
            _assert_external_url(value, f"mediaContext.{field}[{index}]", violations)
    if violations:
        raise ValueError(
            "Durable chat runs do not support inline base64/data URI media. Upload media first "
            "and pass HTTP(S) URLs instead. Offending field(s): " + ", ".join(violations)
        )


class ChatStream:
    """Async iterable of socket-native completion chunks."""

    _END = object()

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.jobID = job_id
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._done = False
        self._error: Exception | None = None
        self._content = ""
        self._role = "assistant"
        self._finish_reason: str | None = None
        self._usage: dict[str, Any] | None = None
        self._time_taken = 0
        self._worker_name: str | None = None
        self._cost: dict[str, Any] | None = None
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._finished: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()

    @property
    def content(self) -> str:
        return self._content

    @property
    def worker_name(self) -> str | None:
        return self._worker_name

    workerName = worker_name

    @property
    def cost(self) -> dict[str, Any] | None:
        return self._cost

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return [self._tool_calls[index] for index in sorted(self._tool_calls)]

    toolCalls = tool_calls

    @property
    def final_result(self) -> dict[str, Any] | None:
        if not self._done or self._error:
            return None
        result: dict[str, Any] = {
            "jobID": self.job_id,
            "content": self._content,
            "role": self._role,
            "finishReason": self._finish_reason or "stop",
            "usage": self._usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "timeTaken": self._time_taken,
            "workerName": self._worker_name,
            "cost": self._cost,
        }
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        return result

    finalResult = final_result

    async def wait(self, timeout: float | None = None) -> dict[str, Any]:
        waiter = asyncio.shield(self._finished)
        return await asyncio.wait_for(waiter, timeout) if timeout is not None else await waiter

    def _push_chunk(self, chunk: dict[str, Any]) -> None:
        if self._done:
            return
        self._content += chunk.get("content") or ""
        self._role = chunk.get("role") or self._role
        self._finish_reason = chunk.get("finishReason") or self._finish_reason
        self._usage = chunk.get("usage") or self._usage
        for delta in chunk.get("tool_calls") or []:
            index = int(delta.get("index", 0))
            current = self._tool_calls.setdefault(
                index,
                {
                    "id": delta.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": delta.get("function", {}).get("name", ""),
                        "arguments": "",
                    },
                },
            )
            if delta.get("id"):
                current["id"] = delta["id"]
            function = delta.get("function") or {}
            if function.get("name"):
                current["function"]["name"] = function["name"]
            if function.get("arguments"):
                current["function"]["arguments"] += function["arguments"]
        self._queue.put_nowait(chunk)

    def _complete(
        self,
        time_taken: int | float = 0,
        usage: dict[str, Any] | None = None,
        *,
        worker_name: str | None = None,
        cost: dict[str, Any] | None = None,
    ) -> None:
        if self._done:
            return
        self._done = True
        self._time_taken = time_taken
        self._usage = usage or self._usage
        self._worker_name = worker_name or self._worker_name
        self._cost = cost or self._cost
        result = self.final_result or {}
        if not self._finished.done():
            self._finished.set_result(result)
        self._queue.put_nowait(self._END)

    def _fail(self, error: Exception) -> None:
        if self._done:
            return
        self._done = True
        self._error = error
        self._tool_calls.clear()
        if not self._finished.done():
            self._finished.set_exception(error)
        self._queue.put_nowait(error)

    def __aiter__(self) -> ChatStream:
        return self

    async def __anext__(self) -> dict[str, Any]:
        if self._error is not None:
            raise self._error
        value = await self._queue.get()
        if value is self._END:
            raise StopAsyncIteration
        if isinstance(value, Exception):
            raise value
        return value


def _apply_pixverse_video_options(
    params: dict[str, Any], args: dict[str, Any], options: dict[str, Any]
) -> None:
    args = normalize_params(args)
    if isinstance(args.get("generateAudio"), bool):
        params["generateAudio"] = args["generateAudio"]
    # A named resolution selects a billing tier. Explicit pixels take precedence.
    target = args.get("targetResolution")
    if "width" not in params and "height" not in params and _is_safe_integer(target):
        widths = {480: 854, 720: 1280, 1080: 1920, 1440: 2560}
        if target in widths:
            params["width"], params["height"] = widths[target], int(target)

    context = normalize_params(options.get("mediaContext"))
    for kind, generated, uploaded in (
        ("Image", "images", "uploadedImages"),
        ("Video", "videos", "uploadedVideos"),
        ("Audio", "audio", "uploadedAudio"),
    ):
        field = f"reference{kind}"
        indices = args.get(f"{field}Indices", [])
        if not isinstance(indices, list) or not all(_is_safe_integer(i) for i in indices):
            raise ValueError(f"{field}Indices must contain only integer media indices.")
        urls = []
        for index in indices:
            source = context.get(uploaded if index < 0 else generated) or []
            slot = int(-index - 1 if index < 0 else index)
            value = source[slot] if isinstance(source, list) and slot < len(source) else None
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{kind} media index {index} is unavailable in mediaContext.")
            inline = _split_base64_data_uri(value.strip())
            if inline is None:
                urls.append(value)
                continue
            # One uploaded image alone is the opening frame. It is never a loose Fusion image.
            # Socket places the single uploaded clip before that kind's URLs.
            opening_frame = kind == "Image" and len(indices) == 1
            if (kind == "Image" and not opening_frame) or urls or field in params:
                raise ValueError(
                    f"Use HTTPS {kind.lower()} URLs to preserve Fusion reference order."
                )
            params[field] = base64.b64decode(inline[1], validate=True)
        if urls:
            params[f"{field}Urls"] = urls


class ChatToolsApi:
    """Executes the six tools that directly map to Supernet projects."""

    DIRECT = {
        "generate_image",
        "edit_image",
        "generate_video",
        "sound_to_video",
        "video_to_video",
        "generate_music",
    }

    # Music models in preference order for a model-less generate_music call,
    # mirroring sogni-client's MUSIC_MODEL_IDS: MiniMax Music 3 is the default,
    # ACE-Step the explicit draft or legacy choice. Speech models never qualify.
    MUSIC_MODEL_IDS = (
        "minimax_music3",
        "ace_step_1.5_xl_turbo",
        "ace_step_1.5_xl_sft",
        "ace_step_1.5_turbo",
        "ace_step_1.5_sft",
    )
    # MiniMax Music 3 reads tempo and key from its prompt and has no such controls.
    _ACE_ONLY_MUSIC_ARGS = frozenset({"bpm", "keyscale"})
    # MiniMax Music 3's longest track in seconds (ACE-Step renders up to 600).
    MINIMAX_MUSIC3_MAX_DURATION_SECONDS = 300

    _IMAGE_SELECTORS = {
        "chatgpt": "gpt-image-2",
        "chatgpt-image": "gpt-image-2",
        "openai": "gpt-image-2",
        "openai-image": "gpt-image-2",
        "gpt-image": "gpt-image-2",
        "gpt-image-2": "gpt-image-2",
        "gpt-image-2.0": "gpt-image-2",
        # GPT Image 2.5 (sogni-client 5.41.0): the bare 2.5 selectors choose Flare.
        "gpt-image-2.5-sunburst": "gpt-image-2.5-sunburst",
        "gpt-image-2.5-flare": "gpt-image-2.5-flare",
        "gpt-image-2.6-flare": "gpt-image-2.6-flare",
        "gpt-image-2.6-sunburst": "gpt-image-2.6-sunburst",
        "gpt-image-2.6": "gpt-image-2.6-flare",
        "gpt-image-2.5": "gpt-image-2.5-flare",
        "gpt-image2.5": "gpt-image-2.5-flare",
        "sunburst": "gpt-image-2.5-sunburst",
        "flare": "gpt-image-2.5-flare",
        "ming-image-design": MING_IMAGE_DESIGN_MODEL_ID,
        "ming-image-design-layer": MING_LAYER_MODEL_ID,
        "z-turbo": "z_image_turbo_bf16",
        "krea2-turbo": "krea2_turbo_fp8_scaled",
        "krea-2-turbo": "krea2_turbo_fp8_scaled",
        "moss-image": "moss_image_sft_int8_convrot",
        "moss-image-sft": "moss_image_sft_int8_convrot",
        "moss-image-8step": "moss_image_sft_dmd8_int8_convrot",
        "moss-steppe-2x": MOSS_IMAGE_STEPPE_2X_MODEL_ID,
        # FLUX 3 Image Klein serves generate_image and edit_image (1-10 references).
        "flux-3-klein": "flux3_image_klein_sd_int8_convrot",
        "flux3-klein": "flux3_image_klein_sd_int8_convrot",
        "flux-3-image-klein": "flux3_image_klein_sd_int8_convrot",
        "flux3-image-klein": "flux3_image_klein_sd_int8_convrot",
        # Generation and reference edits share the same model names.
        "seedream-5.5": SEEDREAM_5_5_UNCENSORED_MODEL_ID,
        # A bare "seedream" names the filtered Seedream family's default, 5.5.
        "seedream": SEEDREAM_5_5_MODEL_ID,
        "seedream-5.5-standard": SEEDREAM_5_5_MODEL_ID,
        "seedream-5.5-filtered": SEEDREAM_5_5_MODEL_ID,
        "seedream-5.0-pro": SEEDREAM_5_PRO_MODEL_ID,
        "seedream-5-pro": SEEDREAM_5_PRO_MODEL_ID,
        "seedream-5.0-pro-standard": SEEDREAM_5_PRO_MODEL_ID,
        "seedream-5-pro-uncensored": SEEDREAM_5_PRO_UNCENSORED_MODEL_ID,
        "seedream-5.0-pro-uncensored": SEEDREAM_5_PRO_UNCENSORED_MODEL_ID,
        "seedream-uncensored": SEEDREAM_5_PRO_UNCENSORED_MODEL_ID,
        "seedream-5-pro-spicy": SEEDREAM_5_PRO_UNCENSORED_MODEL_ID,
        "seedream-5.0-pro-spicy": SEEDREAM_5_PRO_UNCENSORED_MODEL_ID,
        # Seedream 5.5 Uncensored. "seedream-uncensored" keeps naming 5.0 Pro.
        "seedream-5.5-uncensored": SEEDREAM_5_5_UNCENSORED_MODEL_ID,
        "seedream-5.5-spicy": SEEDREAM_5_5_UNCENSORED_MODEL_ID,
        "seedream-5-5-spicy": SEEDREAM_5_5_UNCENSORED_MODEL_ID,
    }
    _EDIT_SELECTORS = {
        **{
            key: value
            for key, value in _IMAGE_SELECTORS.items()
            if not key.startswith("moss-image") and key != "moss-steppe-2x"
        },
        "qwen-lightning": "qwen_image_edit_2511_fp8_lightning",
        "qwen": "qwen_image_edit_2511_fp8",
        "krea-identity-edit": "krea2_identity_edit_v1_2",
        "krea2-identity-edit": "krea2_identity_edit_v1_2",
        "krea-2-identity-edit": "krea2_identity_edit_v1_2",
        "dark-beast-krea2-identity-edit": "dark_beast_krea2_identity_edit_v1_2",
        "dark-beast-krea-2-identity-edit": "dark_beast_krea2_identity_edit_v1_2",
        "krea-identity-edit-v2": "krea2_identity_edit_v2",
        "krea2-identity-edit-v2": "krea2_identity_edit_v2",
        "krea-2-identity-edit-v2": "krea2_identity_edit_v2",
        "krea-general-edit-v2": "krea2_general_edit_v2",
        "krea2-general-edit-v2": "krea2_general_edit_v2",
        "krea-2-general-edit-v2": "krea2_general_edit_v2",
        "dark-beast-krea2-identity-edit-v2": "dark_beast_krea2_identity_edit_v2",
        "dark-beast-krea-2-identity-edit-v2": "dark_beast_krea2_identity_edit_v2",
        "dark-beast-krea-identity-edit-v2": "dark_beast_krea2_identity_edit_v2",
        "dark-beast-krea2-general-edit-v2": "dark_beast_krea2_general_edit_v2",
        "dark-beast-krea-2-general-edit-v2": "dark_beast_krea2_general_edit_v2",
        "dark-beast-krea-general-edit-v2": "dark_beast_krea2_general_edit_v2",
    }
    # Existing "minimax-h3-*-turbo" selectors stay on LightX2V Turbo; FastH3 is the
    # separate FastVideo VSA four-step engine and needs its own explicit aliases.
    # FastH3 Two-Stage ("-2stage") is the same request delivered at twice the
    # canvas. FastH3 Reference ("minimax-h3-fasth3-r2v-turbo[-2stage]") is the
    # FastH3 tier's r2v on its own checkpoint.
    _VIDEO_SELECTORS = {
        "ltx25": "ltx25-22b-int8_t2v_distilled",
        "ltx23": "ltx23-22b-fp8_t2v_distilled",
        "wan22": "wan_v2.2-14b-fp8_t2v_lightx2v",
        "seedance2": "seedance-2-0",
        "seedance2-mini": "seedance-2-0-mini",
        # Seedance 2.0 Mini Uncensored keeps its own id; never route it to
        # seedance-2-0-mini or seedance-2-0.
        "seedance2-mini-uncensored": "seedance-2-0-mini-uncensored",
        "seedance2-fast": "seedance-2-0-mini",
        "seedance2-5": "seedance-2-5",
        "seedance2-5-flash": "seedance-2-5-flash",
        "seedance2-5-flash-uncensored": "seedance-2-5-flash-uncensored",
        # Seedance 2.5 Uncensored keeps its own id; never route it to seedance-2-5.
        "seedance2-5-uncensored": "seedance-2-5-uncensored",
        "seedance2-6": "seedance-2-6",
        "seedance2-6-flash": "seedance-2-6-flash",
        "seedance2-6-flash-uncensored": "seedance-2-6-flash-uncensored",
        # Seedance 2.6 Uncensored keeps its own id; never route it to seedance-2-6.
        "seedance2-6-uncensored": "seedance-2-6-uncensored",
        "minimax-h3": "minimax-h3-fl2va-fp8_t2v",
        "minimax-h3-t2v": "minimax-h3-fl2va-fp8_t2v",
        "minimax-h3-turbo": "minimax-h3-fl2va-fp8_t2v_turbo",
        "minimax-h3-t2v-turbo": "minimax-h3-fl2va-fp8_t2v_turbo",
        "minimax-h3-fasth3-turbo": "minimax-h3-fastvideo-int8_t2v_turbo",
        "minimax-h3-fasth3-t2v-turbo": "minimax-h3-fastvideo-int8_t2v_turbo",
        "minimax-h3-fasth3-turbo-2stage": "minimax-h3-fastvideo-int8_t2v_turbo_2stage",
        "minimax-h3-fasth3-t2v-turbo-2stage": "minimax-h3-fastvideo-int8_t2v_turbo_2stage",
        "minimax-h3-balanced": "minimax-h3-fl2va-fp8_t2v_balanced",
        "minimax-h3-t2v-balanced": "minimax-h3-fl2va-fp8_t2v_balanced",
        "minimax-h3-r2v": "minimax-h3-ref2va-fp8_r2v",
        "minimax-h3-r2v-turbo": "minimax-h3-ref2va-fp8_r2v_turbo",
        "minimax-h3-r2v-balanced": "minimax-h3-ref2va-fp8_r2v_balanced",
        "minimax-h3-r2v-prism": "minimax-h3-prism-int8_r2v",
        "minimax-h3-r2v-prism-2stage": "minimax-h3-prism-int8_r2v_2stage",
        "minimax-h3-r2v-singularity-v3": "minimax-h3-singularity-v3-int8_r2v",
        "minimax-h3-r2v-singularity-v3-2stage": "minimax-h3-singularity-v3-int8_r2v_2stage",
        "minimax-h3-r2v-2stage": "minimax-h3-ref2va-fp8_r2v_2stage",
        "minimax-h3-r2v-balanced-2stage": "minimax-h3-ref2va-fp8_r2v_balanced_2stage",
        "minimax-h3-fasth3-r2v-turbo": "minimax-h3-fastvideo-omni-int8_r2v_turbo",
        "minimax-h3-fasth3-r2v-turbo-2stage": "minimax-h3-fastvideo-omni-int8_r2v_turbo_2stage",
        "wan3": "wan3.0-video",
        "wan3.0": "wan3.0-video",
        "wan3-video": "wan3.0-video",
        "happywan": "happywan",
        "happy-wan": "happywan",
        "happywan-1.0": "happywan",
        "happywan-video": "happywan",
        "happywan-standard": "happywan",
        "happywan-prime": "happywan-prime",
        "happy-wan-prime": "happywan-prime",
        "happywan-fast": "happywan-prime",
        "happywan-1.0-prime": "happywan-prime",
        "happywan-uncensored": "happywan-uncensored",
        "happy-wan-uncensored": "happywan-uncensored",
        "happywan-1.0-uncensored": "happywan-uncensored",
        "happywan-spicy": "happywan-uncensored",
        "happywan-video-uncensored": "happywan-uncensored",
        "happywan-standard-uncensored": "happywan-uncensored",
        "happywan-prime-uncensored": "happywan-prime-uncensored",
        "happy-wan-prime-uncensored": "happywan-prime-uncensored",
        "happywan-fast-uncensored": "happywan-prime-uncensored",
        "happywan-turbo-uncensored": "happywan-prime-uncensored",
        "happywan-1.0-prime-uncensored": "happywan-prime-uncensored",
        "happywan-prime-spicy": "happywan-prime-uncensored",
        "pixverse": "pixverse-v7",
        "pixverse-v7": "pixverse-v7",
        "pixverse-7": "pixverse-v7",
        "pixverse7": "pixverse-v7",
        "pixversev7": "pixverse-v7",
        "pixverse-video": "pixverse-v7",
    }
    # Spelled out rather than spread from the text map: the t2v-only aliases must
    # not leak in here, matching the JS IMAGE_VIDEO_MODEL_SELECTORS table exactly.
    _IMAGE_VIDEO_SELECTORS = {
        "ltx25": "ltx25-22b-int8_i2v_distilled",
        "ltx23": "ltx23-22b-fp8_i2v_distilled",
        "wan22": "wan_v2.2-14b-fp8_i2v_lightx2v",
        "seedance2": "seedance-2-0",
        "seedance2-mini": "seedance-2-0-mini",
        "seedance2-mini-uncensored": "seedance-2-0-mini-uncensored",
        "seedance2-fast": "seedance-2-0-mini",
        "seedance2-5": "seedance-2-5",
        "seedance2-5-flash": "seedance-2-5-flash",
        "seedance2-5-flash-uncensored": "seedance-2-5-flash-uncensored",
        "seedance2-5-uncensored": "seedance-2-5-uncensored",
        "seedance2-6": "seedance-2-6",
        "seedance2-6-flash": "seedance-2-6-flash",
        "seedance2-6-flash-uncensored": "seedance-2-6-flash-uncensored",
        "seedance2-6-uncensored": "seedance-2-6-uncensored",
        "minimax-h3": "minimax-h3-fl2va-fp8_i2v",
        "minimax-h3-i2v": "minimax-h3-fl2va-fp8_i2v",
        "minimax-h3-flf2v": "minimax-h3-fl2va-fp8_flf2v",
        "minimax-h3-turbo": "minimax-h3-fl2va-fp8_i2v_turbo",
        "minimax-h3-i2v-turbo": "minimax-h3-fl2va-fp8_i2v_turbo",
        "minimax-h3-flf2v-turbo": "minimax-h3-fl2va-fp8_flf2v_turbo",
        "minimax-h3-fasth3-turbo": "minimax-h3-fastvideo-int8_i2v_turbo",
        "minimax-h3-fasth3-i2v-turbo": "minimax-h3-fastvideo-int8_i2v_turbo",
        "minimax-h3-fasth3-flf2v-turbo": "minimax-h3-fastvideo-int8_flf2v_turbo",
        "minimax-h3-fasth3-turbo-2stage": "minimax-h3-fastvideo-int8_i2v_turbo_2stage",
        "minimax-h3-fasth3-i2v-turbo-2stage": "minimax-h3-fastvideo-int8_i2v_turbo_2stage",
        "minimax-h3-fasth3-flf2v-turbo-2stage": "minimax-h3-fastvideo-int8_flf2v_turbo_2stage",
        "minimax-h3-balanced": "minimax-h3-fl2va-fp8_i2v_balanced",
        "minimax-h3-i2v-balanced": "minimax-h3-fl2va-fp8_i2v_balanced",
        "minimax-h3-flf2v-balanced": "minimax-h3-fl2va-fp8_flf2v_balanced",
        "minimax-h3-r2v": "minimax-h3-ref2va-fp8_r2v",
        "minimax-h3-r2v-turbo": "minimax-h3-ref2va-fp8_r2v_turbo",
        "minimax-h3-r2v-balanced": "minimax-h3-ref2va-fp8_r2v_balanced",
        "minimax-h3-r2v-prism": "minimax-h3-prism-int8_r2v",
        "minimax-h3-r2v-prism-2stage": "minimax-h3-prism-int8_r2v_2stage",
        "minimax-h3-r2v-singularity-v3": "minimax-h3-singularity-v3-int8_r2v",
        "minimax-h3-r2v-singularity-v3-2stage": "minimax-h3-singularity-v3-int8_r2v_2stage",
        "minimax-h3-r2v-2stage": "minimax-h3-ref2va-fp8_r2v_2stage",
        "minimax-h3-r2v-balanced-2stage": "minimax-h3-ref2va-fp8_r2v_balanced_2stage",
        "minimax-h3-fasth3-r2v-turbo": "minimax-h3-fastvideo-omni-int8_r2v_turbo",
        "minimax-h3-fasth3-r2v-turbo-2stage": "minimax-h3-fastvideo-omni-int8_r2v_turbo_2stage",
        "wan3": "wan3.0-video",
        "wan3.0": "wan3.0-video",
        "wan3-video": "wan3.0-video",
        "happywan": "happywan",
        "happy-wan": "happywan",
        "happywan-1.0": "happywan",
        "happywan-video": "happywan",
        "happywan-standard": "happywan",
        "happywan-prime": "happywan-prime",
        "happy-wan-prime": "happywan-prime",
        "happywan-fast": "happywan-prime",
        "happywan-1.0-prime": "happywan-prime",
        "happywan-uncensored": "happywan-uncensored",
        "happy-wan-uncensored": "happywan-uncensored",
        "happywan-1.0-uncensored": "happywan-uncensored",
        "happywan-spicy": "happywan-uncensored",
        "happywan-video-uncensored": "happywan-uncensored",
        "happywan-standard-uncensored": "happywan-uncensored",
        "happywan-prime-uncensored": "happywan-prime-uncensored",
        "happy-wan-prime-uncensored": "happywan-prime-uncensored",
        "happywan-fast-uncensored": "happywan-prime-uncensored",
        "happywan-turbo-uncensored": "happywan-prime-uncensored",
        "happywan-1.0-prime-uncensored": "happywan-prime-uncensored",
        "happywan-prime-spicy": "happywan-prime-uncensored",
        "pixverse": "pixverse-v7",
        "pixverse-v7": "pixverse-v7",
        "pixverse-7": "pixverse-v7",
        "pixverse7": "pixverse-v7",
        "pixversev7": "pixverse-v7",
        "pixverse-video": "pixverse-v7",
    }
    _SOUND_VIDEO_SELECTORS = {
        "wan-s2v": "wan_v2.2-14b-fp8_s2v_lightx2v",
        "seedance2": "seedance-2-0",
        "seedance2-mini": "seedance-2-0",
        "seedance2-mini-uncensored": "seedance-2-0-mini-uncensored",
        "seedance2-fast": "seedance-2-0",
        "seedance2-5": "seedance-2-5",
        "seedance2-5-flash": "seedance-2-5-flash",
        "seedance2-5-flash-uncensored": "seedance-2-5-flash-uncensored",
        "seedance2-5-uncensored": "seedance-2-5-uncensored",
        "seedance2-6": "seedance-2-6",
        "seedance2-6-flash": "seedance-2-6-flash",
        "seedance2-6-flash-uncensored": "seedance-2-6-flash-uncensored",
        "seedance2-6-uncensored": "seedance-2-6-uncensored",
        "ltx25-ia2v": "ltx25-22b-int8_ia2v_distilled",
        "ltx25-a2v": "ltx25-22b-int8_a2v_distilled",
        "ltx23-ia2v": "ltx23-22b-fp8_ia2v_distilled",
        "ltx23-a2v": "ltx23-22b-fp8_a2v_distilled",
        # MiniMax H3 FastH3 audio guide: audio-bearing only, so these live here
        # rather than with the image selectors. "-2stage" delivers twice the canvas.
        "minimax-h3-fasth3-ia2v-turbo": "minimax-h3-fastvideo-int8_ia2v_turbo",
        "minimax-h3-fasth3-flfa2v-turbo": "minimax-h3-fastvideo-int8_flfa2v_turbo",
        "minimax-h3-fasth3-a2v-turbo": "minimax-h3-fastvideo-int8_a2v_turbo",
        "minimax-h3-fasth3-ia2v-turbo-2stage": "minimax-h3-fastvideo-int8_ia2v_turbo_2stage",
        "minimax-h3-fasth3-flfa2v-turbo-2stage": "minimax-h3-fastvideo-int8_flfa2v_turbo_2stage",
        "minimax-h3-fasth3-a2v-turbo-2stage": "minimax-h3-fastvideo-int8_a2v_turbo_2stage",
        "wan3": "wan3.0-video",
        "happywan": "happywan",
        "happy-wan": "happywan",
        "happywan-1.0": "happywan",
        "happywan-video": "happywan",
        "happywan-standard": "happywan",
        "happywan-prime": "happywan-prime",
        "happy-wan-prime": "happywan-prime",
        "happywan-fast": "happywan-prime",
        "happywan-1.0-prime": "happywan-prime",
        "happywan-uncensored": "happywan-uncensored",
        "happy-wan-uncensored": "happywan-uncensored",
        "happywan-1.0-uncensored": "happywan-uncensored",
        "happywan-spicy": "happywan-uncensored",
        "happywan-video-uncensored": "happywan-uncensored",
        "happywan-standard-uncensored": "happywan-uncensored",
        "happywan-prime-uncensored": "happywan-prime-uncensored",
        "happy-wan-prime-uncensored": "happywan-prime-uncensored",
        "happywan-fast-uncensored": "happywan-prime-uncensored",
        "happywan-turbo-uncensored": "happywan-prime-uncensored",
        "happywan-1.0-prime-uncensored": "happywan-prime-uncensored",
        "happywan-prime-spicy": "happywan-prime-uncensored",
        "pixverse": "pixverse-v7",
        "pixverse-v7": "pixverse-v7",
        "pixverse-7": "pixverse-v7",
        "pixverse7": "pixverse-v7",
        "pixversev7": "pixverse-v7",
        "pixverse-video": "pixverse-v7",
    }
    _V2V_SELECTORS = {
        "ltx25": "ltx25-22b-int8_v2v_distilled",
        "ltx25-v2v": "ltx25-22b-int8_v2v_distilled",
        "ltx23": "ltx23-22b-fp8_v2v_distilled",
        "ltx23-v2v": "ltx23-22b-fp8_v2v_distilled",
        "seedance2": "seedance-2-0",
        "seedance2-mini-uncensored": "seedance-2-0-mini-uncensored",
        "seedance2-5": "seedance-2-5",
        "seedance2-5-flash": "seedance-2-5-flash",
        "seedance2-5-flash-uncensored": "seedance-2-5-flash-uncensored",
        "seedance2-5-uncensored": "seedance-2-5-uncensored",
        "seedance2-6": "seedance-2-6",
        "seedance2-6-flash": "seedance-2-6-flash",
        "seedance2-6-flash-uncensored": "seedance-2-6-flash-uncensored",
        "seedance2-6-uncensored": "seedance-2-6-uncensored",
        "happywan": "happywan",
        "happy-wan": "happywan",
        "happywan-1.0": "happywan",
        "happywan-video": "happywan",
        "happywan-standard": "happywan",
        "happywan-prime": "happywan-prime",
        "happy-wan-prime": "happywan-prime",
        "happywan-fast": "happywan-prime",
        "happywan-1.0-prime": "happywan-prime",
        "happywan-uncensored": "happywan-uncensored",
        "happy-wan-uncensored": "happywan-uncensored",
        "happywan-1.0-uncensored": "happywan-uncensored",
        "happywan-spicy": "happywan-uncensored",
        "happywan-video-uncensored": "happywan-uncensored",
        "happywan-standard-uncensored": "happywan-uncensored",
        "happywan-prime-uncensored": "happywan-prime-uncensored",
        "happy-wan-prime-uncensored": "happywan-prime-uncensored",
        "happywan-fast-uncensored": "happywan-prime-uncensored",
        "happywan-turbo-uncensored": "happywan-prime-uncensored",
        "happywan-1.0-prime-uncensored": "happywan-prime-uncensored",
        "happywan-prime-spicy": "happywan-prime-uncensored",
        "pixverse": "pixverse-v7",
        "pixverse-v7": "pixverse-v7",
        "pixverse-7": "pixverse-v7",
        "pixverse7": "pixverse-v7",
        "pixversev7": "pixverse-v7",
        "pixverse-video": "pixverse-v7",
    }

    @staticmethod
    def _validate_ming_image_tool_inputs(args: dict[str, Any], mode: str = "generate") -> None:
        def _has_value(val: Any) -> bool:
            return len(val) > 0 if isinstance(val, list) else val is not None

        if mode == "generate":
            image_inputs = (
                args.get("sourceImageIndex"),
                args.get("sourceImageIndices"),
                args.get("sourceImageUrl"),
                args.get("source_image_url"),
                args.get("startingImage"),
                args.get("starting_image_strength"),
                args.get("referenceImageIndex"),
                args.get("referenceImageIndices"),
                args.get("referenceImage"),
                args.get("referenceImages"),
                args.get("referenceImageUrl"),
                args.get("referenceImageUrls"),
                args.get("reference_image_url"),
                args.get("reference_image_urls"),
                args.get("contextImages"),
                args.get("contextImageIndices"),
                args.get("contextImageUrls"),
                args.get("controlNet"),
                args.get("mask_image_url"),
                args.get("markup_image_url"),
            )
            if any(_has_value(val) for val in image_inputs):
                raise ValueError(
                    "Ming Image 0.2 Design generate_image takes text only; "
                    "use edit_image with 1 reference image to edit."
                )
        else:
            if (
                args.get("transparentBackground") is True
                or args.get("transparent_background") is True
            ):
                raise ValueError(
                    "Ming Image 0.2 Design edits are opaque; transparent background is text to image only"
                )
            unsupported = (
                args.get("startingImage"),
                args.get("starting_image_strength"),
                args.get("controlNet"),
                args.get("mask_image_url"),
                args.get("markup_image_url"),
            )
            if any(_has_value(val) for val in unsupported):
                raise ValueError(
                    "Ming Image 0.2 Design does not support startingImage, controlNet, masks, or markup."
                )
            ref_fields = (
                args.get("sourceImageIndex"),
                args.get("sourceImageIndices"),
                args.get("sourceImageUrl"),
                args.get("source_image_url"),
                args.get("referenceImageIndex"),
                args.get("referenceImageIndices"),
                args.get("referenceImage"),
                args.get("referenceImages"),
                args.get("referenceImageUrl"),
                args.get("referenceImageUrls"),
                args.get("reference_image_url"),
                args.get("reference_image_urls"),
                args.get("contextImages"),
                args.get("contextImageIndices"),
                args.get("contextImageUrls"),
            )
            ref_count = sum(
                len(val) if isinstance(val, list) else (1 if val is not None else 0)
                for val in ref_fields
            )
            if ref_count > 1:
                raise ValueError("Ming Image 0.2 Design accepts at most 1 non-empty context image.")
            if (
                args.get("negative_prompt")
                or args.get("negativePrompt")
                or _has_value(args.get("loras"))
                or _has_value(args.get("loraStrengths"))
            ):
                raise ValueError(
                    "Ming Image 0.2 Design does not support negative prompts or LoRAs."
                )
        width = args.get("width")
        height = args.get("height")
        _validate_ming_image_size(
            width=width if _is_finite_number(width) else None,
            height=height if _is_finite_number(height) else None,
        )
        aspect_ratio = args.get("aspectRatio")
        if isinstance(aspect_ratio, str):
            match = re.match(
                r"^\s*([+-]?\d+(?:\.\d+)?)\s*[xX×]\s*([+-]?\d+(?:\.\d+)?)\s*$", aspect_ratio
            )
            if match:
                _validate_ming_image_size(width=float(match.group(1)), height=float(match.group(2)))

    @staticmethod
    def _selector_key(value: str) -> str:
        return "-".join(value.strip().lower().replace("_", "-").split())

    @classmethod
    def _resolve_model(cls, name: str, args: dict[str, Any]) -> str | None:
        video_tool = name in {"generate_video", "animate_photo", "sound_to_video", "video_to_video"}
        requested = args.get("videoModel") if video_tool else args.get("model")
        requested = requested or (args.get("video_model") if video_tool else None)
        if not isinstance(requested, str) or not requested.strip():
            return None
        key = cls._selector_key(requested)
        if name == "decompose_image":
            return MING_LAYER_MODEL_ID if key == "ming-image-design-layer" else requested
        if video_tool and key.startswith("happyhorse"):
            raise ValueError(HAPPYHORSE_RETIRED_MESSAGE)
        selectors = (
            cls._EDIT_SELECTORS
            if name == "edit_image"
            else cls._IMAGE_SELECTORS
            if name == "generate_image"
            else cls._SOUND_VIDEO_SELECTORS
            if name == "sound_to_video"
            else cls._V2V_SELECTORS
            if name == "video_to_video"
            else cls._IMAGE_VIDEO_SELECTORS
            if name == "animate_photo"
            or (name == "generate_video" and args.get("referenceImageIndices"))
            else cls._VIDEO_SELECTORS
            if name == "generate_video"
            else {}
        )
        resolved = selectors.get(requested, selectors.get(key, requested))
        if name == "video_to_video" and (
            is_wan3_model(resolved)
            or cls._selector_key(resolved) in {"wan3", "wan3.0", "wan3-video"}
        ):
            return None
        return resolved

    def __init__(self, projects: ProjectsApi) -> None:
        self.projects = projects

    async def execute(
        self, tool_call: dict[str, Any], options: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        options = normalize_params(options, **kwargs)
        name = tool_call.get("function", {}).get("name", "")
        if not is_sogni_tool_call(tool_call):
            raise ValueError(f"Not a Sogni tool call: {name}. Use is_sogni_tool_call() first.")
        if name not in self.DIRECT:
            return self._error(
                tool_call,
                f"Tool '{name}' must be executed via chat.hosted.create() or chat.runs.create().",
            )
        args = parse_tool_call_arguments(tool_call)
        try:
            requested = self._resolve_model(name, args)
            if name == "generate_image" and requested == MING_LAYER_MODEL_ID:
                raise ValueError(
                    "Use decompose_image with a source image for Ming Image 0.2 Design-Layer"
                )
            models = await self.projects.wait_for_models(10)
            media = (
                "audio"
                if name == "generate_music"
                else "video"
                if name in {"generate_video", "sound_to_video", "video_to_video"}
                else "image"
            )
            is_prism = (
                name == "generate_video"
                and isinstance(requested, str)
                and is_minimax_h3_prism_model(requested)
            )
            is_singularity_v3 = (
                name == "generate_video"
                and isinstance(requested, str)
                and is_minimax_h3_singularity_v3_model(requested)
            )
            mature_h3 = is_prism or is_singularity_v3
            mature_h3_label = (
                "MiniMax H3 Singularity V3" if is_singularity_v3 else "MiniMax H3 Prism"
            )
            candidates = [model for model in models if model.get("media", "image") == media]
            if media == "image" and any(
                m.get("id") in {MING_LAYER_MODEL_ID, KANDINSKY_IMAGESR2_MODEL_ID}
                for m in candidates
            ):
                candidates = [
                    m
                    for m in candidates
                    if m.get("id") not in {MING_LAYER_MODEL_ID, KANDINSKY_IMAGESR2_MODEL_ID}
                ]
                if not candidates:
                    raise RuntimeError(
                        "No compatible image models currently available on the network"
                    )
            music_order = self.MUSIC_MODEL_IDS
            if name == "generate_music":
                # A model-less track longer than Music 3's 300 s ceiling goes to
                # ACE-Step, the only models that can render it.
                duration = args.get("duration")
                if (
                    not requested
                    and isinstance(duration, (int, float))
                    and duration > self.MINIMAX_MUSIC3_MAX_DURATION_SECONDS
                ):
                    music_order = tuple(m for m in music_order if m != "minimax_music3")
                candidates = [model for model in candidates if model.get("id") in music_order]
                if not candidates:
                    raise RuntimeError(
                        "No compatible audio models currently available on the network"
                    )
            available = {model.get("id") for model in candidates}
            if media == "video" and requested == "pixverse-v7" and requested not in available:
                return self._error(tool_call, "The requested PixVerse V7 model is unavailable.")
            if mature_h3 and options.get("safeContentFilter") is not False:
                return self._error(
                    tool_call, f"{mature_h3_label} requires the Sensitive Content Filter off."
                )
            if mature_h3 and requested not in available:
                return self._error(
                    tool_call, f"The requested {mature_h3_label} model is unavailable."
                )
            if requested and requested in available:
                model_id = requested
            elif (
                name == "generate_video"
                and is_minimax_h3_reference_model(requested or "")
                and self._VIDEO_SELECTORS["minimax-h3-r2v"] in available
            ):
                model_id = self._VIDEO_SELECTORS["minimax-h3-r2v"]
            elif name == "generate_music":
                model_id = next(m for m in music_order if m in available)
            else:
                # Seedream, Ming Design, and MOSS Steppe 2x are selected explicitly by name.
                model_id = max(
                    (
                        model
                        for model in candidates
                        if not is_seedream_model(model.get("id"))
                        and not is_minimax_h3_prism_model(model.get("id"))
                        and not is_minimax_h3_singularity_v3_model(model.get("id"))
                        and model.get("id")
                        not in {MING_IMAGE_DESIGN_MODEL_ID, MOSS_IMAGE_STEPPE_2X_MODEL_ID}
                    ),
                    key=lambda model: model.get("workerCount", 0),
                )["id"]
            project_params: dict[str, Any] = {
                "type": media,
                "modelId": model_id,
                "positivePrompt": args.get("prompt", ""),
                "numberOfMedia": max(
                    1,
                    min(
                        16,
                        round(
                            args.get(
                                "numberOfVariations",
                                args.get("number_of_variations", options.get("numberOfMedia", 1)),
                            )
                        ),
                    ),
                ),
            }
            # Seedream takes no negative prompt or seed.
            takes_sampling = not is_seedream_model(model_id)
            negative_prompt = args.get("negativePrompt", args.get("negative_prompt"))
            if negative_prompt and takes_sampling:
                project_params["negativePrompt"] = negative_prompt
            for source, target in (
                ("duration", "duration"),
                ("width", "width"),
                ("height", "height"),
                ("seed", "seed"),
                ("bpm", "bpm"),
                ("lyrics", "lyrics"),
                ("keyscale", "keyscale"),
                ("outputFormat", "outputFormat"),
                ("output_format", "outputFormat"),
            ):
                if model_id == "minimax_music3" and source in self._ACE_ONLY_MUSIC_ARGS:
                    continue
                if source == "seed" and not takes_sampling:
                    continue
                if args.get(source) is not None:
                    project_params[target] = args[source]
            if media == "image":
                if model_id == MING_IMAGE_DESIGN_MODEL_ID:
                    self._validate_ming_image_tool_inputs(
                        args, mode="edit" if name == "edit_image" else "generate"
                    )
                # Mirrors sogni-client's applyHostedImageOptions (5.41.0).
                quality = args.get("gpt_image_quality", args.get("gptImageQuality"))
                if isinstance(quality, str) and quality.strip():
                    project_params["gptImageQuality"] = quality.strip().lower()
                if args.get("mask_image_url") is not None:
                    project_params["gptImageMaskUrl"] = args["mask_image_url"]
                background = args.get("gpt_image_background", args.get("gptImageBackground"))
                if isinstance(background, str) and background.strip():
                    project_params["gptImageBackground"] = background.strip().lower()
                compression = args.get(
                    "gpt_image_output_compression", args.get("gptImageOutputCompression")
                )
                if compression is not None:
                    project_params["gptImageOutputCompression"] = compression
                transparent_bg = args.get(
                    "transparentBackground", args.get("transparent_background")
                )
                if transparent_bg is True:
                    if model_id != MING_IMAGE_DESIGN_MODEL_ID:
                        raise ValueError(
                            "Transparent background is only available for Ming Image 0.2 Design"
                        )
                    project_params["transparentBackground"] = True
            if media == "video":
                # Seedance 2.5/2.6, MiniMax H3, and HappyWan export/task options;
                # projects.create validates them.
                return_last_frame = args.get("returnLastFrame", args.get("return_last_frame"))
                if return_last_frame is not None:
                    project_params["returnLastFrame"] = return_last_frame
                forecast_cache = args.get("forecastCache", args.get("forecast_cache"))
                if forecast_cache is not None:
                    project_params["forecastCache"] = forecast_cache
                reference_task_type = args.get("referenceTaskType", args.get("reference_task_type"))
                if (
                    reference_task_type is None
                    and name == "video_to_video"
                    and is_happywan_model(model_id)
                ):
                    reference_task_type = "edit"
                if reference_task_type is not None:
                    project_params["referenceTaskType"] = reference_task_type
                if args.get("ratio") is not None:
                    project_params["ratio"] = args["ratio"]
                project_params.setdefault("fps", 30 if is_wan3_model(model_id) else 24)
                project_params.setdefault("duration", 6 if is_minimax_h3_model(model_id) else 5)
                if model_id == "pixverse-v7":
                    _apply_pixverse_video_options(project_params, args, options)
                if is_happywan_model(model_id):
                    project_params.setdefault("width", 1920)
                    project_params.setdefault("height", 1080)
                elif is_seedance26_model(model_id) or is_pixverse_model(model_id):
                    # Seedance 2.6 and PixVerse V7 default to 720p like the JS SDK.
                    project_params.setdefault("width", 1280)
                    project_params.setdefault("height", 720)
                else:
                    project_params.setdefault("width", 768)
                    project_params.setdefault("height", 512)
            if mature_h3:
                project_params["disableNSFWFilter"] = True
                for field in (
                    "referenceImage",
                    "contextImages",
                    "referenceVideo",
                    "referenceVideos",
                    "referenceAudio",
                    "referenceAudios",
                ):
                    if options.get(field) is not None:
                        project_params[field] = options[field]
            if options.get("tokenType"):
                project_params["tokenType"] = options["tokenType"]
            if options.get("network"):
                project_params["network"] = options["network"]
            on_progress = options.get("onProgress")
            if callable(on_progress):
                on_progress({"status": "creating", "percent": 0})
            project = await self.projects.create(project_params)
            if callable(on_progress):
                project.on(
                    "progress",
                    lambda percent: on_progress({"status": "processing", "percent": percent}),
                )
                on_progress({"status": "queued", "percent": 0})
            timeout = float(options.get("timeout", 30 * 60))
            urls = await project.wait_for_completion(timeout)
            if callable(on_progress):
                on_progress({"status": "completed", "percent": 100, "resultUrls": urls})
            result: dict[str, Any] = {"success": True, "media_type": media, "urls": urls}
            if any(job.last_frame_url for job in project.jobs):
                result["lastFrameUrls"] = [job.last_frame_url for job in project.jobs]
            result.update({"model": model_id, "prompt": args.get("prompt", "")})
            content = json.dumps(result)
            return {
                "toolCallId": tool_call.get("id"),
                "toolName": name,
                "success": True,
                "resultUrls": urls,
                "content": content,
            }
        except Exception as error:
            return self._error(tool_call, str(error))

    async def execute_all(
        self,
        tool_calls: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        options = {**(options or {}), **kwargs}
        if sum(call.get("function", {}).get("name") in self.DIRECT for call in tool_calls) > 8:
            raise ValueError("Too many Sogni tool calls in a single round; maximum is 8")
        results = []
        for tool_call in tool_calls:
            if is_sogni_tool_call(tool_call):
                execute_options = dict(options)
                on_tool_progress = options.get("on_tool_progress") or options.get("onToolProgress")
                if callable(on_tool_progress):
                    execute_options["onProgress"] = (
                        lambda progress, current=tool_call, callback=on_tool_progress: callback(
                            current, progress
                        )
                    )
                results.append(await self.execute(tool_call, execute_options))
            elif callable(options.get("on_tool_call") or options.get("onToolCall")):
                handler = options.get("on_tool_call") or options.get("onToolCall")
                try:
                    content = await handler(tool_call)
                    results.append(
                        {
                            "toolCallId": tool_call.get("id"),
                            "toolName": tool_call.get("function", {}).get("name"),
                            "success": True,
                            "resultUrls": [],
                            "content": content,
                        }
                    )
                except Exception as error:
                    results.append(self._error(tool_call, str(error)))
            else:
                results.append(self._error(tool_call, "No handler for non-Sogni tool call"))
        return results

    executeAll = execute_all

    @staticmethod
    def _error(tool_call: dict[str, Any], error: str) -> dict[str, Any]:
        return {
            "toolCallId": tool_call.get("id"),
            "toolName": tool_call.get("function", {}).get("name"),
            "success": False,
            "resultUrls": [],
            "content": json.dumps({"success": False, "error": error}),
            "error": error,
        }


class _Completions:
    def __init__(self, api: ChatApi) -> None:
        self._api = api

    async def create(self, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        return await self._api.create_completion(normalize_params(params, **kwargs))


class _Hosted:
    def __init__(self, api: ChatApi) -> None:
        self._api = api

    async def create(self, params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        return await self._api.create_hosted_completion(normalize_params(params, **kwargs))

    async def execute_tool(
        self, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        return await self._api.execute_hosted_tool(normalize_params(params, **kwargs))

    executeTool = execute_tool


class _Runs:
    def __init__(self, api: ChatApi) -> None:
        self._api = api

    async def create(self, params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        return await self._api.create_chat_run(normalize_params(params, **kwargs))

    async def get(self, run_id: str) -> dict[str, Any]:
        return await self._api.get_chat_run(run_id)

    async def cancel(self, run_id: str, reason: str | None = None) -> dict[str, Any]:
        return await self._api.cancel_chat_run(run_id, reason)

    async def confirm_cost(
        self, run_id: str, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Confirm or cancel a run paused for cost approval.

        Accepts ``tool_call_id``, ``decision`` (``"confirm"`` or ``"cancel"``),
        ``accepted_cost_preview`` (required by the server to confirm),
        ``overrides``, ``reason``, and ``idempotency_key``; the JavaScript-style
        names are accepted too. See ``ChatApi.confirm_chat_run_cost``.
        """
        return await self._api.confirm_chat_run_cost(run_id, normalize_params(params, **kwargs))

    confirmCost = confirm_cost

    def stream_events(
        self,
        run_id: str,
        *,
        last_event_id: int | str | None = None,
        lastEventId: int | str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        resume_id = last_event_id if last_event_id is not None else lastEventId
        return self._api.stream_chat_run_events(run_id, resume_id)

    streamEvents = stream_events


class ChatApi(EventEmitter):
    def __init__(self, client: ApiClient, projects: ProjectsApi) -> None:
        super().__init__()
        self.client = client
        self.projects = projects
        self.tools = ChatToolsApi(projects)
        self.completions = _Completions(self)
        self.hosted = _Hosted(self)
        self.runs = _Runs(self)
        self._active_streams: dict[str, ChatStream] = {}
        # Jobs whose request has not reached the socket yet (`send` may be
        # waiting out a reconnect).
        self._unsent_jobs: set[str] = set()
        # Jobs that were in flight when the transport dropped and have not been
        # confirmed alive since.
        self._jobs_awaiting_reconnect: set[str] = set()
        self._transport_grace_timer: asyncio.TimerHandle | None = None
        # Transport-recovery timing. Overridable so regression tests can run the
        # flow in fractions of a second.
        self._transport_tuning = {"grace_seconds": LLM_TRANSPORT_GRACE_SECONDS}
        self._models: dict[str, dict[str, Any]] = {}
        socket = client.socket
        socket.on("jobTokens", self._handle_tokens)
        socket.on("llmJobResult", self._handle_result)
        socket.on("llmJobError", self._handle_error)
        socket.on("jobState", self._handle_state)
        socket.on("swarmLLMModels", self._handle_models)
        socket.on("authenticated", self._handle_socket_authenticated)
        client.on("connecting", self._handle_transport_lost)
        client.on("disconnected", self._handle_transport_closed)

    @property
    def models(self) -> dict[str, dict[str, Any]]:
        return {key: dict(value) for key, value in self._models.items()}

    async def wait_for_models(self, timeout: float = 10) -> dict[str, dict[str, Any]]:
        if self._models:
            return self.models
        future: asyncio.Future[dict[str, dict[str, Any]]] = (
            asyncio.get_running_loop().create_future()
        )

        def ready(models: dict[str, dict[str, Any]]) -> None:
            if models and not future.done():
                future.set_result(models)

        remove = self.on("modelsUpdated", ready)
        try:
            return await asyncio.wait_for(future, timeout)
        except asyncio.TimeoutError as error:
            raise TimeoutError("Timeout waiting for LLM models") from error
        finally:
            remove()

    waitForModels = wait_for_models

    async def estimate_cost(
        self, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        data = normalize_params(params, **kwargs)
        messages = await normalize_vision_messages(data["messages"])
        stripped = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                content = [
                    {"type": "image_url", "image_url": {"url": "[image]"}}
                    if isinstance(part, dict) and part.get("type") == "image_url"
                    else part
                    for part in content
                ]
            stripped.append({**message, "content": content})
        serialized = json.dumps(stripped, separators=(",", ":"), ensure_ascii=False)
        # JavaScript's string length counts UTF-16 code units. Counting the
        # encoded units keeps the server estimate identical for non-BMP text.
        javascript_length = len(serialized.encode("utf-16-le")) // 2
        input_tokens = (javascript_length + 3) // 4
        max_output = data.get("maxTokens") or data.get("max_tokens")
        if max_output is None:
            info = self._models.get(data["model"], {})
            defaults = info.get("maxOutputTokens", {})
            complex_thinking = data.get("think") is True and data.get("taskProfile") in {
                "coding",
                "reasoning",
            }
            max_output = defaults.get("thinkingComplexDefault") if complex_thinking else None
            max_output = max_output or defaults.get("default") or 4096
        path = "/".join(
            quote(str(item), safe="")
            for item in (
                data.get("tokenType", "sogni"),
                data["model"],
                input_tokens,
                max_output,
            )
        )
        response = await self.client.socket.get(f"/api/v1/job-llm/estimate/{path}")
        quote_data = response["quote"]
        return {
            "costInUSD": quote_data["costInUSD"],
            "costInSogni": quote_data["costInSogni"],
            "costInSpark": quote_data["costInSpark"],
            "costInToken": quote_data["costInToken"],
            "inputTokens": quote_data["inputTokens"],
            "outputTokens": quote_data["outputTokens"],
        }

    estimateCost = estimate_cost

    async def create_completion(self, params: dict[str, Any]) -> ChatStream | dict[str, Any]:
        if params.get("autoExecuteTools"):
            if params.get("stream"):
                raise ValueError("autoExecuteTools is not supported with stream=True")
            return await self._completion_with_tools(params)
        job_id = new_id()
        messages = await normalize_vision_messages(params["messages"])
        request: dict[str, Any] = {
            "jobID": job_id,
            "type": "llm",
            "model": params["model"],
            "messages": messages,
            "appSource": params.get("appSource") or self.client.app_source,
            "max_tokens": params.get("maxTokens", params.get("max_tokens")),
            "temperature": params.get("temperature"),
            "top_p": params.get("topP", params.get("top_p")),
            "top_k": params.get("topK", params.get("top_k")),
            "min_p": params.get("minP", params.get("min_p")),
            "stream": params.get("stream"),
            "repetition_penalty": params.get("repetitionPenalty", params.get("repetition_penalty")),
            "frequency_penalty": params.get("frequencyPenalty", params.get("frequency_penalty")),
            "presence_penalty": params.get("presencePenalty", params.get("presence_penalty")),
            "stop": params.get("stop"),
            "tokenType": params.get("tokenType"),
            "tools": params.get("tools"),
            "tool_choice": params.get("toolChoice", params.get("tool_choice")),
            "sogni_tools": "creative-tools"
            if str(params.get("sogniTools", params.get("sogni_tools", ""))).lower() == "rich"
            else params.get("sogniTools", params.get("sogni_tools")),
            "sogni_tool_execution": params.get(
                "sogniToolExecution", params.get("sogni_tool_execution")
            ),
            "taskProfile": params.get("taskProfile"),
            "response_format": params.get("responseFormat", params.get("response_format")),
            **workload_attribution_to_wire_fields(
                _resolve_attribution(self.client, params.get("attribution"), job_id)
            ),
        }
        if params.get("safeContentFilter") is not None:
            request["safeContentFilter"] = params["safeContentFilter"]
        if params.get("billingMode"):
            request["billingMode"] = params["billingMode"]
        if "think" in params:
            request["chat_template_kwargs"] = {"enable_thinking": bool(params["think"])}
        request = {key: value for key, value in request.items() if value is not None}
        stream = ChatStream(job_id)
        self._active_streams[job_id] = stream
        self._unsent_jobs.add(job_id)
        try:
            await self.client.socket.send("llmJobRequest", request)
        except Exception as error:
            self._active_streams.pop(job_id, None)
            # Nothing reached the server, so nothing was charged: safe to send again.
            raise ChatJobError(
                f"{TRANSPORT_LOST_MESSAGE} ({str(error) or type(error).__name__})",
                error_type="transport_lost",
                job_id=job_id,
            ) from error
        finally:
            self._unsent_jobs.discard(job_id)
        if params.get("stream"):
            return stream
        try:
            return await stream.wait(300)
        except asyncio.TimeoutError as error:
            self._active_streams.pop(job_id, None)
            raise TimeoutError(f"Chat completion timed out after 300s (jobID: {job_id})") from error

    async def _completion_with_tools(self, params: dict[str, Any]) -> dict[str, Any]:
        messages = list(params["messages"])
        history = []
        for round_index in range(int(params.get("maxToolRounds", 5))):
            result = await self.create_completion(
                {**params, "messages": messages, "stream": False, "autoExecuteTools": False}
            )
            if result.get("finishReason") != "tool_calls" or not result.get("tool_calls"):
                if history:
                    result["toolHistory"] = history
                return result
            results = await self.tools.execute_all(
                result["tool_calls"],
                tokenType=params.get("tokenType"),
                onToolCall=params.get("onToolCall"),
                onToolProgress=params.get("onToolProgress"),
            )
            history.append(
                {"round": round_index, "toolCalls": result["tool_calls"], "toolResults": results}
            )
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": result.get("content"),
                        "tool_calls": result["tool_calls"],
                    },
                    *[
                        {
                            "role": "tool",
                            "content": tool_result["content"],
                            "tool_call_id": tool_call["id"],
                            "name": tool_call["function"]["name"],
                        }
                        for tool_call, tool_result in zip(
                            result["tool_calls"], results, strict=True
                        )
                    ],
                ]
            )
        raise RuntimeError(f"Max tool calling rounds ({params.get('maxToolRounds', 5)}) exceeded")

    async def create_hosted_completion(self, params: dict[str, Any]) -> dict[str, Any]:
        if params.get("stream"):
            raise ValueError("chat.hosted.create currently supports non-streaming requests only.")
        messages = await normalize_vision_messages(params["messages"])
        template_kwargs = params.get("chatTemplateKwargs", params.get("chat_template_kwargs"))
        if template_kwargs is None and "think" in params:
            template_kwargs = {"enable_thinking": bool(params["think"])}
        body = {
            "model": params["model"],
            "messages": messages,
            "app_source": params.get("appSource", params.get("app_source"))
            or self.client.app_source,
            "max_tokens": params.get("maxTokens", params.get("max_tokens")),
            "temperature": params.get("temperature"),
            "top_p": params.get("topP", params.get("top_p")),
            "top_k": params.get("topK", params.get("top_k")),
            "min_p": params.get("minP", params.get("min_p")),
            "repetition_penalty": params.get("repetitionPenalty", params.get("repetition_penalty")),
            "frequency_penalty": params.get("frequencyPenalty", params.get("frequency_penalty")),
            "presence_penalty": params.get("presencePenalty", params.get("presence_penalty")),
            "stop": params.get("stop"),
            "token_type": params.get("tokenType", params.get("token_type")),
            "billingMode": params.get("billingMode"),
            "tools": params.get("tools"),
            "tool_choice": params.get("toolChoice", params.get("tool_choice")),
            "sogni_tools": params.get("sogniTools", params.get("sogni_tools")),
            "sogni_tool_execution": params.get(
                "sogniToolExecution", params.get("sogni_tool_execution")
            ),
            "task_profile": params.get("taskProfile", params.get("task_profile")),
            "media_references": params.get("mediaReferences", params.get("media_references")),
            "api_media_references": params.get(
                "apiMediaReferences", params.get("api_media_references")
            ),
            "safe_content_filter": params.get(
                "safeContentFilter", params.get("safe_content_filter")
            ),
            "chat_template_kwargs": template_kwargs,
            "response_format": params.get("responseFormat", params.get("response_format")),
        }
        if str(body.get("sogni_tools", "")).lower() == "rich":
            body["sogni_tools"] = "creative-tools"
        app_source = body["app_source"]
        headers = _attribution_headers(self.client, app_source, params.get("attribution"), new_id())
        try:
            return await self.client.rest.post(
                "/v1/chat/completions", body, headers=headers, timeout=300
            )
        except ApiError as error:
            extracted = extract_chat_job_error_fields(error.payload)
            if extracted:
                raise ChatJobError(
                    str(error),
                    status=error.status,
                    payload=error.payload,
                    retry_after=error.retry_after,
                    details=error.details,
                    **{key: value for key, value in extracted.items() if key != "message"},
                ) from error
            raise

    async def execute_hosted_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        app_source = params.get("appSource", params.get("app_source")) or self.client.app_source
        return await self.client.rest.post(
            "/v1/creative-agent/tools/execute",
            {
                "tool": params["tool"],
                "arguments": params.get("arguments", {}),
                "app_source": app_source,
                "token_type": params.get("tokenType", params.get("token_type")),
                "safe_content_filter": params.get(
                    "safeContentFilter", params.get("safe_content_filter")
                ),
            },
            headers=_attribution_headers(
                self.client, app_source, params.get("attribution"), new_id()
            ),
            timeout=300,
        )

    async def _run_request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        try:
            return await self.client.rest.request(method, path, json_body=body, headers=headers)
        except ApiError as error:
            extracted = extract_chat_job_error_fields(error.payload)
            if extracted:
                raise ChatJobError(
                    str(error),
                    status=error.status,
                    payload=error.payload,
                    retry_after=error.retry_after,
                    details=error.details,
                    **{key: value for key, value in extracted.items() if key != "message"},
                ) from error
            raise

    async def create_chat_run(self, params: dict[str, Any]) -> dict[str, Any]:
        assert_chat_run_external_media(params)
        body = {
            "messages": params["messages"],
            "tools": params.get("tools"),
            "tool_choice": params.get("toolChoice"),
            "model": params.get("model"),
            "sampling": params.get("sampling"),
            "media_references": params.get("mediaReferences"),
            "media_context": params.get("mediaContext"),
            "max_estimated_capacity_units": params.get("maxEstimatedCapacityUnits"),
            "confirm_cost": params.get("confirmCost"),
            "session_id": params.get("sessionId"),
            "client_message_id": params.get("clientMessageId"),
            "token_type": params.get("tokenType"),
            "billing_mode": params.get("billingMode"),
            "app_source": params.get("appSource") or self.client.app_source,
            "runtime_config": params.get("runtimeConfig"),
        }
        operation_id = params.get("idempotencyKey") or new_id()
        headers = _attribution_headers(
            self.client, body["app_source"], params.get("attribution"), operation_id
        )
        if params.get("idempotencyKey"):
            headers["Idempotency-Key"] = params["idempotencyKey"]
        response = await self._run_request("POST", "/v1/chat/runs", body, headers)
        return response["data"]["run"]

    async def get_chat_run(self, run_id: str) -> dict[str, Any]:
        response = await self._run_request("GET", f"/v1/chat/runs/{quote(run_id, safe='')}")
        return response["data"]["run"]

    async def cancel_chat_run(self, run_id: str, reason: str | None = None) -> dict[str, Any]:
        response = await self._run_request(
            "POST",
            f"/v1/chat/runs/{quote(run_id, safe='')}/cancel",
            {"reason": reason} if reason else {},
        )
        return response["data"]["run"]

    async def confirm_chat_run_cost(self, run_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """Resume a durable chat run paused for cost approval.

        To confirm, pass ``accepted_cost_preview``: the preview the user approved,
        read from ``run["waiting"]["details"]["costApprovalPreview"]`` or from
        ``event["payload"]["details"]["costApprovalPreview"]`` on the
        ``run_waiting_for_user`` event, sent back unchanged. The server rejects a
        confirm without it (HTTP 400) or with an expired or changed preview
        (HTTP 409). The client never fills it in for you. Cancelling needs no
        preview. ``idempotency_key`` is sent as the ``Idempotency-Key`` header.
        """
        body: dict[str, Any] = {
            "tool_call_id": params["toolCallId"],
            "decision": params["decision"],
            "overrides": params.get("overrides"),
            "reason": params.get("reason"),
        }
        accepted_cost_preview = params.get("acceptedCostPreview")
        if accepted_cost_preview is not None:
            body["acceptedCostPreview"] = (
                dict(accepted_cost_preview)
                if isinstance(accepted_cost_preview, Mapping)
                else accepted_cost_preview
            )
        idempotency_key = params.get("idempotencyKey")
        headers = {"Idempotency-Key": str(idempotency_key)} if idempotency_key else None
        response = await self._run_request(
            "POST",
            f"/v1/chat/runs/{quote(run_id, safe='')}/confirm-cost",
            body,
            headers,
        )
        return response["data"]["run"]

    async def stream_chat_run_events(
        self, run_id: str, last_event_id: int | str | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        headers = {"Accept": "text/event-stream"}
        if last_event_id is not None:
            headers["Last-Event-ID"] = str(last_event_id)
        buffer: list[str] = []
        async for line in self.client.rest.stream_lines(
            f"/v1/chat/runs/{quote(run_id, safe='')}/events/stream",
            headers=headers,
            timeout=None,
        ):
            if line:
                buffer.append(line)
                continue
            for frame in parse_sse_chunk("\n".join(buffer)):
                buffer.clear()
                if frame["event"] == "run_status" or frame["data"] is None:
                    continue
                if isinstance(frame["data"], dict):
                    yield frame["data"]
        if buffer:
            for frame in parse_sse_chunk("\n".join(buffer)):
                if frame["event"] != "run_status" and isinstance(frame["data"], dict):
                    yield frame["data"]

    def _handle_models(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        self._models = {
            model_id: ({"workers": value} if isinstance(value, (int, float)) else value)
            for model_id, value in data.items()
        }
        self.emit("modelsUpdated", self.models)

    def _handle_transport_lost(self, _data: Any = None) -> None:
        """The socket dropped and a reconnect is scheduled.

        The server may keep each in-flight job and hand it back (same app-id,
        inside its grace window), or it may be gone (the socket restarted). Wait
        for the reconnect to say which; never wait longer than the server would
        have kept the job.
        """

        for job_id in self._active_streams:
            if job_id not in self._unsent_jobs:
                self._jobs_awaiting_reconnect.add(job_id)
        if self._jobs_awaiting_reconnect and self._transport_grace_timer is None:
            self._transport_grace_timer = asyncio.get_running_loop().call_later(
                float(self._transport_tuning["grace_seconds"]), self._transport_grace_elapsed
            )

    def _transport_grace_elapsed(self) -> None:
        self._transport_grace_timer = None
        self._fail_jobs_awaiting_reconnect()

    def _handle_transport_closed(self, data: Any) -> None:
        # A duplicate-app-id handoff keeps the app-id alive on another
        # connection; treat it like a reconnect. Any other terminal close ends
        # the session, and no event will ever finish these streams.
        code = data.get("code") if isinstance(data, dict) else None
        self._handle_transport_lost()
        if code == SWITCH_CONNECTION:
            return
        self._fail_jobs_awaiting_reconnect()

    def _handle_socket_authenticated(self, data: Any) -> None:
        if not self._jobs_awaiting_reconnect or not isinstance(data, dict):
            return
        active = data.get("activeLLMJobIDs")
        if not isinstance(active, list):
            return
        live = {str(job_id).upper() for job_id in active}
        gone = [job_id for job_id in self._jobs_awaiting_reconnect if job_id.upper() not in live]
        self._jobs_awaiting_reconnect.clear()
        self._clear_transport_grace_timer()
        for job_id in gone:
            self._fail_transport_lost(job_id)

    def _fail_jobs_awaiting_reconnect(self) -> None:
        job_ids = list(self._jobs_awaiting_reconnect)
        self._jobs_awaiting_reconnect.clear()
        self._clear_transport_grace_timer()
        for job_id in job_ids:
            self._fail_transport_lost(job_id)

    def _fail_transport_lost(self, job_id: str) -> None:
        self._handle_error(
            {"jobID": job_id, "error": "transport_lost", "error_message": TRANSPORT_LOST_MESSAGE}
        )

    def _mark_job_alive(self, job_id: str) -> None:
        """The job produced a frame, so it survived the gap; stop watching it."""

        if job_id not in self._jobs_awaiting_reconnect:
            return
        self._jobs_awaiting_reconnect.discard(job_id)
        if not self._jobs_awaiting_reconnect:
            self._clear_transport_grace_timer()

    def _clear_transport_grace_timer(self) -> None:
        if self._transport_grace_timer is not None:
            self._transport_grace_timer.cancel()
            self._transport_grace_timer = None

    def _handle_tokens(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        stream = self._active_streams.get(data.get("jobID"))
        if not stream:
            return
        self._mark_job_alive(data["jobID"])
        chunk = {
            "jobID": data["jobID"],
            "content": data.get("content", ""),
            "role": data.get("role"),
            "finishReason": data.get("finishReason"),
            "usage": data.get("usage"),
            "tool_calls": data.get("tool_calls"),
        }
        stream._push_chunk(chunk)
        self.emit("token", chunk)

    def _handle_result(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        stream = self._active_streams.pop(data.get("jobID"), None)
        if not stream:
            return
        self._mark_job_alive(data["jobID"])
        stream._complete(
            data.get("timeTaken", 0),
            data.get("usage"),
            worker_name=data.get("workerName"),
            cost=data.get("cost"),
        )
        if stream.final_result:
            self.emit("completed", stream.final_result)

    def _handle_error(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        stream = self._active_streams.pop(data.get("jobID"), None)
        if not stream:
            return
        self._mark_job_alive(data["jobID"])
        error = ChatJobError(
            data.get("error_message") or str(data.get("error")),
            code=data.get("error_code"),
            error_type=str(data.get("error")) if data.get("error") is not None else None,
            job_id=data.get("jobID"),
            payload=data,
            subscription_limit=data.get("subscriptionLimit"),
            required_plans=data.get("requiredPlans"),
            feature=data.get("feature"),
            limitation=data.get("limitation"),
        )
        stream._fail(error)
        self.emit(
            "error",
            {
                "jobID": data.get("jobID"),
                "error": str(data.get("error")),
                "errorCode": data.get("error_code"),
                "message": str(error),
                "workerName": data.get("workerName"),
            },
        )

    def _handle_state(self, data: Any) -> None:
        if not isinstance(data, dict) or data.get("jobID") not in self._active_streams:
            return
        stream = self._active_streams[data["jobID"]]
        self._mark_job_alive(data["jobID"])
        if data.get("workerName"):
            stream._worker_name = data["workerName"]
        self.emit(
            "jobState",
            {
                "jobID": data["jobID"],
                "type": data.get("type"),
                "workerName": data.get("workerName"),
                "queuePosition": data.get("queuePosition"),
                "modelId": data.get("modelId"),
                "estimatedCost": data.get("estimatedCost"),
            },
        )
