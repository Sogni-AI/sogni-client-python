"""Public exception and error helpers."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

SUBSCRIPTION_ERROR_CODES = {
    "NOT_ENTITLED": 4078,
    "QUEUE_CAP": 4079,
    "GRACE_RETRY": 4080,
    "SUBSCRIPTION_FEATURE_REQUIRES_UPGRADE": 4081,
}

API_KEY_ERROR_CODES = {
    "KEY_UNUSABLE": 4200,
    "LIMIT_CHECK_UNAVAILABLE": 4201,
    "DAILY_LIMIT": 4202,
    "MONTHLY_LIMIT": 4203,
    "LIFETIME_LIMIT": 4204,
    "MODEL_NOT_ALLOWED": 4205,
    "IP_NOT_ALLOWED": 4206,
}

# Socket error code for a job refused because its model requires a one-time
# likeness and consent agreement the account has not accepted. Seedance 2.5
# Uncensored (``seedance-2-5-uncensored``), Seedance 2.0 Mini Uncensored
# (``seedance-2-0-mini-uncensored``), and Seedance 2.6 Uncensored and 2.6 Flash
# Uncensored (``seedance-2-6-uncensored``, ``seedance-2-6-flash-uncensored``)
# require one and share the same agreement (key ``seedance-2-5-uncensored``).
# The error carries ``consentRequired``
# (``{"key", "version", "modelId"}``, where ``modelId`` names the refused model)
# so apps can open the agreement. It is accepted in a Sogni app; the SDK never accepts it and
# API-key sessions cannot. Until it is accepted every job for the model fails the
# same way, so do not retry. Price estimates are not gated.
MODEL_CONSENT_REQUIRED_ERROR_CODE = 4103

# Socket error code for a job or price estimate refused because its model is not
# yet available on this network (for example a model released to staging but
# held in production). The error's message is the socket's wording, which names
# models to try instead; show it as is. Not retryable: the model stays refused
# until the server makes it available.
MODEL_NOT_YET_AVAILABLE_ERROR_CODE = 4104

# REST error code ``account.login()`` raises when the account was deleted and
# signing in can restore it. It arrives as an ``ApiError`` with HTTP status 400
# and ``error_code`` set to this code; ``details["deletedAt"]`` is when the
# account was deleted, in Unix seconds. Ask the person whether to restore the
# account. If they agree, call ``login()`` again with the same username and
# password and ``restore_deleted_account=True``: the account is restored and the
# call signs in as usual. The error's message reads as is for apps that do not
# handle this code.
ACCOUNT_RESTORABLE_ERROR_CODE = 196

# Error codes for projects with encrypted media:
#
# - ``UNSUPPORTED`` (4098): media encryption is not available for this project.
#   Create it without media encryption.
# - ``NO_WORKER_AVAILABLE`` (4096): no capacity for an encrypted project on this
#   model right now. Retry shortly, or create it without media encryption.
# - ``RESUME_FAILED`` (4099): the project could not be resumed. Submit it again.
MEDIA_ENCRYPTION_ERROR_CODES = {
    "UNSUPPORTED": 4098,
    "NO_WORKER_AVAILABLE": 4096,
    "RESUME_FAILED": 4099,
}

# Error types for an LLM request that did not complete because the connection to
# Sogni was interrupted, not because of the request itself:
#
# - ``server_restarting``: the socket server restarted (a platform release) and
#   refunded the request, or refused it while shutting down.
# - ``transport_lost``: the request could not be sent, or it was in flight when
#   the socket dropped and the server no longer had it after reconnecting.
#
# Send the request again as a new request. The SDK waits for the reconnect before
# sending, so an immediate retry is fine.
RETRYABLE_CHAT_ERROR_TYPES: tuple[str, ...] = ("server_restarting", "transport_lost")


# Optional fields a Sogni REST error may carry next to ``message`` and
# ``errorCode``. Mirrors sogni-client's ``lib/apiErrorFields.ts`` so both clients
# read a wait, and refuse a malformed one, the same way.
_DELTA_SECONDS = re.compile(r"^\d+$", re.ASCII)
_HTTP_DATE_TIME = re.compile(r"\d{2}:\d{2}:\d{2}", re.ASCII)
_HTTP_DATE_WORD = re.compile(r"[A-Za-z]{3}")
# JavaScript's Number.MAX_SAFE_INTEGER: the TypeScript client ignores a larger
# delta-seconds value, so this one does too.
_MAX_SAFE_INTEGER = 2**53 - 1


def normalize_retry_after_seconds(value: Any) -> int | float | None:
    """A wait in seconds, or ``None`` when the value is not a usable one."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def parse_retry_after_header(value: Any, now: datetime | None = None) -> int | None:
    """Parse an HTTP ``Retry-After`` header into whole seconds from now.

    Accepts both forms the header allows, delta-seconds (``"120"``) and an
    HTTP-date, and returns ``None`` for anything else. A date already in the
    past reads as ``0``.
    """

    if not isinstance(value, str):
        return None
    header = value.strip()
    if not header:
        return None
    if _DELTA_SECONDS.match(header):
        seconds = int(header)
        return seconds if seconds <= _MAX_SAFE_INTEGER else None
    # Only hand the date parser something shaped like an HTTP-date: a day or
    # month word and an HH:MM:SS time. "1.5", "-5" and "1e3" are not waits.
    if not _HTTP_DATE_WORD.search(header) or not _HTTP_DATE_TIME.search(header):
        return None
    try:
        at = parsedate_to_datetime(header)
    except (TypeError, ValueError, IndexError):
        return None
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    current = now if now is not None else datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return max(0, math.ceil((at - current).total_seconds()))


def normalize_error_details(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def api_error_extras(body: Any) -> dict[str, Any]:
    """The optional fields of an error body, validated; absent fields are omitted."""

    if not isinstance(body, dict):
        return {}
    extras: dict[str, Any] = {}
    retry_after = normalize_retry_after_seconds(body.get("retryAfter"))
    if retry_after is not None:
        extras["retry_after"] = retry_after
    details = normalize_error_details(body.get("details"))
    if details is not None:
        extras["details"] = details
    return extras


class SogniError(Exception):
    """Base exception for the Python SDK."""


class ApiError(SogniError):
    """A non-successful HTTP response from a Sogni endpoint.

    ``status`` is the HTTP status and ``payload`` the error body. When the server
    says how long to wait (a ``429``, or a ``503`` during a restart),
    ``retry_after`` carries that wait in seconds, taken from the body or, failing
    that, from the ``Retry-After`` header. Wait at least that long before
    retrying: a request sent sooner is refused again. ``details`` carries any
    structured context the server attached (for example the counts behind a
    capacity refusal). Both are ``None`` when the server sent neither.

    .. code-block:: python

        try:
            await sogni.workflows.start(input=plan, idempotency_key=key)
        except ApiError as error:
            if error.retry_after is not None:
                await asyncio.sleep(error.retry_after)
                # ...then retry, reusing the same idempotency_key.
    """

    def __init__(
        self,
        status: int,
        payload: dict[str, Any] | None = None,
        retry_after_header: str | None = None,
    ) -> None:
        payload = payload or {}
        self.status = status
        self.payload = payload
        self.error_code = payload.get("errorCode", payload.get("error_code", status))
        self.errorCode = self.error_code
        extras = api_error_extras(payload)
        retry_after = extras.get("retry_after")
        if retry_after is None:
            retry_after = parse_retry_after_header(retry_after_header)
        self.retry_after: int | float | None = retry_after
        self.retryAfter = self.retry_after
        self.details: dict[str, Any] | None = extras.get("details")
        super().__init__(str(payload.get("message") or f"HTTP {status}"))


_MASKED_EMAIL = re.compile(r"[^\s<>]{1,254}")


class TwoFactorRequiredError(SogniError):
    """Sign-in needs a second step before a session can begin.

    Raised by ``account.login()``: an authenticator, backup code or passkey on an
    account with two-factor authentication, or, when ``two_factor_method`` is
    ``"email"``, the 6-digit code the API emailed to the account
    (``email_code_sent_to`` is the masked address; ``email_code_sent`` is False
    when no new email went out and the latest code still works). Pass it to
    ``account.verify_two_factor_login()`` with the person's code. Keep it in
    memory only and discard it when the person cancels.
    """

    def __init__(
        self,
        temp_token: str,
        wallet_address: str,
        username: str | None,
        two_factor_method: object = None,
        email_code_sent_to: object = None,
        email_code_sent: object = None,
    ) -> None:
        self.temp_token = temp_token
        self.tempToken = temp_token
        self.wallet_address = wallet_address
        self.walletAddress = wallet_address
        self.username = username
        email = two_factor_method == "email"
        sent_to = (
            email_code_sent_to
            if email
            and isinstance(email_code_sent_to, str)
            and _MASKED_EMAIL.fullmatch(email_code_sent_to)
            else None
        )
        self.two_factor_method = self.twoFactorMethod = "email" if email else None
        self.email_code_sent_to = self.emailCodeSentTo = sent_to
        self.email_code_sent = self.emailCodeSent = (
            email_code_sent if email and isinstance(email_code_sent, bool) else None
        )
        super().__init__(
            f"Enter the 6-digit code we emailed {f'to {sent_to} ' if sent_to else 'you '}to finish signing in."
            if email
            else "Enter your authenticator code or a backup code to finish signing in."
        )


class MediaEncryptionError(SogniError):
    """Encrypted media could not be created or opened.

    ``code`` says why:

    - ``not_encrypted``: the media is not encrypted.
    - ``unsupported_version``: the media needs a newer SDK version.
    - ``malformed``: the media could not be read.
    - ``authentication_failed``: the media could not be verified; it may be
      incomplete or changed.
    - ``locked``: this client cannot open the signed-in account's media right now.
    - ``wrong_account_key``: the media belongs to a different account.
    - ``no_recipient``: the media can only be opened with its own key.
    - ``unsupported``: this account, model, network or input cannot use media
      encryption.
    """

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class ProjectError(SogniError):
    """A generation project failed after it was accepted.

    ``consent_required`` names the agreement on a model consent refusal
    (:data:`MODEL_CONSENT_REQUIRED_ERROR_CODE`) and is ``None`` otherwise.
    """

    def __init__(self, error: dict[str, Any]) -> None:
        self.error = error
        self.code = error.get("code")
        limit = error.get("apiKeyLimit")
        self.api_key_limit: dict[str, Any] | None = limit if isinstance(limit, dict) else None
        self.apiKeyLimit = self.api_key_limit
        consent = error.get("consentRequired")
        self.consent_required: dict[str, Any] | None = (
            consent if isinstance(consent, dict) else None
        )
        self.consentRequired = self.consent_required
        super().__init__(str(error.get("message") or "Project failed"))


class ChatJobError(SogniError):
    """Chat failure preserving the structured socket/REST error contract."""

    def __init__(
        self,
        message: str,
        *,
        code: str | int | None = None,
        error_type: str | None = None,
        job_id: str | None = None,
        status: int | None = None,
        payload: Any = None,
        subscription_limit: bool | None = None,
        required_plans: list[str] | None = None,
        feature: str | None = None,
        limitation: str | None = None,
        retry_after: int | float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = str(code) if code is not None else None
        self.error_code = self.code
        self.errorCode = self.code
        self.error_type = error_type
        self.errorType = error_type
        self.job_id = job_id
        self.jobID = job_id
        self.status = status
        self.payload = payload
        self.subscription_limit = subscription_limit
        self.subscriptionLimit = subscription_limit
        self.required_plans = required_plans
        self.requiredPlans = required_plans
        self.feature = feature
        self.limitation = limitation
        # Same contract as ApiError: the server's wait in seconds and any
        # structured context it attached. Set only for REST-originated errors.
        self.retry_after = normalize_retry_after_seconds(retry_after)
        self.retryAfter = self.retry_after
        self.details = normalize_error_details(details)
        super().__init__(message)

    @property
    def retryable(self) -> bool:
        """``True`` when the connection interrupted the request rather than
        rejecting it, so sending it again is expected to work. See
        :data:`RETRYABLE_CHAT_ERROR_TYPES`."""

        return bool(self.error_type) and self.error_type in RETRYABLE_CHAT_ERROR_TYPES

    @property
    def subscription_error_code(self) -> int | None:
        if self.code is None:
            return None
        try:
            value = int(self.code)
        except ValueError:
            return None
        return value if value in SUBSCRIPTION_ERROR_CODES.values() else None

    @property
    def subscriptionErrorCode(self) -> int | None:
        return self.subscription_error_code


def is_retryable_chat_error(error: Any) -> bool:
    """Whether ``error`` is a chat/LLM failure caused by the connection (see
    :data:`RETRYABLE_CHAT_ERROR_TYPES`) that is safe to send again."""

    if isinstance(error, ChatJobError):
        return error.retryable
    if isinstance(error, dict):
        error_type = error.get("error_type", error.get("errorType"))
    else:
        error_type = getattr(error, "error_type", getattr(error, "errorType", None))
    return isinstance(error_type, str) and error_type in RETRYABLE_CHAT_ERROR_TYPES


isRetryableChatError = is_retryable_chat_error


def extract_chat_job_error_fields(payload: Any) -> dict[str, Any] | None:
    """Recognize OpenAI-style and socket-style chat error payloads."""

    if not isinstance(payload, dict):
        return None

    def structured(source: dict[str, Any]) -> dict[str, Any]:
        return {
            "subscription_limit": source.get("subscriptionLimit") is True,
            "required_plans": [p for p in source.get("requiredPlans", []) if isinstance(p, str)]
            or None,
            "feature": source.get("feature") if isinstance(source.get("feature"), str) else None,
            "limitation": (
                source.get("limitation") if isinstance(source.get("limitation"), str) else None
            ),
        }

    envelope = payload.get("error")
    if isinstance(envelope, dict):
        extra = structured(envelope.get("subscription", {}))
        code = envelope.get("code")
        error_type = envelope.get("type")
        if code is not None or error_type is not None or extra["subscription_limit"]:
            return {
                "code": code,
                "error_type": error_type,
                "message": envelope.get("message"),
                **extra,
            }
        return None

    extra = structured(payload)
    code = payload.get("error_code")
    error_type = payload.get("error")
    message = payload.get("error_message")
    if (
        code is not None
        or (isinstance(error_type, str) and isinstance(message, str))
        or extra["subscription_limit"]
    ):
        return {"code": code, "error_type": error_type, "message": message, **extra}
    return None


def is_subscription_limit_error(error: Any) -> bool:
    feature_code = SUBSCRIPTION_ERROR_CODES["SUBSCRIPTION_FEATURE_REQUIRES_UPGRADE"]

    def matches(code: Any) -> bool:
        if isinstance(code, bool):
            return False
        if isinstance(code, (int, float, str)):
            try:
                return float(code) == feature_code
            except ValueError:
                return False
        return False

    if matches(error):
        return True
    if isinstance(error, dict):
        return error.get("subscriptionLimit") is True or matches(error.get("code"))
    return getattr(error, "subscriptionLimit", False) is True or matches(
        getattr(error, "code", None)
    )


isSubscriptionLimitError = is_subscription_limit_error


def is_model_consent_required_error(error: Any) -> bool:
    """Whether ``error`` is a model consent refusal (:data:`MODEL_CONSENT_REQUIRED_ERROR_CODE`).

    Accepts the numeric or string code, an error dict, a :class:`ProjectError`, or
    any error carrying a ``consentRequired`` agreement or a ``code`` /
    ``errorCode`` of 4103. The refusal is not retryable: ask the user to accept
    the agreement in a Sogni app, then submit again.
    """

    def matches(code: Any) -> bool:
        if isinstance(code, bool):
            return False
        if isinstance(code, (int, float, str)):
            try:
                return float(code) == MODEL_CONSENT_REQUIRED_ERROR_CODE
            except ValueError:
                return False
        return False

    def names_agreement(consent: Any) -> bool:
        return isinstance(consent, dict) and isinstance(consent.get("key"), str)

    if matches(error):
        return True
    if isinstance(error, dict):
        return (
            names_agreement(error.get("consentRequired"))
            or matches(error.get("code"))
            or matches(error.get("errorCode"))
        )
    return (
        names_agreement(getattr(error, "consentRequired", None))
        or matches(getattr(error, "code", None))
        or matches(getattr(error, "errorCode", None))
    )


isModelConsentRequiredError = is_model_consent_required_error
