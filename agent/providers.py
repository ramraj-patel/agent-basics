"""Provider-error handling: classify failures, retry transient ones once.

LiteLLM's default request timeout is 6000 seconds, so every call made through
``call_model`` carries an explicit one.

Learning path: Stage 7 (docs/LEARNING_PATH.md).
"""

import logging
import time
from collections.abc import Callable, Iterator
from enum import StrEnum
from typing import Any

import httpx
from google.auth import exceptions as google_errors
from litellm import exceptions as llm_errors

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_S = 300
RETRY_DELAY_S = 1.0


class ProviderErrorKind(StrEnum):
    """Coarse failure classes that need different handling."""

    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    SERVER_ERROR = "server_error"
    CONTEXT_LENGTH = "context_length"
    AUTH = "auth"
    INVALID_REQUEST = "invalid_request"
    UNKNOWN = "unknown"


# Checked in order: context overflow is a subclass of BadRequestError.
_KINDS: tuple[tuple[type[Exception], ProviderErrorKind], ...] = (
    (llm_errors.ContextWindowExceededError, ProviderErrorKind.CONTEXT_LENGTH),
    (llm_errors.RateLimitError, ProviderErrorKind.RATE_LIMIT),
    (llm_errors.Timeout, ProviderErrorKind.TIMEOUT),
    (llm_errors.AuthenticationError, ProviderErrorKind.AUTH),
    (llm_errors.PermissionDeniedError, ProviderErrorKind.AUTH),
    (llm_errors.BadRequestError, ProviderErrorKind.INVALID_REQUEST),
    (llm_errors.NotFoundError, ProviderErrorKind.INVALID_REQUEST),
    (llm_errors.InternalServerError, ProviderErrorKind.SERVER_ERROR),
    (llm_errors.ServiceUnavailableError, ProviderErrorKind.SERVER_ERROR),
    (llm_errors.BadGatewayError, ProviderErrorKind.SERVER_ERROR),
)

# LiteLLM reports some access problems under unrelated exception types, so these
# are found by status code, by cause, or (when neither survives) by message:
# Vertex 403s such as a spend cap, an empty Anthropic balance, a missing key file.
_ACCESS_STATUS_CODES = frozenset({401, 403})
_ACCESS_ERRORS = (google_errors.RefreshError, google_errors.DefaultCredentialsError)
_ACCESS_MARKERS = (
    "PERMISSION_DENIED",
    "credit balance is too low",
    "Unable to load vertex credentials",
)
_MARKED_ERRORS = (llm_errors.BadRequestError, llm_errors.APIConnectionError)

_NETWORK_ERRORS = (httpx.TransportError, google_errors.TransportError)

_TRANSIENT = frozenset(
    {
        ProviderErrorKind.RATE_LIMIT,
        ProviderErrorKind.TIMEOUT,
        ProviderErrorKind.SERVER_ERROR,
    }
)

_USER_MESSAGES: dict[ProviderErrorKind, str] = {
    ProviderErrorKind.RATE_LIMIT: "The model provider is at capacity. Retry shortly.",
    ProviderErrorKind.TIMEOUT: "The model provider took too long to respond.",
    ProviderErrorKind.SERVER_ERROR: "The model provider had a temporary problem.",
    ProviderErrorKind.CONTEXT_LENGTH: (
        "The conversation is too long for the model. Start a new session."
    ),
    ProviderErrorKind.AUTH: (
        "The model provider refused access. Check credentials, permissions and billing."
    ),
    ProviderErrorKind.INVALID_REQUEST: "The model provider rejected the request.",
    ProviderErrorKind.UNKNOWN: "The model call failed unexpectedly.",
}


class ProviderError(Exception):
    """A model call failed; the message is safe to show to a user."""

    def __init__(self, kind: ProviderErrorKind) -> None:
        super().__init__(_USER_MESSAGES[kind])
        self.kind = kind


def _with_causes(exc: BaseException | None) -> Iterator[BaseException]:
    """Yield an exception followed by the chain of exceptions behind it."""
    while exc is not None:
        yield exc
        exc = exc.__cause__ or exc.__context__


def _is_access_error(exc: Exception) -> bool:
    """Whether a failure comes from credentials, permissions or billing."""
    if isinstance(exc, _MARKED_ERRORS) and any(
        marker in str(exc) for marker in _ACCESS_MARKERS
    ):
        return True
    return any(
        isinstance(error, _ACCESS_ERRORS)
        or getattr(error, "status_code", None) in _ACCESS_STATUS_CODES
        for error in _with_causes(exc)
    )


def classify(exc: Exception) -> ProviderErrorKind:
    """Map a LiteLLM exception to a coarse failure class."""
    if _is_access_error(exc):
        return ProviderErrorKind.AUTH
    for error_type, kind in _KINDS:
        if isinstance(exc, error_type):
            return kind
    # LiteLLM wraps any exception it cannot map in APIConnectionError, so only
    # one with a network failure behind it is worth retrying.
    if any(isinstance(error, _NETWORK_ERRORS) for error in _with_causes(exc)):
        return ProviderErrorKind.SERVER_ERROR
    return ProviderErrorKind.UNKNOWN


def call_model(completion: Callable[..., Any], **request: Any) -> Any:
    """Call ``completion``, retrying a transient failure once.

    Raises :class:`ProviderError` when the call cannot be recovered; the original
    exception is logged and kept as its cause. Retrying is safe because responses
    are not streamed: a failed call has produced nothing yet. ``max_retries=0``
    stops provider clients from adding retries of their own.
    """
    for is_last_attempt in (False, True):
        try:
            return completion(timeout=REQUEST_TIMEOUT_S, max_retries=0, **request)
        except Exception as exc:
            kind = classify(exc)
            if is_last_attempt or kind not in _TRANSIENT:
                logger.error(
                    "[THINKING] provider error kind=%s error=%s",
                    kind,
                    exc,
                    exc_info=kind is ProviderErrorKind.UNKNOWN,
                )
                raise ProviderError(kind) from exc
            logger.warning("[THINKING] provider error kind=%s; retrying once", kind)
            time.sleep(RETRY_DELAY_S)
    raise AssertionError("unreachable")
