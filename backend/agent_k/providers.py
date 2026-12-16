"""Model resolution for AGENT-K agents, performed only at execution time.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import os
from typing import TYPE_CHECKING, Any, Final

from pydantic_ai.capabilities import AbstractCapability, ModelFallback, RetryOnModelErrors
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from pydantic_ai.models import Model

__all__ = (
    "DEVSTRAL_BASE_URL",
    "DEVSTRAL_MODEL_ID",
    "MODEL_ATTEMPTS",
    "ModelType",
    "create_devstral_model",
    "create_openrouter_model",
    "get_model",
    "is_devstral_model",
    "model_resilience",
    "resolve_model",
)

DEVSTRAL_MODEL_ID: Final[str] = "mistralai/devstral-small-2-2512"
DEVSTRAL_BASE_URL: Final[str] = "http://192.168.105.1:1234/v1"
_DEVSTRAL_PREFIX: Final[str] = "devstral:"
_OPENROUTER_PREFIX: Final[str] = "openrouter:"

MODEL_ATTEMPTS: Final[int] = 3
"""Requests one model is given, the first included, when it fails for a transient reason."""

type ModelType = str


def create_devstral_model(
    model_id: str = DEVSTRAL_MODEL_ID,
    base_url: str | None = None,
) -> OpenAIChatModel:
    """Create a Devstral model served by a local OpenAI-compatible LM Studio server.

    Args:
        model_id: Model identifier exposed by the local server.
        base_url: Explicit server URL; the configured ``DEVSTRAL_BASE_URL`` otherwise.

    Returns:
        A chat model bound to the local server. The configured API key is sent only
        to the configured server, never to an explicitly supplied URL.
    """
    configured_url = os.getenv("DEVSTRAL_BASE_URL", DEVSTRAL_BASE_URL)
    url = base_url or configured_url
    key = os.getenv("DEVSTRAL_API_KEY", "not-required") if url == configured_url else "not-required"
    return OpenAIChatModel(model_id, provider=OpenAIProvider(base_url=url, api_key=key))


def create_openrouter_model(model_id: str) -> OpenAIChatModel:
    """Create a model routed through OpenRouter's OpenAI-compatible API."""
    return OpenAIChatModel(model_id, provider=OpenRouterProvider())


def get_model(model_spec: str) -> Model | str:
    """Resolve one model specification.

    Args:
        model_spec: ``devstral:local``, ``devstral:<url>``, ``devstral:<model-id>``,
            ``openrouter:<model-id>``, or any standard Pydantic AI model string.

    Returns:
        A constructed model for AGENT-K provider prefixes, or the unchanged string
        for Pydantic AI's own provider resolution.
    """
    if model_spec.startswith(_DEVSTRAL_PREFIX):
        suffix = model_spec.removeprefix(_DEVSTRAL_PREFIX)
        if suffix == "local":
            return create_devstral_model()
        if suffix.startswith("http"):
            return create_devstral_model(base_url=suffix)
        return create_devstral_model(model_id=suffix)
    if model_spec.startswith(_OPENROUTER_PREFIX):
        return create_openrouter_model(model_spec.removeprefix(_OPENROUTER_PREFIX))
    return model_spec


def resolve_model(primary: str) -> Model | str:
    """Resolve the model an agent run asks first.

    Args:
        primary: Preferred model specification.

    Returns:
        A constructed model for AGENT-K provider prefixes, or the unchanged string
        for Pydantic AI's own provider resolution.

    Raises:
        ValueError: The specification is empty.
    """
    if not primary:
        raise ValueError("A primary model specification is required")
    return get_model(primary)


def model_resilience(primary: str, *fallbacks: str) -> list[AbstractCapability[Any]]:
    """Build the capabilities that keep an agent run alive through provider failures.

    Args:
        primary: Model specification the run asks first.
        *fallbacks: Specifications tried in order once the preceding model's
            attempts are used up. Empty and repeated entries are dropped.

    Returns:
        A capability that repeats a request its model failed for a transient
        reason, followed by a failover across the distinct fallbacks when any remain.

    Each model gets ``MODEL_ATTEMPTS`` attempts of its own before the next one is
    asked. Both act on provider API failures only: output validation and tool
    retries stay with the model that produced the response.
    """
    capabilities: list[AbstractCapability[Any]] = [RetryOnModelErrors(max_attempts=MODEL_ATTEMPTS)]
    chain = tuple(dict.fromkeys(spec for spec in fallbacks if spec and spec != primary))
    if chain:
        capabilities.append(ModelFallback(*(get_model(spec) for spec in chain)))
    return capabilities


def is_devstral_model(model_spec: str) -> bool:
    """Check if a model specification refers to Devstral."""
    return model_spec.startswith(_DEVSTRAL_PREFIX)
