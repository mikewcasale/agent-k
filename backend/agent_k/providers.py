"""Model resolution for AGENT-K agents and the OpenEvolve search.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from pydantic_ai.models import infer_model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai.models import Model

__all__ = (
    "DEVSTRAL_BASE_URL",
    "DEVSTRAL_MODEL_ID",
    "ModelType",
    "OpenAICompatibleEndpoint",
    "create_devstral_model",
    "create_openrouter_model",
    "get_model",
    "is_devstral_model",
    "openai_compatible_endpoint",
    "resolve_model",
)

DEVSTRAL_MODEL_ID: Final[str] = "mistralai/devstral-small-2-2512"
DEVSTRAL_BASE_URL: Final[str] = "http://192.168.105.1:1234/v1"
type ModelType = str

_OPENAI_COMPATIBLE_ENDPOINTS: Final[dict[str, tuple[str, tuple[str, ...]]]] = {
    "anthropic": ("https://api.anthropic.com/v1", ("ANTHROPIC_API_KEY",)),
    "deepseek": ("https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",)),
    "google-gla": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    ),
    "groq": ("https://api.groq.com/openai/v1", ("GROQ_API_KEY",)),
    "mistral": ("https://api.mistral.ai/v1", ("MISTRAL_API_KEY",)),
    "openai": ("https://api.openai.com/v1", ("OPENAI_API_KEY",)),
    "openrouter": ("https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",)),
}


@dataclass(frozen=True, slots=True)
class OpenAICompatibleEndpoint:
    """Chat-completions coordinates for clients that cannot use Pydantic AI models."""

    model: str
    """Provider-side model identifier."""

    base_url: str
    """Root of the OpenAI-compatible API."""

    api_key: str = field(repr=False)
    """Credential read from the worker environment when the endpoint is resolved."""


def create_devstral_model(
    model_id: str = DEVSTRAL_MODEL_ID,
    base_url: str | None = None,
) -> OpenAIChatModel:
    """Create a Devstral model served by a local OpenAI-compatible LM Studio server.

    Args:
        model_id: Model identifier exposed by the local server.
        base_url: Explicit server root; defaults to ``DEVSTRAL_BASE_URL``.

    Returns:
        A chat model bound to the local server.
    """
    url, key = _devstral_endpoint(base_url)
    return OpenAIChatModel(model_id, provider=OpenAIProvider(base_url=url, api_key=key))


def create_openrouter_model(model_id: str) -> OpenAIChatModel:
    """Create a model served through OpenRouter's unified API."""
    return OpenAIChatModel(model_id, provider=OpenRouterProvider())


def get_model(model_spec: str) -> Model | str:
    """Translate one specification into a Pydantic AI model or model string.

    Args:
        model_spec: ``devstral:local``, ``devstral:<url-or-model>``,
            ``openrouter:<model>``, or any standard ``provider:model`` string.

    Returns:
        A constructed model for custom transports, otherwise the unchanged string
        for Pydantic AI's own provider inference.
    """
    if model_spec.startswith("devstral:"):
        suffix = model_spec.removeprefix("devstral:")
        if suffix == "local":
            return create_devstral_model()
        if suffix.startswith("http"):
            return create_devstral_model(base_url=suffix)
        return create_devstral_model(model_id=suffix)
    if model_spec.startswith("openrouter:"):
        return create_openrouter_model(model_spec.removeprefix("openrouter:"))
    return model_spec


def resolve_model(model_spec: str, fallbacks: Sequence[str] = ()) -> Model | str:
    """Resolve the primary model and wrap it with ordered provider fallbacks.

    Args:
        model_spec: Primary model specification accepted by `get_model`.
        fallbacks: Specifications tried in order after a provider-side failure.

    Returns:
        The primary model alone, or a `FallbackModel` that advances to the next
        provider on model API errors.

    Raises:
        UserError: A referenced provider is missing its credentials or package.
    """
    alternates = tuple(dict.fromkeys(spec for spec in fallbacks if spec and spec != model_spec))
    if not alternates:
        return get_model(model_spec)
    primary, *rest = (infer_model(get_model(spec)) for spec in (model_spec, *alternates))
    return FallbackModel(primary, *rest)


def openai_compatible_endpoint(model_spec: str) -> OpenAICompatibleEndpoint:
    """Resolve a specification to an OpenAI-compatible chat-completions endpoint.

    Args:
        model_spec: ``provider:model`` for a provider with an OpenAI-compatible API,
            or a ``devstral:`` specification.

    Returns:
        The model identifier, API root, and credential for that provider.

    Raises:
        ValueError: The provider has no OpenAI-compatible endpoint or its
            credential variable is unset.
    """
    provider, separator, model = model_spec.partition(":")
    if not separator or not model:
        raise ValueError(f"Model specification must be 'provider:model': {model_spec!r}")
    if provider == "devstral":
        explicit = model if model.startswith("http") else None
        url, key = _devstral_endpoint(explicit)
        name = DEVSTRAL_MODEL_ID if model == "local" or explicit else model
        return OpenAICompatibleEndpoint(model=name, base_url=url, api_key=key)
    if provider not in _OPENAI_COMPATIBLE_ENDPOINTS:
        supported = ", ".join(sorted((*_OPENAI_COMPATIBLE_ENDPOINTS, "devstral")))
        raise ValueError(
            f"Provider {provider!r} has no OpenAI-compatible endpoint; use one of: {supported}"
        )
    base_url, variables = _OPENAI_COMPATIBLE_ENDPOINTS[provider]
    for variable in variables:
        if credential := os.getenv(variable):
            return OpenAICompatibleEndpoint(model=model, base_url=base_url, api_key=credential)
    raise ValueError(f"{' or '.join(variables)} must be set to use {provider!r} models")


def is_devstral_model(model_spec: str) -> bool:
    """Check if a model specification refers to Devstral."""
    return model_spec.startswith("devstral:")


def _devstral_endpoint(base_url: str | None) -> tuple[str, str]:
    """Return the Devstral URL and key, never sending the key to an unconfigured host."""
    configured = os.getenv("DEVSTRAL_BASE_URL", DEVSTRAL_BASE_URL)
    url = base_url or configured
    key = os.getenv("DEVSTRAL_API_KEY", "not-required") if url == configured else "not-required"
    return url, key
