"""Runtime settings, loaded explicitly by API and worker entry points.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

from pathlib import Path
from typing import Final

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ("MAX_MISSION_EVOLUTION_ROUNDS", "Settings", "load_settings")

MAX_MISSION_EVOLUTION_ROUNDS: Final[int] = 200


class Settings(BaseSettings):
    """Validated configuration for a mission process.

    Environment names use the ``AGENT_K_`` prefix. Provider and Kaggle credentials
    stay in the worker environment; none are forwarded to candidate containers.
    """

    model_config = SettingsConfigDict(env_prefix="AGENT_K_", extra="ignore")

    environment: str = "development"
    model: str = "devstral:local"
    fallback_models: tuple[str, ...] = ()
    agent_request_limit: int = Field(default=20, ge=1, le=200)
    agent_tool_call_limit: int = Field(default=40, ge=1, le=400)
    agent_request_timeout_seconds: int = Field(default=180, ge=5, le=3600)
    agent_run_timeout_seconds: int = Field(default=900, ge=30, le=86_400)
    """Wall-clock deadline for one whole agent run, across all of its requests."""
    database_url: SecretStr | None = None
    s3_bucket: str | None = None
    s3_region: str = "us-east-1"
    gateway_secret: SecretStr | None = Field(default=None, min_length=32)
    gateway_previous_secret: SecretStr | None = Field(default=None, min_length=32)
    gateway_issuer: str = "agent-k-frontend"
    gateway_audience: str = "agent-k-api"
    gateway_token_ttl_seconds: int = Field(default=60, ge=30, le=300)
    worker_token: SecretStr | None = Field(default=None, min_length=32)
    worker_previous_token: SecretStr | None = Field(default=None, min_length=32)
    allow_submissions: bool = False
    phase_timeout_seconds: int = Field(default=3600, ge=60)
    evolution_iterations: int = Field(default=20, ge=1, le=MAX_MISSION_EVOLUTION_ROUNDS)
    evolution_max_output_tokens: int = Field(default=8192, ge=512, le=65_536)
    evaluation_timeout_seconds: int = Field(default=1200, ge=1)
    evaluation_parallelism: int = Field(default=1, ge=1, le=16)
    sandbox_image: str | None = None
    sandbox_cpus: float = Field(default=1.0, gt=0.0, le=64.0)
    """CPU limit for one candidate container; engines size their thread pools to it."""
    sandbox_memory_bytes: int = Field(default=2 * 1024**3, ge=256 * 1024**2)
    """Memory limit for one candidate container, with no additional swap."""
    gpu_devices: tuple[str, ...] = ()
    kumo_cache: Path | None = None
    vision_weights: Path | None = None
    transformer_cache: Path | None = None
    memory_root: Path = Path("/tmp/agent-k/memory")


def load_settings() -> Settings:
    """Read current environment values without an import-time singleton."""
    return Settings()
