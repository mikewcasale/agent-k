"""Durable five-phase mission graph executed only in isolated worker processes.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import asyncio
import hashlib
import json
import math
import shutil
import stat
import tarfile
import time
import uuid
import zipfile
import zlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Final, Literal, TypeVar

import httpx
import logfire
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from pydantic.alias_generators import to_camel
from pydantic_ai import (
    Agent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelSettings,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
    UsageLimits,
)
from pydantic_ai.exceptions import AgentRunError, FallbackExceptionGroup
from pydantic_graph import BaseNode, End, GraphRunContext

from .config import Settings, load_settings
from .data import read_table
from .datasets import DataModality, DatasetManifest, TaskKind, discover_dataset, file_sha256
from .evaluator import (
    CandidateEngine,
    CandidateResult,
    CandidateSpec,
    CandidateStatus,
    EvaluationResult,
    PreparedSplit,
    PreparedSplitSet,
    build_candidate_spec,
    build_submission_spec,
    check_submission_template,
    materialize_trusted_splits,
    write_submission,
)
from .events import EventEmitter
from .evolution import (
    EvolutionContext,
    EvolutionOutcome,
    EvolutionSettings,
    checkpoint_scores,
    evaluate_program,
    evaluate_with_feedback,
    hyperparameter_contract,
    run_evolution,
    search_budget,
    validate_model_specs,
    write_seed_program,
)
from .exceptions import RateLimitError
from .hints import TargetProfile, describe_features, profile_training_data, summarize_profile
from .kaggle import KaggleAdapter, KaggleSettings
from .lobbyist import LobbyistDeps, lobbyist_agent, search_candidates
from .metrics import CUTOFF_METRICS, MetricDirection, MetricId
from .models import Competition, MissionCriteria, Submission
from .providers import resolve_model
from .sandbox import SandboxLimits, SandboxRequest, run_candidate_sandbox
from .scientist import ResearchReport, ScientistDeps, profile_report, scientist_agent
from .stores import (
    ArtifactReference,
    ControlAction,
    JobLease,
    MissionInterruptedError,
    MissionRunResult,
    MissionSnapshot,
)
from .tracking import MissionTracker

if TYPE_CHECKING:
    from pydantic_ai.models import Model

    from .runner import WorkerApiClient

DepsT = TypeVar("DepsT")
"""Type variable for agent run dependencies."""

OutputT = TypeVar("OutputT")
"""Type variable for validated agent output."""

__all__ = (
    "AGENT_TOOL_TASKS",
    "ArtifactPointer",
    "CheckpointPayload",
    "DiscoveryNode",
    "EvolutionNode",
    "MissionContext",
    "MissionState",
    "PrototypeNode",
    "ResearchNode",
    "SubmissionNode",
    "acceptance_key",
    "challenger_affordable",
    "challenger_parameters",
    "evaluation_wall_seconds",
    "fall_back_to_reference",
    "kumo_challenger_blocker",
    "rank_candidates",
    "run_agent",
    "run_mission",
    "submission_refused",
    "summarize_tool_result",
    "text_challenger_parameters",
    "transformer_challenger_blocker",
    "vision_challenger_parameters",
)

AGENT_TOOL_TASKS: Final[dict[str, tuple[str, str]]] = {
    "competition_pages": ("research-competition", "kaggle_mcp"),
    "discover": ("discovery-search", "kaggle_mcp"),
    "leaderboard": ("research-leaderboard", "kaggle_mcp"),
    "search_papers": ("research-techniques", "web_search"),
}
"""Browser task identifier and tool type for each agent tool, keyed by tool name."""

_EVENT_TEXT_LIMIT: Final[int] = 300
_EXTRACTION_LIMIT_BYTES: Final[int] = 50_000_000_000
_ARCHIVE_DEPTH: Final[int] = 3
"""Levels of archives inside archives that are expanded; deeper ones are left as files."""

_TAR_SUFFIXES: Final[tuple[str, ...]] = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")
"""Names of the tar archives that are expanded, bare or compressed."""

_AGENT_FAILURES: Final = (AgentRunError, FallbackExceptionGroup, httpx.HTTPError)
_BASELINE_ENGINES: Final[dict[DataModality, CandidateEngine]] = {
    DataModality.TABULAR: CandidateEngine.LIGHTGBM,
    DataModality.VISION: CandidateEngine.RESNET18,
    DataModality.TEXT: CandidateEngine.TFIDF_LINEAR,
}
"""Engine the baseline, and so the evolved candidate, uses for each modality."""

_RESAMPLED_LIGHTGBM: Final[dict[str, JsonValue]] = {
    "n_estimators": 1000,
    "folds": 5,
    "early_stopping_rounds": 50,
}
"""Training-only resampling for the LightGBM challenger: one early-stopped model per fold."""

_LOGARITHMIC_METRICS: Final[frozenset[MetricId]] = frozenset({MetricId.RMSLE, MetricId.MAPE})
"""Metrics of relative error, which a challenger fits in log space when targets allow."""

_CHARACTER_TFIDF: Final[dict[str, JsonValue]] = {"char_ngram_max": 5}
"""Settings for the stronger TF-IDF challenger: character n-grams beside the words."""

_CHARACTER_COST: Final[float] = 20.0
"""Most the character challenger was measured to cost relative to the plain text
baseline, with its decision cutoff tuned on five folds."""

_SCHEDULED_RESNET: Final[dict[str, JsonValue]] = {
    "learning_rate_schedule": "cosine",
    "warmup_fraction": 0.1,
}
"""Settings for the stronger ResNet18 challenger: a rate that warms up, then falls to zero."""

_SCHEDULED_SMOOTHING: Final[float] = 0.1
"""Label smoothing the ResNet18 challenger adds for a classification target."""

_SCHEDULED_COST: Final[float] = 1.5
"""Cost of the ResNet18 challenger relative to the baseline; it trains for as many epochs."""

_TRANSFORMER_CHALLENGER: Final[dict[str, JsonValue]] = {"device_policy": "cuda_required"}
"""Settings for the fine-tuned text challenger, which fails at once without its GPU."""

_CHECKPOINT_MARGIN_SECONDS: Final[float] = 60.0
"""Time kept free after a challenger's evaluation limit for scoring and cleanup."""

_RESAMPLING_COST: Final[float] = 10.0
"""Least a resampled fit costs relative to the plain baseline: five folds on four
fifths of the rows, each allowed ten times the trees and usually stopped early."""


class ArtifactPointer(BaseModel):
    """Identity and integrity evidence for one archive stored with a checkpoint."""

    model_config = ConfigDict(frozen=True, alias_generator=to_camel, populate_by_name=True)
    artifact_id: uuid.UUID
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=0)


class CheckpointPayload(BaseModel):
    """Snapshot payload a mission writes at each boundary and validates on restore.

    ``state`` stays a plain mapping because workspace paths inside it are rebased
    onto the restoring worker's directory before ``MissionState`` validates it.
    """

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")
    workspace_root: str = ""
    state: dict[str, Any] | None = None
    data_artifact: ArtifactPointer | None = None
    runtime_artifact: ArtifactPointer | None = None


class MissionState(BaseModel):
    """Versioned replay state, with submission uncertainty preserved across restarts."""

    schema_version: str = "2.0"
    mission_id: uuid.UUID
    competition: Competition | None = None
    criteria: MissionCriteria = Field(default_factory=MissionCriteria)
    phases_completed: list[str] = Field(default_factory=list)
    manifest: DatasetManifest | None = None
    splits: PreparedSplitSet | None = None
    research: ResearchReport | None = None
    training_hints: tuple[str, ...] = ()
    target_profiles: tuple[TargetProfile, ...] = ()
    """Aggregate shape of each tabular training target, measured during research."""
    baseline_spec: CandidateSpec | None = None
    baseline: EvaluationResult | None = None
    baseline_feedback: str | None = None
    """Training evidence reported by the candidate evolution starts from."""
    reference_baseline: EvaluationResult | None = None
    reference_spec: CandidateSpec | None = None
    reference_acceptance: EvaluationResult | None = None
    """Acceptance score of the plain baseline, kept in case the selection must fall back."""
    baselines: list[EvaluationResult] = Field(default_factory=list)
    evolution: EvolutionOutcome | None = None
    acceptance: EvaluationResult | None = None
    native_checkpoint: str | None = None
    evolution_iterations: int = 0
    selected_program: str | None = None
    seed_program: str | None = None
    submission_state: Literal[
        "none", "prepared", "uncertain", "pending", "complete", "disabled"
    ] = "none"
    submission: Submission | None = None
    submission_sha256: str | None = None
    historical_submission_ids: tuple[str, ...] = ()
    submission_reconciliation_required: bool = False
    artifact_references: list[ArtifactReference] = Field(default_factory=list)
    legacy_program_code: str | None = None


@dataclass
class MissionContext:
    """Services and paths owned by one mission subprocess."""

    job: JobLease
    client: WorkerApiClient
    workdir: Path
    settings: Settings
    adapter: KaggleAdapter
    http_client: httpx.AsyncClient
    tracker: MissionTracker
    emitter: EventEmitter
    started: float = field(default_factory=time.monotonic)
    data_artifact: ArtifactPointer | None = None

    async def phase(
        self,
        name: str,
        state: MissionState,
        operation: Callable[[MissionState], Awaitable[None]],
    ) -> None:
        """Execute one phase with a hard deadline and durable completion boundary."""
        await self.check_control(state)
        if name in state.phases_completed:
            return
        started = time.monotonic()
        await self.emitter.emit_phase_start(name, [f"Complete {name} using validated evidence"])
        with logfire.span("mission_phase {phase}", phase=name, mission_id=str(state.mission_id)):
            try:
                async with asyncio.timeout(self.settings.phase_timeout_seconds):
                    await operation(state)
            except MissionInterruptedError:
                raise
            except Exception as exc:
                await self.emitter.emit_phase_error(name, str(exc), recoverable=False)
                raise
        state.phases_completed.append(name)
        await self.emitter.emit_phase_complete(name, True, int((time.monotonic() - started) * 1000))
        await self.checkpoint(state)

    async def discovery(self, state: MissionState) -> None:
        """Select an observed competition or resolve the explicitly supplied slug."""
        await self.adapter.authenticate()
        if self.job.command.competition_id:
            state.competition = await self.adapter.get_competition(self.job.command.competition_id)
            if (
                self.settings.allow_submissions
                and state.criteria.allow_submission
                and not state.competition.accepts_file_submissions
            ):
                # Searched competitions are already limited to those that accept a file.
                raise ValueError(
                    f"Competition {state.competition.id} accepts only notebook submissions or "
                    "none, and a mission can submit only a prediction file; disable submission "
                    "to measure it locally"
                )
            return
        deps = LobbyistDeps(self.adapter, state.criteria)
        candidates = await search_candidates(deps)
        if not candidates:
            raise ValueError("No active competition satisfies the mission criteria")
        if len(candidates) == 1:
            state.competition = candidates[0]
            return
        try:
            selection = await self._run_agent(
                lobbyist_agent, state.criteria.model_dump_json(), deps
            )
        except _AGENT_FAILURES as exc:
            # Every candidate already satisfies the hard constraints, so a model
            # outage narrows the choice to a deterministic ranking, not a failure.
            reason = type(exc).__name__
            logfire.warn("discovery_agent_unavailable", error_type=reason)
            state.competition = rank_candidates(candidates)[0]
            await self.emitter.emit(
                "task-error",
                {
                    "taskId": "discovery-score",
                    "error": reason,
                    "message": "Discovery agent failed; selected "
                    f"{state.competition.id} by entry, time remaining, and prize pool",
                },
            )
            return
        state.competition = deps.observed[selection.competition_id]

    async def research(self, state: MissionState) -> None:
        """Download, discover, split, and research without reading acceptance labels."""
        competition = _competition(state)
        dataset_root = self.workdir / "dataset"
        await self.adapter.download_data(competition.id, str(dataset_root))
        await asyncio.to_thread(_extract_archives, dataset_root)
        manifest = await asyncio.to_thread(
            discover_dataset, dataset_root, metric_id=_metric(competition).value
        )
        check_submission_template(manifest, metric_id=_metric(competition))
        splits = await asyncio.to_thread(
            materialize_trusted_splits,
            manifest,
            dataset_root,
            self.workdir / "inputs",
            self.workdir / "trusted",
        )
        state.manifest, state.splits = manifest, splits
        if state.research is not None:
            return
        training = await asyncio.to_thread(
            read_table,
            Path(splits.validation.candidate_input_root) / splits.validation.manifest.train.path,
            class_columns=manifest.class_columns,
        )
        # Vision candidates read images, so the other columns of their table are not features.
        profiled = manifest.problem_type.modality is not DataModality.VISION
        profile = await asyncio.to_thread(
            profile_training_data,
            training,
            target_columns=manifest.target_columns,
            feature_columns=manifest.feature_columns if profiled else (),
            classification=manifest.problem_type.task is TaskKind.CLASSIFICATION,
            metric_id=_metric(competition).value,
            text_column=manifest.text_column,
            image_column=manifest.image_column,
        )
        order_hints = _order_hints(splits)
        state.training_hints = (*order_hints, *profile.recommendations)
        state.target_profiles = profile.targets
        modality = manifest.problem_type.modality
        deps = ScientistDeps(
            self.http_client,
            self.adapter,
            competition,
            profile,
            candidate_contract=hyperparameter_contract(_BASELINE_ENGINES[modality], modality),
        )
        try:
            state.research = await self._run_agent(
                scientist_agent,
                json.dumps(
                    {
                        "competition": competition.model_dump(mode="json"),
                        "problem_type": manifest.problem_type.value,
                        "profile": summarize_profile(profile),
                        "validation": list(order_hints),
                    }
                ),
                deps,
            )
        except _AGENT_FAILURES as exc:
            # Research is advisory: measured baselines and evolution do not depend on it.
            reason = type(exc).__name__
            logfire.warn("research_agent_unavailable", error_type=reason)
            await self.emitter.emit(
                "task-error",
                {
                    "taskId": "research-agent",
                    "error": reason,
                    "message": "Research agent failed; continuing with training-profile guidance",
                },
            )
            state.research = profile_report(profile, reason=reason)

    async def prototype(self, state: MissionState) -> None:
        """Evaluate a real baseline and, when configured, a fixed Kumo challenger."""
        manifest, splits = _dataset(state)
        engine = _BASELINE_ENGINES[manifest.problem_type.modality]
        parameters: dict[str, Any] = {}
        if engine is CandidateEngine.LIGHTGBM:
            loss = "squared_error"
            if manifest.problem_type.task is TaskKind.CLASSIFICATION:
                loss = (
                    "binary_log_loss" if len(manifest.class_labels) == 2 else "multiclass_log_loss"
                )
            parameters["loss"] = {"loss_id": loss}
        assets = self._offline_assets(engine, Path(splits.validation.candidate_input_root))
        spec = build_candidate_spec(
            splits.validation,
            candidate_id="baseline",
            engine=engine,
            metric_id=_metric(_competition(state)),
            hyperparameters=parameters,
            offline_assets=assets,
        )
        program = self.workdir / "baseline.py"
        write_seed_program(program)
        context = self._evaluation_context(state, spec)
        phase_started = time.monotonic()
        score, feedback = await asyncio.to_thread(evaluate_with_feedback, program, context)
        elapsed = time.monotonic() - phase_started
        state.baseline, state.baseline_spec, state.baseline_feedback = score, spec, feedback
        state.reference_baseline, state.reference_spec = score, spec
        state.baselines.append(score)
        state.selected_program = str(program)
        if engine is CandidateEngine.LIGHTGBM:
            await self._resampled_challenger(state, program, parameters, elapsed)
        if state.criteria.enable_kumo and manifest.problem_type.modality is DataModality.TABULAR:
            await self._kumo_challenger(state, program)
        if engine is CandidateEngine.TFIDF_LINEAR:
            await self._character_challenger(state, program, elapsed)
            await self._transformer_challenger(state, program, time.monotonic() - phase_started)
        if engine is CandidateEngine.RESNET18:
            await self._scheduled_challenger(state, program, elapsed)
        if state.legacy_program_code:
            await self._legacy_challenger(state)
        state.seed_program = state.selected_program

    async def evolution(self, state: MissionState) -> None:
        """Run OpenEvolve's native search with per-iteration durable checkpoints."""
        if state.baseline is None or state.baseline_spec is None or state.selected_program is None:
            raise ValueError("A validated baseline is required before evolution")

        async def publish(checkpoint: Path, iteration: int) -> None:
            state.native_checkpoint = str(checkpoint)
            state.evolution_iterations = iteration
            await self.checkpoint(state)
            scores = await asyncio.to_thread(checkpoint_scores, checkpoint)
            if scores:
                await self.emitter.emit_generation_complete(
                    iteration,
                    best_fitness=max(scores),
                    mean_fitness=sum(scores) / len(scores),
                    worst_fitness=min(scores),
                    population_size=len(scores),
                    mutations={},
                    iteration=iteration,
                    total_iterations=state.criteria.max_evolution_rounds,
                )

        context = self._evaluation_context(state, state.baseline_spec)
        evaluation_seconds = math.ceil(context.limits.wall_seconds)
        feature_description = None
        if state.baseline_spec.engine is CandidateEngine.LIGHTGBM:
            # Only LightGBM candidates take feature engineering, which needs the columns.
            feature_description = await asyncio.to_thread(_feature_description, context.split)
        settings = EvolutionSettings(
            iterations=state.criteria.max_evolution_rounds,
            minimum_iterations=state.criteria.min_evolution_iterations,
            minimum_improvements=state.criteria.min_improvements_required,
            model_specs=state.criteria.evolution_models or (self.settings.model,),
            guidance=_evolution_guidance(state),
            baseline_feedback=state.baseline_feedback,
            feature_description=feature_description,
            parallel_evaluations=self.settings.evaluation_parallelism,
            evaluation_timeout_seconds=evaluation_seconds,
            request_timeout_seconds=self.settings.agent_request_timeout_seconds,
            max_output_tokens=self.settings.evolution_max_output_tokens,
            search_seconds=search_budget(self.settings.phase_timeout_seconds, evaluation_seconds),
            phase_seconds=self.settings.phase_timeout_seconds,
        )
        state.evolution = await run_evolution(
            initial_program=Path(state.selected_program),
            baseline=state.baseline,
            context=context,
            settings=settings,
            checkpoint_callback=publish,
            checkpoint_path=Path(state.native_checkpoint) if state.native_checkpoint else None,
        )
        state.selected_program = state.evolution.program_path
        state.evolution_iterations = state.evolution.iterations
        if state.evolution.stopped_early:
            await self.emitter.emit(
                "task-progress",
                {
                    "taskId": "evolution-budget",
                    "progress": 100,
                    "message": "Evolution reached its time budget after "
                    f"{state.evolution.iterations} of {settings.iterations} iterations; "
                    "selecting from the candidates measured so far",
                },
            )
        await self.check_control(state)

    async def submission(self, state: MissionState) -> None:
        """Accept the selected candidate independently and optionally submit exactly once."""
        if state.submission_state == "uncertain":
            raise ValueError(
                "Previous submission receipt is uncertain; reconcile it before resuming"
            )
        if state.submission is not None:
            await self._await_submission(state)
            return
        artifact = self.workdir / "submission.csv"
        if state.submission_state == "prepared":
            if not artifact.is_file() or file_sha256(artifact) != state.submission_sha256:
                raise ValueError(
                    "Prepared submission artifact failed checkpoint integrity validation"
                )
        else:
            await self._accept_selected(state)
            artifact = await self._prepare_submission(state)
            state.artifact_references.append(await self.tracker.upload(artifact, role="submission"))
            state.submission_sha256 = file_sha256(artifact)
            state.submission_state = "prepared"
            await self.checkpoint(state)
        if not (self.settings.allow_submissions and state.criteria.allow_submission):
            state.submission_state = "disabled"
            return
        if state.evolution is None:
            raise ValueError("Evolution evidence is missing")
        if state.evolution.iterations < state.criteria.min_evolution_iterations:
            raise ValueError("Minimum evolution iteration requirement was not met")
        if state.evolution.improvements < state.criteria.min_improvements_required:
            raise ValueError("Minimum validated improvement requirement was not met")
        competition_id = _competition(state).id
        # Nothing is submitted until the uploaded file's token is used, so a failed
        # upload leaves the prepared artifact ready for the next attempt.
        token = await self.adapter.upload_submission(competition_id, str(artifact))
        state.submission_state = "uncertain"
        await self.checkpoint(state)
        try:
            state.submission = await self.adapter.create_submission(
                competition_id,
                token,
                file_name=artifact.name,
                message=f"AGENT-K mission {state.mission_id}",
            )
        except (httpx.HTTPStatusError, RateLimitError) as exc:
            if submission_refused(exc):
                state.submission_state = "prepared"
                await self.checkpoint(state)
            raise
        state.submission_state = "pending"
        await self.checkpoint(state)
        await self._await_submission(state)

    async def checkpoint(self, state: MissionState) -> None:
        """Publish replayable data once and a compact runtime archive at each boundary."""
        archive_root = self.workdir / "archives"
        archive_root.mkdir(exist_ok=True)
        if self.data_artifact is None and state.splits is not None:
            data_path = archive_root / "dataset.tar.gz"
            await asyncio.to_thread(
                _archive_paths, data_path, self.workdir, ("dataset", "inputs", "trusted")
            )
            reference = await self.tracker.upload(data_path, role="dataset-checkpoint")
            self.data_artifact = ArtifactPointer(
                artifact_id=reference.artifact_id,
                sha256=await asyncio.to_thread(file_sha256, data_path),
                size_bytes=data_path.stat().st_size,
            )
        state_file = self.workdir / "mission.json"
        state_file.write_text(state.model_dump_json(), encoding="utf-8")
        state_file.chmod(0o600)
        runtime = archive_root / f"runtime-{uuid.uuid4().hex}.tar.gz"
        names = ["mission.json", "baseline.py", "submission.csv"]
        if state.selected_program:
            names.append(str(Path(state.selected_program).relative_to(self.workdir)))
        if state.seed_program:
            names.append(str(Path(state.seed_program).relative_to(self.workdir)))
        if state.native_checkpoint:
            names.append(str(Path(state.native_checkpoint).relative_to(self.workdir)))
        await asyncio.to_thread(_archive_paths, runtime, self.workdir, tuple(dict.fromkeys(names)))
        reference = await self.tracker.upload(runtime, role="runtime-checkpoint")
        payload = CheckpointPayload(
            workspace_root=str(self.workdir),
            state=state.model_dump(mode="json"),
            data_artifact=self.data_artifact,
            runtime_artifact=ArtifactPointer(
                artifact_id=reference.artifact_id,
                sha256=await asyncio.to_thread(file_sha256, runtime),
                size_bytes=runtime.stat().st_size,
            ),
        )
        await self.emitter.emit(
            "checkpoint-created",
            {
                "name": runtime.name,
                "phase": state.phases_completed[-1] if state.phases_completed else "discovery",
            },
        )
        await self.client.save_snapshot(
            self.job,
            MissionSnapshot(
                sequence=self.tracker.sequence,
                created_at=datetime.now(UTC),
                payload=payload.model_dump(mode="json", by_alias=True),
            ),
        )
        runtime.unlink()

    async def check_control(self, state: MissionState) -> None:
        """Acknowledge pause or cancel only after a durable snapshot exists."""
        directive = await self.client.get_control(self.job)
        if directive.action is ControlAction.CONTINUE:
            return
        await self.checkpoint(state)
        action: Literal["pause", "cancel"] = (
            "pause" if directive.action is ControlAction.PAUSE else "cancel"
        )
        if action == "pause":
            await self.emitter.emit(
                "state-delta",
                [
                    {"op": "replace", "path": "/status", "value": "paused"},
                ],
            )
        else:
            await self.emitter.emit_mission_complete(
                success=False,
                final_rank=None,
                final_score=None,
                error_message=directive.reason or action,
                total_submissions=int(state.submission is not None),
                evolution_generations=state.evolution_iterations,
                evolution_iterations=state.evolution_iterations,
                duration_ms=int((time.monotonic() - self.started) * 1000),
                phases_completed=state.phases_completed,
            )
        raise MissionInterruptedError(
            action, directive.reason, final_event_sequence=self.tracker.sequence
        )

    async def _run_agent(self, agent: Agent[DepsT, OutputT], prompt: str, deps: DepsT) -> OutputT:
        return await run_agent(
            agent,
            prompt,
            deps=deps,
            emitter=self.emitter,
            model=self._agent_model(),
            model_settings=ModelSettings(timeout=self.settings.agent_request_timeout_seconds),
            usage_limits=UsageLimits(
                request_limit=self.settings.agent_request_limit,
                tool_calls_limit=self.settings.agent_tool_call_limit,
            ),
            timeout_seconds=self.settings.agent_run_timeout_seconds,
        )

    def _agent_model(self) -> Model | str:
        return resolve_model(self.settings.model, *self.settings.fallback_models)

    def _evaluation_context(
        self, state: MissionState, spec: CandidateSpec, *, acceptance: bool = False
    ) -> EvolutionContext:
        _, splits = _dataset(state)
        if self.settings.sandbox_image is None:
            raise ValueError("AGENT_K_SANDBOX_IMAGE must pin an immutable candidate image digest")
        return EvolutionContext(
            split=splits.acceptance if acceptance else splits.validation,
            spec=spec,
            image=self.settings.sandbox_image,
            workdir=str(self.workdir / "evolution"),
            limits=self._sandbox_limits(self._wall_seconds(state, acceptance=acceptance)),
            gpu_devices=self.settings.gpu_devices
            if spec.engine
            in {
                CandidateEngine.KUMO,
                CandidateEngine.RESNET18,
                CandidateEngine.TRANSFORMER,
            }
            else (),
        )

    def _wall_seconds(self, state: MissionState, *, acceptance: bool = False) -> float:
        """Return the running time one evaluation on a trusted split is allowed."""
        manifest, splits = _dataset(state)
        split = splits.acceptance if acceptance else splits.validation
        return evaluation_wall_seconds(
            self.settings.evaluation_timeout_seconds,
            train_rows=split.manifest.train.row_count,
            full_rows=manifest.train.row_count,
        )

    def _sandbox_limits(self, wall_seconds: float | None = None) -> SandboxLimits:
        """Size every candidate container, in search and at submission, from settings.

        Args:
            wall_seconds: Running time allowed; the whole evaluation limit when unset,
                which is what the submission run on the full training table receives.
        """
        return SandboxLimits(
            cpus=self.settings.sandbox_cpus,
            memory_bytes=self.settings.sandbox_memory_bytes,
            wall_seconds=wall_seconds or self.settings.evaluation_timeout_seconds,
        )

    async def _resampled_challenger(
        self,
        state: MissionState,
        program: Path,
        parameters: dict[str, Any],
        baseline_seconds: float,
    ) -> None:
        """Measure a fold-averaged, early-stopped LightGBM against the plain baseline.

        The plain baseline fits one model with a fixed tree count. The challenger
        also takes the training settings that match the competition metric. It
        becomes the starting point for evolution only when it scores better on the
        same trusted validation rows; the plain baseline stays the acceptance
        reference either way. It is skipped when the baseline's measured duration
        shows it cannot finish inside the evaluation limit and the phase.
        """
        manifest, splits = _dataset(state)
        if state.baseline is None:
            raise ValueError("A plain baseline is required before its challenger")
        if not challenger_affordable(
            baseline_seconds,
            evaluation_seconds=self._wall_seconds(state),
            remaining_seconds=self.settings.phase_timeout_seconds - baseline_seconds,
        ):
            await self.emitter.emit(
                "task-progress",
                {
                    "taskId": "prototype-baseline",
                    "progress": 100,
                    "message": "Cross-validated LightGBM skipped: the plain baseline took "
                    f"{baseline_seconds:.0f} seconds, so five folds would not fit the budget",
                },
            )
            return
        spec = build_candidate_spec(
            splits.validation,
            candidate_id="baseline-resampled",
            engine=CandidateEngine.LIGHTGBM,
            metric_id=_metric(_competition(state)),
            hyperparameters={
                **parameters,
                **challenger_parameters(
                    _metric(_competition(state)), manifest.class_labels, state.target_profiles
                ),
            },
        )
        await self._measure_challenger(
            state,
            program,
            lambda: spec,
            name="Cross-validated LightGBM",
            reference="plain baseline",
            failure="Cross-validated LightGBM failed",
        )

    async def _character_challenger(
        self, state: MissionState, program: Path, baseline_seconds: float
    ) -> None:
        """Measure a TF-IDF model that also reads character n-grams against the text baseline.

        The plain baseline weighs whole words and always chooses the more
        probable class. The challenger adds character n-grams, which match a
        word to its misspellings and inflections, and tunes the decision cutoff
        where the metric and classes allow one. It needs no GPU or model files.
        It becomes the starting point for evolution only when it scores better
        on the same trusted validation rows; the plain baseline stays the
        acceptance reference either way. It is skipped when the baseline's
        measured duration shows it cannot finish inside the evaluation limit
        and the phase.
        """
        manifest, splits = _dataset(state)
        if not challenger_affordable(
            baseline_seconds,
            evaluation_seconds=self._wall_seconds(state),
            remaining_seconds=self.settings.phase_timeout_seconds - baseline_seconds,
            cost=_CHARACTER_COST,
        ):
            await self.emitter.emit(
                "task-progress",
                {
                    "taskId": "prototype-baseline",
                    "progress": 100,
                    "message": "Character n-gram TF-IDF skipped: the plain baseline took "
                    f"{baseline_seconds:.0f} seconds, so it would not fit the budget",
                },
            )
            return
        metric = _metric(_competition(state))
        await self._measure_challenger(
            state,
            program,
            lambda: build_candidate_spec(
                splits.validation,
                candidate_id="baseline-characters",
                engine=CandidateEngine.TFIDF_LINEAR,
                metric_id=metric,
                hyperparameters=text_challenger_parameters(metric, manifest.class_labels),
            ),
            name="Character n-gram TF-IDF",
            reference="plain baseline",
            failure="Character n-gram TF-IDF failed",
        )

    async def _scheduled_challenger(
        self, state: MissionState, program: Path, baseline_seconds: float
    ) -> None:
        """Measure a ResNet18 trained on a warmup and cosine schedule against the baseline.

        The plain baseline trains at one constant rate. The challenger raises the
        rate over the first tenth of training and lowers it to zero along a half
        cosine, and smooths the labels of a classification target. It trains for
        as many epochs from the same weights, so it costs about what the baseline
        did. It becomes the starting point for evolution only when it scores
        better on the same trusted validation rows; the plain baseline stays the
        acceptance reference either way. It is skipped when the baseline's
        measured duration shows it cannot finish inside the evaluation limit and
        the phase.
        """
        manifest, splits = _dataset(state)
        if not challenger_affordable(
            baseline_seconds,
            evaluation_seconds=self._wall_seconds(state),
            remaining_seconds=self.settings.phase_timeout_seconds - baseline_seconds,
            cost=_SCHEDULED_COST,
        ):
            await self.emitter.emit(
                "task-progress",
                {
                    "taskId": "prototype-baseline",
                    "progress": 100,
                    "message": "Scheduled ResNet18 skipped: the plain baseline took "
                    f"{baseline_seconds:.0f} seconds, so it would not fit the budget",
                },
            )
            return
        await self._measure_challenger(
            state,
            program,
            lambda: build_candidate_spec(
                splits.validation,
                candidate_id="baseline-scheduled",
                engine=CandidateEngine.RESNET18,
                metric_id=_metric(_competition(state)),
                hyperparameters=vision_challenger_parameters(manifest.class_labels),
                offline_assets=self._offline_assets(
                    CandidateEngine.RESNET18, Path(splits.validation.candidate_input_root)
                ),
            ),
            name="Scheduled ResNet18",
            reference="plain baseline",
            failure="Scheduled ResNet18 failed",
        )

    async def _measure_challenger(
        self,
        state: MissionState,
        program: Path,
        build: Callable[[], CandidateSpec],
        *,
        name: str,
        reference: str,
        failure: str,
        task_id: str = "prototype-baseline",
    ) -> None:
        """Score one challenger on validation rows and start evolution from it when it wins.

        Args:
            state: Mission state holding the candidate evolution would start from.
            program: Seed program the challenger runs under its own settings.
            build: Builds the challenger's contract; a missing asset fails here.
            name: What the challenger is called at the start of a report.
            reference: What the candidate it is measured against is called.
            failure: Start of the report when the challenger cannot be measured.
            task_id: Browser task the reports belong to.

        A challenger that fails is reported and leaves the state unchanged, so
        the mission continues from the candidate it already measured.
        """
        if state.baseline is None:
            raise ValueError("A measured baseline is required before a challenger")
        try:
            spec = build()
            result, feedback = await asyncio.to_thread(
                evaluate_with_feedback, program, self._evaluation_context(state, spec)
            )
        except (ValueError, OSError, RuntimeError) as exc:
            await self.emitter.emit(
                "task-error",
                {
                    "taskId": task_id,
                    "error": _bounded(str(exc)),
                    "message": f"{failure}; retaining the {reference}",
                },
            )
            return
        state.baselines.append(result)
        selected = _better(result, state.baseline)
        await self.emitter.emit(
            "task-progress",
            {
                "taskId": task_id,
                "progress": 100,
                "message": f"{name} scored {result.score:.6g} against the "
                f"{reference}'s {state.baseline.score:.6g} on validation; "
                + ("evolution starts from it" if selected else f"the {reference} is kept"),
            },
        )
        if selected:
            state.baseline, state.baseline_spec, state.baseline_feedback = result, spec, feedback

    async def _kumo_challenger(self, state: MissionState, program: Path) -> None:
        """Measure the fixed pretrained Kumo model against the candidate already selected.

        It runs only on a worker with a GPU and verified offline weights, and
        only for one target, which is all the model predicts. It becomes the
        starting point for evolution only when it scores better on the same
        trusted validation rows. A missing asset or a failed run is reported
        and leaves the mission on the candidate it already measured.
        """
        manifest, splits = _dataset(state)
        blocker = kumo_challenger_blocker(
            gpu_devices=self.settings.gpu_devices,
            weights=self.settings.kumo_cache,
            target_count=len(manifest.target_columns),
        )
        if blocker is not None:
            await self.emitter.emit(
                "task-progress", {"taskId": "kumo", "progress": 100, "message": blocker}
            )
            return
        await self._measure_challenger(
            state,
            program,
            lambda: build_candidate_spec(
                splits.validation,
                candidate_id="kumo",
                engine=CandidateEngine.KUMO,
                metric_id=_metric(_competition(state)),
                hyperparameters={"size": "small", "num_estimators": 8},
                offline_assets=self._offline_assets(
                    CandidateEngine.KUMO, Path(splits.validation.candidate_input_root)
                ),
            ),
            name="Kumo",
            reference="LightGBM candidate",
            failure="Kumo evaluation failed",
            task_id="kumo",
        )

    async def _transformer_challenger(
        self, state: MissionState, program: Path, elapsed_seconds: float
    ) -> None:
        """Measure a fine-tuned pretrained transformer against the TF-IDF baseline.

        The linear baseline reads word counts. A pretrained sequence model reads
        word order and meaning, and usually scores better on text once it is
        fine-tuned. It runs only on a worker that has a GPU and a mounted model
        directory, and becomes the starting point for evolution only when it
        scores better on the same trusted validation rows. The TF-IDF baseline
        stays the acceptance reference either way.
        """
        _, splits = _dataset(state)
        if state.baseline is None:
            raise ValueError("A text baseline is required before its challenger")
        blocker = transformer_challenger_blocker(
            gpu_devices=self.settings.gpu_devices,
            weights=self.settings.transformer_cache,
            remaining_seconds=self.settings.phase_timeout_seconds - elapsed_seconds,
            evaluation_seconds=self._wall_seconds(state),
        )
        if blocker is not None:
            await self.emitter.emit(
                "task-progress",
                {"taskId": "prototype-baseline", "progress": 100, "message": blocker},
            )
            return
        await self._measure_challenger(
            state,
            program,
            lambda: build_candidate_spec(
                splits.validation,
                candidate_id="transformer",
                engine=CandidateEngine.TRANSFORMER,
                metric_id=_metric(_competition(state)),
                hyperparameters=dict(_TRANSFORMER_CHALLENGER),
                offline_assets=self._offline_assets(
                    CandidateEngine.TRANSFORMER, Path(splits.validation.candidate_input_root)
                ),
            ),
            name="The fine-tuned transformer",
            reference="TF-IDF baseline",
            failure="Transformer fine-tuning failed",
        )

    def _offline_assets(self, engine: CandidateEngine, input_root: Path) -> dict[str, str]:
        sources = {
            CandidateEngine.KUMO: ("kumo", self.settings.kumo_cache),
            CandidateEngine.RESNET18: ("vision", self.settings.vision_weights),
            CandidateEngine.TRANSFORMER: ("transformer", self.settings.transformer_cache),
        }
        if engine not in sources:
            return {}
        name, source = sources[engine]
        if source is None:
            if engine is CandidateEngine.RESNET18:
                return {}
            raise ValueError(f"Verified offline assets are required for {engine.value}")
        if engine is CandidateEngine.RESNET18 and not source.is_file():
            raise ValueError("Vision pretrained weights must be a checkpoint file")
        destination = input_root / "assets" / name
        if not destination.exists():
            destination.parent.mkdir(exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination)
            else:
                shutil.copy2(source, destination)
        relative = str(destination.relative_to(input_root))
        if engine is CandidateEngine.KUMO:
            return {
                "hf_cache": relative + "/hf-cache",
                "kumo_manifest": relative + "/manifest.json",
            }
        if engine is CandidateEngine.RESNET18:
            return {"resnet18_weights": relative}
        return {"transformer_model": relative}

    async def _accept_selected(self, state: MissionState) -> None:
        """Score the plain baseline, the search's starting point, and the selection.

        The three are often the same program under the same settings: a search that
        verified no improvement selects the candidate it started from, which is the
        plain baseline unless a challenger replaced it. Training is seeded, so each
        distinct candidate is evaluated once and its score reused.
        """
        _, splits = _dataset(state)
        if state.baseline_spec is None or state.selected_program is None:
            raise ValueError("Missing selected candidate")
        input_root = Path(splits.acceptance.candidate_input_root)
        spec = build_candidate_spec(
            splits.acceptance,
            candidate_id="acceptance",
            engine=state.baseline_spec.engine,
            metric_id=state.baseline_spec.metric_id,
            hyperparameters=state.baseline_spec.hyperparameters,
            offline_assets=self._offline_assets(state.baseline_spec.engine, input_root),
        )
        baseline_program = self.workdir / "baseline.py"
        reference_spec = state.reference_spec or state.baseline_spec
        reference = build_candidate_spec(
            splits.acceptance,
            candidate_id="acceptance-baseline",
            engine=reference_spec.engine,
            metric_id=reference_spec.metric_id,
            hyperparameters=reference_spec.hyperparameters,
            offline_assets=self._offline_assets(reference_spec.engine, input_root),
        )
        scored: dict[tuple[str, str], EvaluationResult] = {}

        async def score(program: Path, candidate: CandidateSpec) -> EvaluationResult:
            key = acceptance_key(program, candidate)
            if key not in scored:
                scored[key] = await asyncio.to_thread(
                    evaluate_program,
                    program,
                    self._evaluation_context(state, candidate, acceptance=True),
                )
            return scored[key]

        baseline = await score(baseline_program, reference)
        state.reference_acceptance = baseline
        winning_spec = reference_spec
        winning_validation = state.reference_baseline or state.baseline
        seed_program = Path(state.seed_program) if state.seed_program else baseline_program
        if seed_program != baseline_program or state.baseline_spec != reference_spec:
            try:
                seed = await score(seed_program, spec)
            except (ValueError, OSError) as exc:
                await self.emitter.emit(
                    "task-error",
                    {
                        "taskId": "acceptance-seed",
                        "error": str(exc),
                    },
                )
            else:
                if _better(seed, baseline):
                    baseline = seed
                    baseline_program = seed_program
                    winning_spec = state.baseline_spec
                    winning_validation = state.baseline
        try:
            selected = await score(Path(state.selected_program), spec)
        except (ValueError, OSError) as exc:
            await self.emitter.emit(
                "task-error",
                {
                    "taskId": "acceptance-selected",
                    "error": str(exc),
                },
            )
            selected = baseline
        state.acceptance = selected
        if not _better(selected, baseline):
            state.selected_program = str(baseline_program)
            state.acceptance = baseline
            state.baseline_spec = winning_spec
            state.baseline = winning_validation
            if state.evolution is not None:
                state.evolution = state.evolution.model_copy(
                    update={
                        "selected_baseline": True,
                        "program_path": str(baseline_program),
                        "improvements": 0,
                        "validation": state.baseline,
                    }
                )

    async def _await_submission(self, state: MissionState) -> None:
        if state.submission is None:
            raise ValueError("Cannot await a submission without a receipt")
        deadline = time.monotonic() + min(300, self.settings.phase_timeout_seconds - 1)
        while time.monotonic() < deadline:
            await self.check_control(state)
            state.submission = await self.adapter.get_submission_status(
                _competition(state).id,
                state.submission.id,
            )
            if state.submission.status == "complete":
                state.submission_state = "complete"
                return
            if state.submission.status == "error":
                raise ValueError(state.submission.error_message or "Kaggle rejected the submission")
            await asyncio.sleep(10)
        await self.checkpoint(state)
        raise TimeoutError("Kaggle evaluation is pending; resume will poll the existing receipt")

    async def _legacy_challenger(self, state: MissionState) -> None:
        if not state.legacy_program_code or state.baseline_spec is None or state.baseline is None:
            return
        program = self.workdir / "legacy.py"
        program.write_text(state.legacy_program_code, encoding="utf-8")
        try:
            result = await asyncio.to_thread(
                evaluate_program,
                program,
                self._evaluation_context(state, state.baseline_spec),
            )
        except (ValueError, OSError, RuntimeError) as exc:
            await self.emitter.emit(
                "task-error",
                {
                    "taskId": "legacy-validation",
                    "error": str(exc),
                    "message": "Legacy program did not pass the current prediction contract; "
                    "using the validated baseline",
                },
            )
        else:
            state.baselines.append(result)
            if _better(result, state.baseline):
                state.baseline = result
                state.baseline_feedback = None
                state.selected_program = str(program)
        state.legacy_program_code = None

    async def _prepare_submission(self, state: MissionState) -> Path:
        """Write the submission file, falling back to the plain baseline when needed.

        The selected program has only ever run on the trusted splits. On the full
        training table and the competition's own prediction rows it can still
        fail, for example on a category or a missing value those splits never
        held. The plain baseline is then reported and submitted in its place,
        so a mission that measured a working model still produces a file.
        """
        try:
            return await self._infer_submission(state)
        except (ValueError, OSError) as exc:
            if not fall_back_to_reference(state, self.workdir / "baseline.py"):
                raise
            await self.emitter.emit(
                "task-error",
                {
                    "taskId": "submission-selected",
                    "error": _bounded(str(exc)),
                    "message": "The selected candidate failed on the competition's prediction "
                    "rows; preparing the submission from the plain baseline",
                },
            )
        return await self._infer_submission(state)

    async def _infer_submission(self, state: MissionState) -> Path:
        manifest, _ = _dataset(state)
        if state.baseline_spec is None or state.selected_program is None:
            raise ValueError("Missing selected candidate")
        input_root = self.workdir / "dataset"
        assets = self._offline_assets(state.baseline_spec.engine, input_root)
        spec = build_submission_spec(
            manifest,
            candidate_id="submission",
            engine=state.baseline_spec.engine,
            metric_id=state.baseline_spec.metric_id,
            hyperparameters=state.baseline_spec.hyperparameters,
            offline_assets=assets,
        )
        (input_root / "spec.json").write_text(spec.model_dump_json(), encoding="utf-8")
        output_root = self.workdir / "submission"
        output_root.mkdir(exist_ok=True)
        if self.settings.sandbox_image is None:
            raise ValueError("Sandbox image is required")
        execution = await run_candidate_sandbox(
            SandboxRequest(
                image=self.settings.sandbox_image,
                input_root=input_root,
                output_root=output_root,
                candidate_program=Path(state.selected_program),
                limits=self._sandbox_limits(),
                gpu_devices=self.settings.gpu_devices
                if spec.engine
                in {
                    CandidateEngine.KUMO,
                    CandidateEngine.RESNET18,
                    CandidateEngine.TRANSFORMER,
                }
                else (),
            ),
        )
        if (
            execution.exit_code
            or execution.timed_out
            or execution.oom_killed
            or execution.output_limit_exceeded
        ):
            raise ValueError(
                f"Submission inference failed: exit={execution.exit_code}, "
                f"timeout={execution.timed_out}, oom={execution.oom_killed}, "
                f"output_limit={execution.output_limit_exceeded}; "
                f"stderr={execution.stderr[-4000:]}"
            )
        result = CandidateResult.model_validate_json((output_root / "result.json").read_bytes())
        if (
            result.status is not CandidateStatus.SUCCEEDED
            or result.candidate_id != spec.candidate_id
        ):
            raise ValueError("Submission result identity or terminal status is invalid")
        if result.predictions_path is None:
            raise ValueError("Submission inference produced no predictions")
        prediction = (output_root / result.predictions_path).resolve()
        if not prediction.is_relative_to(output_root.resolve()) or prediction.is_symlink():
            raise ValueError("Submission predictions escaped their output directory")
        if file_sha256(prediction) != result.predictions_sha256:
            raise ValueError("Submission prediction digest does not match the result contract")
        destination = self.workdir / "submission.csv"
        write_submission(prediction, manifest, input_root, destination, metric_id=spec.metric_id)
        return destination


@dataclass
class DiscoveryNode(BaseNode[MissionState, MissionContext, MissionRunResult]):
    """Select a competition and transition to research."""

    async def run(self, ctx: GraphRunContext[MissionState, MissionContext]) -> ResearchNode:
        """Complete discovery through the shared phase lifecycle."""
        await ctx.deps.phase("discovery", ctx.state, ctx.deps.discovery)
        return ResearchNode()


@dataclass
class ResearchNode(BaseNode[MissionState, MissionContext, MissionRunResult]):
    """Discover dataset structure and collect evidence."""

    async def run(self, ctx: GraphRunContext[MissionState, MissionContext]) -> PrototypeNode:
        """Complete research through the shared phase lifecycle."""
        await ctx.deps.phase("research", ctx.state, ctx.deps.research)
        return PrototypeNode()


@dataclass
class PrototypeNode(BaseNode[MissionState, MissionContext, MissionRunResult]):
    """Establish independently scored baselines."""

    async def run(self, ctx: GraphRunContext[MissionState, MissionContext]) -> EvolutionNode:
        """Complete prototyping through the shared phase lifecycle."""
        await ctx.deps.phase("prototype", ctx.state, ctx.deps.prototype)
        return EvolutionNode()


@dataclass
class EvolutionNode(BaseNode[MissionState, MissionContext, MissionRunResult]):
    """Optimize with OpenEvolve only."""

    async def run(self, ctx: GraphRunContext[MissionState, MissionContext]) -> SubmissionNode:
        """Complete native evolution through the shared phase lifecycle."""
        await ctx.deps.phase("evolution", ctx.state, ctx.deps.evolution)
        return SubmissionNode()


@dataclass
class SubmissionNode(BaseNode[MissionState, MissionContext, MissionRunResult]):
    """Perform independent acceptance and prepare the final artifact."""

    async def run(
        self, ctx: GraphRunContext[MissionState, MissionContext]
    ) -> End[MissionRunResult]:
        """Finish the mission with truthful local and external result separation."""
        await ctx.deps.phase("submission", ctx.state, ctx.deps.submission)
        state = ctx.state
        duration = int((time.monotonic() - ctx.deps.started) * 1000)
        score = state.submission.public_score if state.submission else None
        await ctx.deps.emitter.emit_mission_complete(
            success=True,
            error_message=None,
            final_rank=None,
            final_score=score,
            total_submissions=int(state.submission is not None),
            evolution_generations=state.evolution_iterations,
            evolution_iterations=state.evolution_iterations,
            duration_ms=duration,
            phases_completed=state.phases_completed,
        )
        return End(
            MissionRunResult(
                mission_id=state.mission_id,
                competition_id=_competition(state).id,
                final_score=score,
                total_submissions=int(state.submission is not None),
                evolution_generations=state.evolution_iterations,
                evolution_iterations=state.evolution_iterations,
                duration_ms=duration,
                phases_completed=tuple(state.phases_completed),
                final_event_sequence=ctx.deps.tracker.sequence,
                artifacts=tuple(state.artifact_references),
            )
        )


async def run_agent(
    agent: Agent[DepsT, OutputT],
    prompt: str,
    *,
    deps: DepsT,
    emitter: EventEmitter,
    model: Model | str,
    model_settings: ModelSettings | None = None,
    usage_limits: UsageLimits | None = None,
    timeout_seconds: float | None = None,
) -> OutputT:
    """Run an agent node by node, reporting its tool calls as mission events.

    Args:
        agent: Agent singleton whose model is resolved only for this run.
        prompt: User prompt for the run.
        deps: Run-scoped dependencies injected into tools and instructions.
        emitter: Durable sink for ``tool-start``, ``tool-result``, and ``tool-error``.
        model: Resolved model or fallback chain.
        model_settings: Per-request settings such as the provider timeout.
        usage_limits: Request and tool-call budget for the whole run.
        timeout_seconds: Wall-clock deadline for the whole run; unbounded when unset.

    Returns:
        The validated agent output.

    Raises:
        AgentRunError: The run exceeds its budget or deadline, or the model misbehaves.
        FallbackExceptionGroup: Every model in a fallback chain fails.

    Only tools named in ``AGENT_TOOL_TASKS`` are reported. Each call is reported
    when the model requests it and each result when that tool finishes, so a
    result carries its own tool's duration even when one response requests
    several. Events carry bounded arguments and a result summary, never prompts
    or full tool content. The request limit and per-request timeout bound a run
    only by their product, so the deadline keeps one slow advisory run from
    consuming its whole phase.
    """
    try:
        async with asyncio.timeout(timeout_seconds) as deadline:
            return await _iterate_agent(
                agent,
                prompt,
                deps=deps,
                emitter=emitter,
                model=model,
                model_settings=model_settings,
                usage_limits=usage_limits,
            )
    except TimeoutError as exc:
        if not deadline.expired():
            raise
        raise AgentRunError(
            f"Agent {agent.name} exceeded its {timeout_seconds:g}-second run deadline"
        ) from exc


async def _iterate_agent(
    agent: Agent[DepsT, OutputT],
    prompt: str,
    *,
    deps: DepsT,
    emitter: EventEmitter,
    model: Model | str,
    model_settings: ModelSettings | None,
    usage_limits: UsageLimits | None,
) -> OutputT:
    started: dict[str, tuple[str, float]] = {}
    async with agent.iter(
        prompt,
        deps=deps,
        model=model,
        model_settings=model_settings,
        usage_limits=usage_limits,
    ) as run:
        async for node in run:
            if not Agent.is_call_tools_node(node):
                continue
            # Streaming the node runs its tools and yields each result as it arrives.
            async with node.stream(run.ctx) as events:
                async for event in events:
                    if isinstance(event, FunctionToolCallEvent):
                        call = event.part
                        if call.tool_name not in AGENT_TOOL_TASKS:
                            continue
                        task_id, tool_type = AGENT_TOOL_TASKS[call.tool_name]
                        started[call.tool_call_id] = (task_id, time.monotonic())
                        await emitter.emit_tool_start(
                            task_id,
                            call.tool_call_id,
                            tool_type,
                            call.tool_name,
                            _tool_arguments(call),
                        )
                    elif isinstance(event, FunctionToolResultEvent):
                        await _report_tool_result(emitter, event.result, started)
        usage = run.usage()
        logfire.info(
            "agent_run_complete",
            agent=agent.name,
            requests=usage.requests,
            tool_calls=usage.tool_calls,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )
        if run.result is None:
            raise AgentRunError(f"Agent {agent.name} ended without a result")
        return run.result.output


def acceptance_key(program: Path, spec: CandidateSpec) -> tuple[str, str]:
    """Identify one acceptance evaluation by what determines its score.

    Args:
        program: Candidate program file.
        spec: Acceptance contract the program would run under.

    Returns:
        The program's content digest and the contract without its candidate
        identifier, which labels a run and changes nothing a candidate computes.

    Raises:
        OSError: The program cannot be read.
    """
    return file_sha256(program), spec.model_dump_json(exclude={"candidate_id"})


def evaluation_wall_seconds(
    limit_seconds: float,
    *,
    train_rows: int | None,
    full_rows: int | None,
) -> float:
    """Allow an evaluation the share of the limit that its share of training rows earns.

    Args:
        limit_seconds: Running time the submission run on the full training table gets.
        train_rows: Training rows in the split being evaluated.
        full_rows: Training rows in the whole competition table.

    Returns:
        The limit scaled by the fraction of rows the split trains on, never below
        one second, and the whole limit when either count is unknown.

    A candidate is searched on the validation split, which holds about three
    fifths of the training rows, then accepted on four fifths and finally trained
    on all of them under the same configured limit. Training time grows with rows,
    so a candidate allowed the whole limit during the search would be killed at
    acceptance or submission and replaced by the plain baseline. Scaling the
    earlier limits keeps every candidate the search accepts inside the final one.
    """
    if not train_rows or not full_rows or train_rows >= full_rows:
        return float(limit_seconds)
    return max(1.0, limit_seconds * train_rows / full_rows)


def challenger_affordable(
    baseline_seconds: float,
    *,
    evaluation_seconds: float,
    remaining_seconds: float,
    cost: float = _RESAMPLING_COST,
) -> bool:
    """Decide whether a costlier challenger of the plain baseline fits the prototype budget.

    Args:
        baseline_seconds: Measured duration of the plain baseline evaluation.
        evaluation_seconds: Longest a single candidate evaluation may run.
        remaining_seconds: Time left before the phase deadline.
        cost: How many times the baseline's duration the challenger is projected
            to take; the resampled LightGBM challenger's by default.

    Returns:
        Whether the challenger is expected to finish inside one evaluation and
        the phase keeps room for a further evaluation after it.

    The projection is a lower bound on the challenger's cost, so a challenger
    can still reach the evaluation limit; it is then reported and the plain
    baseline is kept. The remaining-time check is what protects the phase.
    """
    projected = baseline_seconds * cost
    return projected <= evaluation_seconds and remaining_seconds >= 2 * evaluation_seconds


def challenger_parameters(
    metric: MetricId,
    class_labels: tuple[str, ...],
    targets: Sequence[TargetProfile],
) -> dict[str, JsonValue]:
    """Choose the resampled LightGBM challenger's training settings for one competition.

    Args:
        metric: Trusted competition metric.
        class_labels: Classes of a classification target; empty for regression.
        targets: Training-only target profiles measured during research.

    Returns:
        Five early-stopped folds, with a logarithmic target transform when the
        metric scores relative error and every profiled target is non-negative,
        and a tuned decision when the metric and classes support one.

    The additions are settings the candidate contract already accepts. The
    challenger replaces the plain baseline only when it scores better on trusted
    validation rows, so a setting that hurts leaves the plain baseline in place.
    """
    parameters = dict(_RESAMPLED_LIGHTGBM)
    if class_labels:
        from .tabular import tuned_decision_supported

        if tuned_decision_supported(metric, class_labels):
            parameters["decision_threshold"] = "tuned"
    elif (
        metric in _LOGARITHMIC_METRICS
        and targets
        and all(
            target.kind == "regression" and target.minimum is not None and target.minimum >= 0.0
            for target in targets
        )
    ):
        parameters["target_transform"] = "log1p"
    return parameters


def text_challenger_parameters(
    metric: MetricId, class_labels: tuple[str, ...]
) -> dict[str, JsonValue]:
    """Choose the character n-gram TF-IDF challenger's settings for one competition.

    Args:
        metric: Trusted competition metric.
        class_labels: Classes of a classification target; empty for regression.

    Returns:
        Character n-grams up to five long beside the words, with a tuned
        decision cutoff for two classes scored on a label metric.

    The challenger replaces the plain baseline only when it scores better on
    trusted validation rows, so a setting that hurts leaves the baseline in place.
    """
    parameters = dict(_CHARACTER_TFIDF)
    if len(class_labels) == 2 and metric in CUTOFF_METRICS:
        parameters["decision_threshold"] = "tuned"
    return parameters


def vision_challenger_parameters(class_labels: tuple[str, ...]) -> dict[str, JsonValue]:
    """Choose the scheduled ResNet18 challenger's settings for one competition.

    Args:
        class_labels: Classes of a classification target; empty for regression.

    Returns:
        A learning rate that warms up over a tenth of training and then falls to
        zero along a half cosine, with label smoothing for a classification target.

    The challenger replaces the plain baseline only when it scores better on
    trusted validation rows, so a setting that hurts leaves the baseline in place.
    """
    parameters = dict(_SCHEDULED_RESNET)
    if class_labels:
        parameters["label_smoothing"] = _SCHEDULED_SMOOTHING
    return parameters


def kumo_challenger_blocker(
    *,
    gpu_devices: Sequence[str],
    weights: Path | None,
    target_count: int,
) -> str | None:
    """Explain why a tabular mission cannot measure the pretrained Kumo challenger.

    Args:
        gpu_devices: GPU devices the worker grants candidate containers.
        weights: Verified offline Kumo weights the worker mounts, when configured.
        target_count: Targets the competition asks for.

    Returns:
        The reason to report, or nothing when the challenger can run.

    Kumo predicts one target. A mission with several is told so here instead
    of failing when the challenger's contract is built.
    """
    if not gpu_devices:
        return "Kumo skipped: a validated GPU worker is not configured"
    if weights is None:
        return "Kumo skipped: verified offline weights are not configured"
    if target_count != 1:
        return f"Kumo skipped: it predicts one target and the competition has {target_count}"
    return None


def transformer_challenger_blocker(
    *,
    gpu_devices: Sequence[str],
    weights: Path | None,
    remaining_seconds: float,
    evaluation_seconds: float,
) -> str | None:
    """Explain why a text mission cannot measure a fine-tuned transformer challenger.

    Args:
        gpu_devices: GPU devices the worker grants candidate containers.
        weights: Local pretrained model directory the worker mounts, when configured.
        remaining_seconds: Time left before the prototype phase deadline.
        evaluation_seconds: Longest a single candidate evaluation may run.

    Returns:
        The reason to report, or nothing when the challenger can run.

    Fine-tuning on CPU does not finish inside an evaluation limit on realistic
    text, so a GPU is required instead of spending the limit to find that out.
    The time check keeps a challenger that runs to its limit inside the phase,
    whose deadline would otherwise end the mission attempt.
    """
    if not gpu_devices:
        return "Transformer challenger skipped: a validated GPU worker is not configured"
    if weights is None:
        return "Transformer challenger skipped: a pretrained model directory is not configured"
    if remaining_seconds < evaluation_seconds + _CHECKPOINT_MARGIN_SECONDS:
        return (
            f"Transformer challenger skipped: {max(remaining_seconds, 0.0):.0f} seconds remain "
            "in the phase, too few for one more evaluation"
        )
    return None


def fall_back_to_reference(state: MissionState, baseline_program: Path) -> bool:
    """Replace a selected candidate that cannot produce a submission with the plain baseline.

    Args:
        state: Mission state after acceptance has scored the selection.
        baseline_program: Seed program the plain baseline was measured with.

    Returns:
        Whether the state changed. It does not when the plain baseline is already
        selected or was never measured, so the caller's failure then stands.

    The state afterwards reports the plain baseline's own validation and
    acceptance scores and no improvement, never those of the candidate it replaces.
    """
    reference = state.reference_spec
    if reference is None or state.reference_baseline is None:
        return False
    if state.selected_program == str(baseline_program) and state.baseline_spec == reference:
        return False
    state.selected_program = str(baseline_program)
    state.baseline_spec, state.baseline = reference, state.reference_baseline
    state.acceptance = state.reference_acceptance
    if state.evolution is not None:
        state.evolution = state.evolution.model_copy(
            update={
                "selected_baseline": True,
                "program_path": str(baseline_program),
                "improvements": 0,
                "validation": state.baseline,
            }
        )
    return True


def rank_candidates(candidates: Sequence[Competition]) -> list[Competition]:
    """Order observed competitions for selection when no model can choose.

    Args:
        candidates: Competitions that already satisfy the mission's hard constraints.

    Returns:
        Candidates the account has joined first, then the most time remaining,
        then the largest prize pool, then identifier order, using only observed
        metadata.

    The data of a competition the account has not joined cannot be downloaded
    until its rules are accepted on Kaggle by hand, so a mission that selects
    one stops in research.
    """
    return sorted(
        candidates,
        key=lambda item: (
            not item.user_has_entered,
            -item.days_remaining,
            -(item.prize_pool or 0),
            item.id,
        ),
    )


def submission_refused(error: Exception) -> bool:
    """Report whether a failed submission request is known to have created nothing.

    Args:
        error: Failure raised while asking Kaggle to create a submission.

    Returns:
        True when Kaggle answered and refused: a rate limit, or a client-error
        status other than a request timeout. False for a server error, a
        timeout, or a broken connection, after which a submission may exist.

    A refused request needs no reconciliation, so the mission returns to its
    prepared artifact and can submit again. Any other failure keeps the receipt
    uncertain, because a second submission could spend a daily attempt twice.
    """
    if isinstance(error, RateLimitError):
        return True
    if not isinstance(error, httpx.HTTPStatusError):
        return False
    status = error.response.status_code
    return 400 <= status < 500 and status != httpx.codes.REQUEST_TIMEOUT


def summarize_tool_result(content: object) -> JsonValue:
    """Reduce a tool return to a bounded, browser-safe summary.

    Args:
        content: Value a tool returned to the model.

    Returns:
        An item count for collections, truncated text for notices, and the type
        name otherwise, so durable events never store full tool content.
    """
    if isinstance(content, str):
        return {"message": _bounded(content)}
    if isinstance(content, list | tuple | set | frozenset | dict):
        return {"items": len(content)}
    return {"type": type(content).__name__}


async def run_mission(job: JobLease, client: WorkerApiClient, workdir: Path) -> MissionRunResult:
    """Execute one fenced mission, restoring verified durable state when present.

    Args:
        job: Current server-issued job lease, command, and event sequence.
        client: Authenticated worker client used for fenced state and artifact writes.
        workdir: Private directory owned exclusively by this worker attempt.

    Returns:
        A terminal result referencing verified artifacts and the final event sequence.

    Raises:
        MissionInterruptedError: A pause or cancellation has been durably acknowledged.
        ValueError: Configuration, restored state, or a mission contract is invalid.
        TimeoutError: A phase or remote submission remains incomplete past its deadline.

    Provider and Kaggle failures propagate to the worker's retry policy. A submission
    with an uncertain remote outcome is reconciled before any new submission attempt.
    """
    from .lycurgus import mission_graph

    settings = load_settings()
    if not settings.sandbox_image:
        raise ValueError("Worker requires AGENT_K_SANDBOX_IMAGE before accepting ML jobs")
    workdir.mkdir(parents=True, exist_ok=True, mode=0o700)
    tracker = MissionTracker(job, client, sequence=job.event_sequence)
    state = MissionState(
        mission_id=job.mission_id, criteria=MissionCriteria.model_validate(job.command.criteria)
    )
    async with httpx.AsyncClient(follow_redirects=False) as http:
        context = MissionContext(
            job=job,
            client=client,
            workdir=workdir,
            settings=settings,
            adapter=KaggleAdapter(KaggleSettings(), http),
            http_client=http,
            tracker=tracker,
            emitter=EventEmitter(str(job.mission_id), tracker),
        )
        if job.command.checkpoint_id:
            state = await _restore(context, job.command.checkpoint_id)
        if (
            state.submission_state == "uncertain"
            and state.historical_submission_ids
            and not state.submission_reconciliation_required
        ):
            receipts = [
                await context.adapter.get_submission_status(_competition(state).id, receipt_id)
                for receipt_id in state.historical_submission_ids
            ]
            if all(receipt.status == "complete" for receipt in receipts):
                state.submission = receipts[-1]
                state.submission_state = "complete"
                await context.checkpoint(state)
        if state.submission_state == "uncertain":
            raise ValueError(
                "A previous submission may have succeeded; reconcile its receipt before resuming"
            )
        if "evolution" not in state.phases_completed:
            validate_model_specs(state.criteria.evolution_models or (settings.model,))
        first: DiscoveryNode | SubmissionNode = (
            SubmissionNode() if state.submission else DiscoveryNode()
        )
        result = await mission_graph.run(first, state=state, deps=context)
        return result.output


async def _restore(context: MissionContext, snapshot_id: uuid.UUID) -> MissionState:
    snapshot = await context.client.get_snapshot(context.job, snapshot_id)
    migration = snapshot.payload.get("migration")
    if isinstance(migration, dict):
        return await _restore_legacy(context, migration)
    payload = CheckpointPayload.model_validate(snapshot.payload)
    for name, pointer in (
        ("dataArtifact", payload.data_artifact),
        ("runtimeArtifact", payload.runtime_artifact),
    ):
        if pointer is None:
            continue
        signed = await context.client.request_download(context.job, pointer.artifact_id)
        archive = context.workdir / f"{name}.tar.gz"
        await context.client.download_file(
            signed,
            archive,
            expected_sha256=pointer.sha256,
            expected_size=pointer.size_bytes,
        )
        await asyncio.to_thread(_extract_checkpoint, archive, context.workdir)
    previous = payload.workspace_root
    state_data = payload.state
    if state_data is None:
        raise ValueError("Legacy snapshot requires validated migration before execution")
    restored = _rebase(state_data, previous, str(context.workdir))
    state = MissionState.model_validate(restored)
    if state.mission_id != context.job.mission_id:
        raise ValueError("Checkpoint belongs to another mission")
    context.data_artifact = payload.data_artifact
    if state.baseline_spec is not None and state.splits is not None:
        for split in (state.splits.validation, state.splits.acceptance):
            context._offline_assets(state.baseline_spec.engine, Path(split.candidate_input_root))
    return state


async def _restore_legacy(context: MissionContext, migration: dict[str, Any]) -> MissionState:
    """Revalidate legacy evidence while preserving irreversible submission history."""
    if migration.get("kind") != "legacy-v1":
        raise ValueError("Unsupported legacy migration kind")
    legacy = migration.get("legacyState")
    if not isinstance(legacy, dict):
        raise ValueError("Legacy migration has no mission state")
    if str(legacy.get("mission_id")) != str(context.job.mission_id):
        raise ValueError("Legacy migration belongs to another mission")
    criteria = MissionCriteria.model_validate(legacy.get("criteria", {}))
    competition_id = legacy.get("competition_id")
    if not isinstance(competition_id, str):
        raise ValueError("Legacy mission has no selected competition")
    competition = await context.adapter.get_competition(competition_id)
    state = MissionState(
        mission_id=context.job.mission_id,
        competition=competition,
        criteria=criteria,
        phases_completed=["discovery"],
    )
    findings = legacy.get("research_findings")
    if isinstance(findings, dict) and findings.get("strategy_recommendations"):
        state.research = ResearchReport(
            summary="Imported research recommendations; measurements are revalidated "
            "independently.",
            recommendations=tuple(findings["strategy_recommendations"]),
        )
    code = legacy.get("prototype_code")
    if isinstance(code, str) and code:
        if hashlib.sha256(code.encode()).hexdigest() != migration.get("prototypeCodeSha256"):
            raise ValueError("Legacy candidate digest does not match the imported source")
        state.legacy_program_code = code
    guard = migration.get("submissionGuard", {})
    receipt = legacy.get("final_submission_id")
    receipt_ids = guard.get("submissionIds", []) if isinstance(guard, dict) else []
    if isinstance(receipt, str) and receipt and receipt not in receipt_ids:
        receipt_ids.append(receipt)
    state.historical_submission_ids = tuple(str(receipt_id) for receipt_id in receipt_ids)
    if isinstance(guard, dict) and (guard.get("ambiguous") or guard.get("status") == "ambiguous"):
        state.submission_state = "uncertain"
        state.submission_reconciliation_required = True
    elif receipt_ids:
        for receipt_id in receipt_ids:
            observed = await context.adapter.get_submission_status(competition_id, str(receipt_id))
            if observed.status != "complete":
                state.submission_state = "uncertain"
                break
            state.submission = observed
            state.submission_state = "complete"
    elif legacy.get("current_phase") == "submission" or "submission" in legacy.get(
        "phases_completed", []
    ):
        state.submission_state = "uncertain"
    await context.checkpoint(state)
    return state


async def _report_tool_result(
    emitter: EventEmitter,
    returned: ToolReturnPart | RetryPromptPart,
    started: dict[str, tuple[str, float]],
) -> None:
    """Report one finished tool call whose start was reported, with its own duration."""
    reported = started.pop(returned.tool_call_id, None)
    if reported is None:
        return
    task_id, began = reported
    if isinstance(returned, RetryPromptPart):
        await emitter.emit_tool_error(
            task_id, returned.tool_call_id, _bounded(returned.model_response())
        )
        return
    await emitter.emit_tool_result(
        task_id,
        returned.tool_call_id,
        summarize_tool_result(returned.content),
        int((time.monotonic() - began) * 1000),
    )


def _tool_arguments(part: ToolCallPart) -> dict[str, JsonValue]:
    try:
        arguments = part.args_as_dict()
    except ValueError:
        # Malformed arguments are reported to the model by the run itself.
        return {}
    return {
        name: _bounded(value) if isinstance(value, str) else value
        for name, value in arguments.items()
        if isinstance(value, str | int | float | bool)
    }


def _bounded(text: str) -> str:
    if len(text) <= _EVENT_TEXT_LIMIT:
        return text
    return text[:_EVENT_TEXT_LIMIT].rstrip() + "..."


def _rebase(value: Any, previous: str, current: str) -> Any:
    if isinstance(value, str) and previous and value.startswith(previous + "/"):
        return current + value[len(previous) :]
    if isinstance(value, dict):
        return {key: _rebase(item, previous, current) for key, item in value.items()}
    if isinstance(value, list):
        return [_rebase(item, previous, current) for item in value]
    return value


def _competition(state: MissionState) -> Competition:
    if state.competition is None:
        raise ValueError("Mission has no validated competition")
    return state.competition


def _dataset(state: MissionState) -> tuple[DatasetManifest, PreparedSplitSet]:
    if state.manifest is None or state.splits is None:
        raise ValueError("Mission has no discovered dataset and trusted splits")
    return state.manifest, state.splits


def _feature_description(split: PreparedSplit) -> str | None:
    """Describe the features of a split's training table, or nothing when it has none."""
    manifest = split.manifest
    training = read_table(
        Path(split.candidate_input_root) / manifest.train.path, text_columns=manifest.id_columns
    )
    return describe_features(profile_training_data(training), manifest.feature_columns) or None


def _order_hints(splits: PreparedSplitSet) -> tuple[str, ...]:
    """State how the trusted splits were drawn, when they were not drawn row by row."""
    if splits.grouped_by is not None:
        return (
            f"No row to predict shares a value of {splits.grouped_by!r} with a training row, "
            "and the validation rows are whole groups of it held out of training. A candidate "
            "is scored on groups it was not fitted on, so a feature that identifies a group, "
            f"or a statistic of the target for each value of {splits.grouped_by!r}, does not "
            "carry over; keep what describes a group it has not seen.",
        )
    if splits.ordered_by is None:
        return ()
    return (
        f"Every row to predict comes after every training row in {splits.ordered_by!r}, and "
        "the validation rows are the latest training rows. A candidate is scored on rows "
        "later than any it was fitted on, so keep only what still holds for later rows.",
    )


def _evolution_guidance(state: MissionState) -> tuple[str, ...]:
    """Lead with hints measured on training rows, then model-authored research."""
    research = state.research.recommendations if state.research else ()
    return tuple(dict.fromkeys((*state.training_hints, *research)))


def _metric(competition: Competition) -> MetricId:
    return MetricId(competition.metric.value)


def _better(candidate: EvaluationResult, baseline: EvaluationResult) -> bool:
    return (
        candidate.score > baseline.score
        if candidate.direction is MetricDirection.MAXIMIZE
        else candidate.score < baseline.score
    )


def _archive_paths(destination: Path, root: Path, names: tuple[str, ...]) -> None:
    with tarfile.open(destination, "w:gz") as archive:
        for name in names:
            path = root / name
            if path.exists():
                archive.add(path, arcname=name, recursive=True)
    destination.chmod(0o600)


def _extract_checkpoint(archive: Path, destination: Path) -> None:
    """Unpack a digest-verified checkpoint archive, refusing whatever leaves the destination.

    A trusted split links its images to the competition's own files, and the
    archive stores each linked file once. Links between its members are
    restored; a link or path that points outside the destination is refused.
    """
    with tarfile.open(archive) as bundle:
        bundle.extractall(destination, filter="data")
    archive.unlink()


def _extract_archives(root: Path) -> None:
    """Expand downloaded archives in place, tolerating files that are already present.

    Args:
        root: Private dataset directory holding the downloaded archives.

    Raises:
        ValueError: An entry escapes the directory, is a link or a device, exceeds
            the size limit, or conflicts with a different file of the same name,
            or a tar archive cannot be read.

    Zip archives and tar archives, bare or compressed with gzip, bzip2, or xz,
    are expanded. Kaggle often ships a table both bare and zipped, and separate
    archives can repeat a shared file. An entry that holds the same bytes as the
    existing file is skipped; a differing one is ambiguous and fails. Archiver
    metadata entries are ignored.

    An archive is removed once every entry of it is in place, so the dataset is
    stored, checkpointed, and mounted once instead of twice. An archive found
    inside another is expanded in turn, to a fixed depth and under the same
    total size limit.
    """
    total = 0
    resolved_root = root.resolve()
    for _ in range(_ARCHIVE_DEPTH):
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if path.suffix.lower() == ".zip":
                total = _extract_archive(path, root, resolved_root, total)
            elif path.name.lower().endswith(_TAR_SUFFIXES):
                total = _extract_tar(path, root, resolved_root, total)
            else:
                continue
            path.unlink()


def _extract_tar(path: Path, root: Path, resolved_root: Path, total: int) -> int:
    """Expand one tar archive beneath ``root`` and return the bytes expanded so far.

    Only directories and regular files are accepted. A link or a device is
    refused, as is an entry that would land outside ``root``. Entries are
    written without the owner, mode, or times the archive records.
    """
    try:
        with tarfile.open(path) as archive:
            for item in archive:
                parts = Path(item.name).parts
                if "__MACOSX" in parts or parts[-1:] == (".DS_Store",):
                    continue
                destination = (root / item.name).resolve()
                if not destination.is_relative_to(resolved_root) or not (
                    item.isdir() or item.isreg()
                ):
                    raise ValueError("Dataset archive contains an unsafe path")
                total += item.size
                if total > _EXTRACTION_LIMIT_BYTES:
                    raise ValueError("Expanded dataset exceeds the configured extraction limit")
                if item.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                source = archive.extractfile(item)
                if source is None:
                    raise ValueError("Dataset archive contains an unsafe path")
                if destination.exists():
                    if _holds_bytes(destination, source, item.size):
                        continue
                    raise ValueError(
                        f"Dataset archive {path.name} conflicts with existing file {item.name}"
                    )
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as output:
                    shutil.copyfileobj(source, output)
    except tarfile.TarError as exc:
        raise ValueError(f"Dataset archive {path.name} cannot be read: {exc}") from exc
    return total


def _holds_bytes(path: Path, source: IO[bytes], size: int) -> bool:
    """Report whether a file already holds the bytes a tar entry would write."""
    if not path.is_file() or path.is_symlink() or path.stat().st_size != size:
        return False
    with path.open("rb") as handle:
        while chunk := source.read(1024 * 1024):
            if handle.read(len(chunk)) != chunk:
                return False
    return True


def _extract_archive(path: Path, root: Path, resolved_root: Path, total: int) -> int:
    """Expand one zip archive beneath ``root`` and return the bytes expanded so far."""
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            parts = Path(item.filename).parts
            if "__MACOSX" in parts or parts[-1:] == (".DS_Store",):
                continue
            destination = (root / item.filename).resolve()
            if not destination.is_relative_to(resolved_root) or stat.S_ISLNK(
                item.external_attr >> 16
            ):
                raise ValueError("Dataset archive contains an unsafe path")
            total += item.file_size
            if total > _EXTRACTION_LIMIT_BYTES:
                raise ValueError("Expanded dataset exceeds the configured extraction limit")
            if item.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            if destination.exists():
                if _matches_entry(destination, item):
                    continue
                raise ValueError(
                    f"Dataset archive {path.name} conflicts with existing file {item.filename}"
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output)
    return total


def _matches_entry(path: Path, item: zipfile.ZipInfo) -> bool:
    """Report whether a file already holds the bytes an archive entry would write."""
    if not path.is_file() or path.is_symlink() or path.stat().st_size != item.file_size:
        return False
    checksum = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            checksum = zlib.crc32(chunk, checksum)
    return checksum == item.CRC
