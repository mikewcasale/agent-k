"""OpenEvolve orchestration and independent sandbox scoring.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import ast
import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Final

from openevolve.evaluation_result import EvaluationResult as NativeEvaluationResult
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .datasets import DataModality
from .evaluator import (
    CandidateEngine,
    CandidateResult,
    CandidateSpec,
    EvaluationRequest,
    EvaluationResult,
    PreparedSplit,
    evaluate_candidate,
)
from .metrics import MetricDirection
from .sandbox import SandboxLimits, SandboxRequest, run_candidate_sandbox_sync

__all__ = (
    "EvolutionContext",
    "EvolutionOutcome",
    "EvolutionSettings",
    "build_system_message",
    "checkpoint_scores",
    "evaluate",
    "evaluate_program",
    "evaluate_with_feedback",
    "evaluate_stage1",
    "evaluate_stage2",
    "hyperparameter_contract",
    "program_fingerprint",
    "revalidation_affordable",
    "run_evolution",
    "search_budget",
    "search_fitness",
    "search_shape",
    "training_feedback",
    "validate_model_specs",
    "verification_order",
    "write_seed_program",
)

_CONTEXT_ENVIRONMENT = "AGENT_K_EVOLUTION_CONTEXT"
_GUIDANCE_ITEMS: Final[int] = 12
_GUIDANCE_CHARACTERS: Final[int] = 600
_FEEDBACK_CHARACTERS: Final[int] = 4000
_MAX_ISLANDS: Final[int] = 5
_ITERATIONS_PER_ISLAND: Final[int] = 20
_MIN_MIGRATION_INTERVAL: Final[int] = 3
_REQUEST_RETRIES: Final[int] = 2
_VERIFICATION_ATTEMPTS: Final[int] = 3
_PHASE_RESERVE_FRACTION: Final[float] = 0.25
_CHECKPOINT_RESERVE_SECONDS: Final[float] = 120.0
_PARTIAL_FITNESS: Final[float] = 0.05
"""Fitness of a program that parses and has not been run; every scored one ranks above it."""

_ZERO_FITNESS: Final[float] = 0.3
"""Fitness of a scored candidate whose maximized metric is zero."""

_REUSED_NOTICE: Final[str] = (
    "This program differs from an earlier candidate only in comments or formatting, so that "
    "candidate's score was reused and nothing was run. Change what the program computes."
)


class EvolutionSettings(BaseModel):
    """A single source of truth for the native OpenEvolve search."""

    model_config = ConfigDict(frozen=True)
    iterations: int = Field(default=20, ge=1, le=200)
    minimum_iterations: int = Field(default=1, ge=1, le=200)
    minimum_improvements: int = Field(default=0, ge=0)
    model_specs: tuple[str, ...]
    parallel_evaluations: int = Field(default=1, ge=1, le=16)
    evaluation_timeout_seconds: int = Field(default=1200, ge=1)
    request_timeout_seconds: int = Field(default=180, ge=5, le=3600)
    """Deadline for one mutation request, shared with the mission's agents."""
    max_output_tokens: int = Field(default=8192, ge=512, le=65_536)
    """Completion budget for one mutation, including any reasoning tokens."""
    guidance: tuple[str, ...] = ()
    """Advisory research recommendations; never treated as measured evidence."""
    search_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    """Wall-clock budget for the native search; unbounded when unset."""
    baseline_feedback: str | None = None
    """Training evidence the baseline candidate reported; advisory and unverified."""
    feature_description: str | None = None
    """Names, types, and aggregates of the feature columns, measured on training rows."""
    phase_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    """Hard deadline of the phase running the search, which revalidation must also fit."""


class EvolutionContext(BaseModel):
    """Host-only evaluator configuration; this file is never mounted in a candidate."""

    model_config = ConfigDict(frozen=True)
    split: PreparedSplit
    spec: CandidateSpec
    image: str
    workdir: str
    limits: SandboxLimits = Field(default_factory=SandboxLimits)
    gpu_devices: tuple[str, ...] = ()
    baseline_score: float | None = Field(default=None, allow_inf_nan=False)
    """Trusted baseline score that anchors search fitness for minimized metrics."""


class EvolutionOutcome(BaseModel):
    """A fully evaluated candidate with native-search provenance."""

    model_config = ConfigDict(frozen=True)
    program_path: str
    validation: EvaluationResult
    iterations: int = Field(ge=0)
    improvements: int = Field(ge=0)
    checkpoint_path: str | None = None
    selected_baseline: bool
    stopped_early: bool = False
    """Whether the search ended at its time budget before its iteration budget."""


class _ProgramMetrics(BaseModel):
    """Metrics this module's evaluator records for one program in a native checkpoint."""

    model_config = ConfigDict(extra="ignore", frozen=True)
    combined_score: float = Field(allow_inf_nan=False)
    valid: float = 0.0
    full_evaluation: float = 0.0


class _ScoredEvaluation(BaseModel):
    """A fully scored evaluation, kept so an equivalent program is not run again."""

    model_config = ConfigDict(frozen=True)
    metrics: dict[str, float]
    artifacts: dict[str, str]


class _ProgramRecord(BaseModel):
    """The part of an OpenEvolve program file that progress reporting reads."""

    model_config = ConfigDict(extra="ignore", frozen=True)
    metrics: _ProgramMetrics


def write_seed_program(path: Path) -> None:
    """Write the executable baseline that OpenEvolve may mutate inside isolation.

    Args:
        path: Destination for the seed program.

    The evolvable block exposes hyperparameters and a feature-engineering function
    that starts as the identity, so the unmodified seed scores as the plain
    baseline. The dispatcher passes the function only to engines that accept it,
    which keeps the seed runnable on a sandbox image built before the hook existed.
    """
    path.write_text(
        '''"""Train a candidate and write prediction evidence in the isolated container."""
import importlib
import inspect
import json
from pathlib import Path
from agent_k.evaluator import CandidateSpec


def run(spec, features):
    """Run the configured engine, passing feature engineering where it is supported."""
    modality = spec.problem_type.modality.value
    run_candidate = importlib.import_module(f"agent_k.{modality}").run_candidate
    options = {}
    if "features" in inspect.signature(run_candidate).parameters:
        options["features"] = features
    return run_candidate(spec, Path("/run/input"), Path("/run/output"), **options)


# EVOLVE-BLOCK-START
# Tune feature engineering, model parameters, and true LightGBM gradient/Hessian losses.
# Never use validation labels or emit a claimed metric as a substitute for predictions.
def engineer_features(train, predict, targets):
    """Return (train, predict) feature frames for LightGBM candidates.

    Keep every row in order and give both frames identical columns. `targets` holds
    training labels only; fit every statistic on training rows.
    """
    return train, predict


def main():
    spec = CandidateSpec.model_validate_json(Path("/run/input/spec.json").read_text())
    parameters = dict(spec.hyperparameters)
    spec = CandidateSpec.model_validate_json(
        json.dumps({**spec.model_dump(mode="json"), "hyperparameters": parameters})
    )
    result = run(spec, engineer_features)
    Path("/run/output/result.json").write_text(result.model_dump_json())
# EVOLVE-BLOCK-END

if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )


def build_system_message(
    spec: CandidateSpec,
    baseline: EvaluationResult,
    settings: EvolutionSettings,
    *,
    limits: SandboxLimits | None = None,
) -> str:
    """Compose the mutation prompt from the candidate contract and advisory research.

    Args:
        spec: Validation candidate contract whose engine and problem stay fixed.
        baseline: Trusted validation score the search must beat.
        settings: Search settings carrying bounded research guidance.
        limits: Resources one candidate container receives, stated as a budget.

    Returns:
        Instructions naming the measured objective, the resource budget, the
        accepted hyperparameters, the feature columns, and research
        recommendations labeled as unverified.
    """
    direction = "higher" if baseline.direction is MetricDirection.MAXIMIZE else "lower"
    sections = [
        "Improve the supplied ML training program using validation feedback. "
        f"Keep the configured {spec.engine.value} engine and "
        f"{spec.problem_type.value} problem type fixed. "
        "Use LightGBM for tree models; evolve actual custom loss gradients and Hessians. "
        "Preserve the prediction/result artifact contract. No network or hidden labels exist "
        "in the sandbox. Only fully scored predictions are valid. For enabled Kumo candidates "
        "keep pretrained weights fixed; vary context, estimators, preprocessing, and blending.",
        f"Objective: the trusted validation metric is {spec.metric_id.value}; {direction} is "
        f"better. The baseline scores {baseline.score:.6g} on {baseline.row_count} validation "
        "rows and is reported back as metric_value. Training data has "
        f"{spec.train_row_count} rows and {len(spec.feature_columns)} feature columns.",
        "Contract: set values in the `parameters` dictionary before the spec is rebuilt; "
        "names outside the accepted set fail validation and score as invalid. "
        + hyperparameter_contract(spec.engine, spec.problem_type.modality),
    ]
    if spec.class_labels and len(spec.target_columns) > 1:
        sections.insert(
            2,
            f"Targets: the {len(spec.target_columns)} targets each hold the classes "
            f"{' and '.join(spec.class_labels)}. One model is fitted for each under the same "
            f"settings, and {spec.metric_id.value} is computed for each target's probability "
            "column and averaged. In engineer_features, `targets` has one column for each.",
        )
    if settings.feature_description:
        sections.append(
            "Feature columns passed to engineer_features, with the pandas dtype, distinct "
            "count, and missing share of each on training rows; the prediction frame has "
            "the same columns: " + settings.feature_description
        )
    if spec.hyperparameters:
        sections.append(
            "The spec already sets these hyperparameters, which the baseline score reflects "
            "and the program may override: "
            + json.dumps(spec.hyperparameters, separators=(",", ":"), sort_keys=True)[
                :_FEEDBACK_CHARACTERS
            ]
        )
    if settings.baseline_feedback:
        sections.append("Baseline training evidence. " + settings.baseline_feedback)
    if limits is not None:
        sections.insert(
            2,
            f"Budget: one evaluation must finish within {limits.wall_seconds:g} seconds on "
            f"{limits.cpus:g} CPU with {limits.memory_bytes / 1024**3:.3g} GiB of memory; a "
            "candidate that exceeds either limit scores as invalid. Each scored candidate "
            "reports its running time and training diagnostics, so spend spare time on "
            "folds, seeds, or trees only while it fits.",
        )
    guidance = [
        " ".join(item.split())[:_GUIDANCE_CHARACTERS]
        for item in settings.guidance[:_GUIDANCE_ITEMS]
        if item.strip()
    ]
    if guidance:
        sections.append(
            "Unverified research suggestions to test, never to assume: "
            + " ".join(f"({index}) {item}" for index, item in enumerate(guidance, start=1))
        )
    return "\n\n".join(sections)


def evaluate_program(program_path: Path, context: EvolutionContext) -> EvaluationResult:
    """Run untrusted code in Docker, then score its predictions with hidden labels.

    Args:
        program_path: Candidate Python file mounted read-only into the container.
        context: Trusted split, prediction contract, immutable image, and runtime limits.

    Returns:
        A host-computed score after identity, checksum, schema, and row validation.

    Raises:
        ValueError: Candidate execution fails or its output violates the contract.
        OSError: Required candidate inputs or result artifacts cannot be read.

    Hidden labels remain on the host. Candidate stdout and claimed scores never
    determine the returned fitness.
    """
    return _execute_program(program_path, context)[1]


def evaluate_with_feedback(
    program_path: Path, context: EvolutionContext
) -> tuple[EvaluationResult, str]:
    """Score a candidate as ``evaluate_program`` does and describe how it trained.

    Args:
        program_path: Candidate Python file mounted read-only into the container.
        context: Trusted split, prediction contract, immutable image, and runtime limits.

    Returns:
        The host-computed score and the candidate's own training feedback, which
        seeds the search with evidence about the baseline it starts from.

    Raises:
        ValueError: Candidate execution fails or its output violates the contract.
        OSError: Required candidate inputs or result artifacts cannot be read.
    """
    candidate, result = _execute_program(program_path, context)
    return result, training_feedback(candidate, context.limits)


def training_feedback(result: CandidateResult, limits: SandboxLimits) -> str:
    """Describe how a scored candidate trained, for the next mutation prompt.

    Args:
        result: Result metadata the candidate wrote inside its container.
        limits: Resources the candidate's container was given.

    Returns:
        The running time against the evaluation limit, then as many diagnostics
        as fit a fixed character budget, labeled as reported by the candidate.

    The text is advisory. It comes from candidate code, so it never contributes
    to fitness, which is computed on the host from the predictions alone.
    """
    share = result.duration_seconds / limits.wall_seconds
    lines = [
        f"Ran {result.duration_seconds:.1f} of {limits.wall_seconds:g} seconds allowed "
        f"({share:.0%}) on {limits.cpus:g} CPU. Reported by the candidate, not verified:"
    ]
    used = len(lines[0])
    omitted = 0
    for name, value in result.diagnostics.items():
        line = f"{name}: {json.dumps(value, separators=(',', ':'))}"
        if used + len(line) > _FEEDBACK_CHARACTERS:
            omitted += 1
            continue
        lines.append(line)
        used += len(line)
    if omitted:
        lines.append(f"{omitted} longer diagnostics omitted")
    return "\n".join(lines)


def evaluate_stage1(program_path: str) -> dict[str, float]:
    """Give syntactically valid code partial fidelity, always below complete results."""
    try:
        code = Path(program_path).read_text(encoding="utf-8")
        if len(code) > 100_000:
            raise ValueError("Candidate exceeds code size limit")
        ast.parse(code)
    except (OSError, SyntaxError, ValueError):
        return {"combined_score": -1.0, "valid": 0.0, "full_evaluation": 0.0}
    return {"combined_score": _PARTIAL_FITNESS, "valid": 0.0, "full_evaluation": 0.0}


def evaluate_stage2(program_path: str) -> NativeEvaluationResult:
    """Perform full validation scoring after the cheap syntax gate."""
    return evaluate(program_path)


def evaluate(program_path: str) -> NativeEvaluationResult:
    """OpenEvolve evaluator entry point loaded in the isolated mission's process pool.

    Args:
        program_path: Candidate Python file written by the native search.

    Returns:
        The trusted score and training feedback, or an invalid result that ranks
        below every scored candidate when the run fails.

    A mutation that changes only comments or formatting computes what an earlier
    candidate computed. Training is seeded, so its recorded score is returned
    without another sandbox run, with a note telling the mutation model why.
    Only scored evaluations are recorded: a failure may be a timeout or an
    engine fault, so a failed program runs again if it is proposed again.
    """
    try:
        context = EvolutionContext.model_validate_json(
            Path(os.environ[_CONTEXT_ENVIRONMENT]).read_bytes(),
        )
        code = Path(program_path).read_text(encoding="utf-8")
        record = Path(context.workdir) / "scored" / f"{program_fingerprint(code, context)}.json"
        scored = _recall_evaluation(record)
        if scored is not None:
            return NativeEvaluationResult(
                metrics=dict(scored.metrics),
                artifacts={**scored.artifacts, "reused": _REUSED_NOTICE},
            )
        candidate, result = _execute_program(Path(program_path), context)
        scored = _ScoredEvaluation(
            metrics={
                "combined_score": search_fitness(
                    result.score, result.direction, baseline=context.baseline_score
                ),
                "metric_value": result.score,
                "valid": 1.0,
                "full_evaluation": 1.0,
                "rows": float(result.row_count),
            },
            artifacts={
                "validation": result.model_dump_json(),
                "training": training_feedback(candidate, context.limits),
            },
        )
        _remember_evaluation(record, scored)
        return NativeEvaluationResult(
            metrics=dict(scored.metrics), artifacts=dict(scored.artifacts)
        )
    except Exception as exc:
        # Invalid, incomplete, timed-out, and failed runs cannot outrank a full result.
        return NativeEvaluationResult(
            metrics={"combined_score": -1.0, "valid": 0.0, "full_evaluation": 0.0},
            artifacts={"error": f"{type(exc).__name__}: {str(exc)[:4000]}"},
        )


async def run_evolution(
    *,
    initial_program: Path,
    baseline: EvaluationResult,
    context: EvolutionContext,
    settings: EvolutionSettings,
    checkpoint_callback: Callable[[Path, int], Awaitable[None]],
    checkpoint_path: Path | None = None,
) -> EvolutionOutcome:
    """Run the sole native evolution loop and independently revalidate its winner.

    Args:
        initial_program: Existing seed program executed only inside the sandbox.
        baseline: Trusted validation score for the seed program.
        context: Host-only evaluation inputs, hidden-label paths, and sandbox limits.
        settings: Search budget, model specifications, and evaluation concurrency.
        checkpoint_callback: Persist each native checkpoint before reporting progress.
        checkpoint_path: Optional verified native checkpoint from a previous attempt.

    Returns:
        The independently validated winner, or the measured baseline when search fails
        to produce an eligible improvement, with iteration and checkpoint provenance.

    Raises:
        ValueError: No evolution model is configured or a contract is invalid.
        Exception: Native search, sandbox execution, or durable checkpointing fails.

    A search that reaches ``settings.search_seconds`` is asked to shut down, waits
    for evaluations already running, and is scored on the candidates it measured.
    The best few candidates are revalidated in order, so one that fails to
    reproduce yields to the next instead of discarding the whole search. The
    first is always revalidated; a later one only while a whole evaluation still
    fits before ``settings.phase_seconds``, because the phase deadline would
    otherwise end the mission attempt with the search unselected.
    """
    from openevolve import OpenEvolve
    from openevolve.config import Config

    started = time.monotonic()
    validate_model_specs(settings.model_specs)
    context = context.model_copy(update={"baseline_score": baseline.score})
    output = Path(context.workdir) / "native"
    output.mkdir(parents=True, exist_ok=True)
    context_path = Path(context.workdir) / "context.json"
    context_path.write_text(context.model_dump_json(), encoding="utf-8")
    context_path.chmod(0o600)
    evaluator_file = Path(context.workdir) / "evaluate.py"
    evaluator_file.write_text(
        "from agent_k.evolution import evaluate, evaluate_stage1, evaluate_stage2\n",
        encoding="utf-8",
    )
    os.environ[_CONTEXT_ENVIRONMENT] = str(context_path)
    config = Config()
    config.max_iterations = settings.iterations
    config.checkpoint_interval = 1
    config.language = "python"
    config.max_code_length = 100_000
    config.evaluator.cascade_evaluation = True
    config.evaluator.cascade_thresholds = [0.01]
    config.evaluator.timeout = settings.evaluation_timeout_seconds + 60
    config.evaluator.max_retries = 0
    config.evaluator.parallel_evaluations = settings.parallel_evaluations
    config.database.num_islands, config.database.migration_interval = search_shape(
        settings.iterations
    )
    config.llm.models = [_model_config(spec, settings) for spec in settings.model_specs]
    config.prompt.system_message = build_system_message(
        context.spec, baseline, settings, limits=context.limits
    )
    evolver = OpenEvolve(
        initial_program_path=str(initial_program),
        evaluation_file=str(evaluator_file),
        config=config,
        output_dir=str(output),
    )
    observed: set[Path] = set()

    async def publish_checkpoints() -> None:
        while True:
            await _publish_new_checkpoints(output, observed, checkpoint_callback)
            await asyncio.sleep(0.5)

    publisher = asyncio.create_task(publish_checkpoints())
    native_task: asyncio.Task[Any] | None = None
    stopped_early = False
    try:
        resumed_iteration = 0
        if checkpoint_path:
            evolver.database.load(str(checkpoint_path))
            resumed_iteration = int(evolver.database.last_iteration)
        remaining = max(0, settings.iterations - resumed_iteration)
        if remaining:
            native_task = asyncio.create_task(
                evolver.run(
                    iterations=remaining,
                    checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
                )
            )
            done, _ = await asyncio.wait(
                {native_task, publisher},
                timeout=settings.search_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                stopped_early = True
                controller = evolver.parallel_controller
                if controller is None:
                    native_task.cancel()
                else:
                    # Stops submitting mutations and lets running evaluations finish.
                    controller.request_shutdown()
                done, _ = await asyncio.wait(
                    {native_task, publisher}, return_when=asyncio.FIRST_COMPLETED
                )
            if publisher in done:
                await publisher
            if not native_task.cancelled():
                await native_task
    finally:
        if native_task is not None and not native_task.done():
            native_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await native_task
        publisher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await publisher
        await _publish_new_checkpoints(output, observed, checkpoint_callback)
    programs = list(evolver.database.programs.values())
    full = [
        program
        for program in programs
        if program.metrics.get("valid") == 1.0 and program.metrics.get("full_evaluation") == 1.0
    ]
    completed = max((_checkpoint_iteration(path) for path in observed), default=0)
    baseline_quality = _quality(baseline.score, baseline.direction)
    improvements = 0
    best_quality = baseline_quality
    for program in sorted(full, key=lambda item: item.iteration_found):
        quality = _quality(float(program.metrics["metric_value"]), baseline.direction)
        if quality > best_quality:
            improvements += 1
            best_quality = quality
    scored = [(str(program.code), float(program.metrics["metric_value"])) for program in full]
    selected, selected_result = initial_program, baseline
    verified = await _revalidate(scored, baseline, context, settings, started)
    if verified is not None:
        selected, selected_result = verified
    checkpoints = sorted(observed, key=_checkpoint_iteration)
    return EvolutionOutcome(
        program_path=str(selected),
        validation=selected_result,
        iterations=completed,
        improvements=improvements,
        checkpoint_path=str(checkpoints[-1]) if checkpoints else None,
        selected_baseline=selected == initial_program,
        stopped_early=stopped_early,
    )


def checkpoint_scores(checkpoint: Path) -> list[float]:
    """Read the search fitness of every fully evaluated program in a native checkpoint.

    Args:
        checkpoint: Checkpoint directory OpenEvolve has finished writing.

    Returns:
        One fitness per program whose predictions were scored, in file-name order.
        Programs that failed, stopped at the syntax gate, or whose files cannot
        be validated are omitted, so a damaged file narrows a progress report
        instead of ending the search.
    """
    scores: list[float] = []
    for path in sorted(checkpoint.glob("programs/*.json")):
        try:
            metrics = _ProgramRecord.model_validate_json(path.read_bytes()).metrics
        except (OSError, ValidationError):
            continue
        if metrics.valid == 1.0 and metrics.full_evaluation == 1.0:
            scores.append(metrics.combined_score)
    return scores


def program_fingerprint(code: str, context: EvolutionContext) -> str:
    """Identify a candidate by the statements it executes and the evaluation it runs under.

    Args:
        code: Candidate program source.
        context: Split, contract, image, and limits the candidate is evaluated with.

    Returns:
        A digest that two programs share exactly when they parse to the same
        syntax tree, which ignores comments and formatting, under the same context.

    Raises:
        SyntaxError: The source does not parse.
    """
    tree = ast.dump(ast.parse(code))
    return hashlib.sha256(f"{tree}\n{context.model_dump_json()}".encode()).hexdigest()


def search_budget(phase_seconds: float, evaluation_seconds: float) -> float:
    """Reserve the end of a phase for evaluations in flight and for revalidation.

    Args:
        phase_seconds: Hard deadline for the whole evolution phase.
        evaluation_seconds: Longest a single candidate evaluation may run.

    Returns:
        Seconds the native search may spend before it is asked to stop.

    The reserve covers one running evaluation, one revalidation, and the final
    checkpoint, capped at a quarter of the phase so a long evaluation limit
    cannot consume the search. The phase deadline remains the hard backstop.
    """
    reserve = min(
        2 * evaluation_seconds + _CHECKPOINT_RESERVE_SECONDS,
        _PHASE_RESERVE_FRACTION * phase_seconds,
    )
    return phase_seconds - reserve


def revalidation_affordable(
    attempt: int,
    *,
    remaining_seconds: float | None,
    evaluation_seconds: float,
) -> bool:
    """Decide whether one more candidate can be revalidated before the phase deadline.

    Args:
        attempt: Zero-based position of the candidate among those to revalidate.
        remaining_seconds: Time left before the phase deadline; unbounded when unset.
        evaluation_seconds: Longest a single candidate evaluation may run.

    Returns:
        True for the first candidate, which the search budget reserves time for,
        and for a later one only when a whole evaluation and the final checkpoint
        still fit.
    """
    if attempt == 0 or remaining_seconds is None:
        return True
    return remaining_seconds >= evaluation_seconds + _CHECKPOINT_RESERVE_SECONDS


def verification_order(
    scored: Sequence[tuple[str, float]],
    baseline: EvaluationResult,
    *,
    limit: int = _VERIFICATION_ATTEMPTS,
) -> list[str]:
    """Choose the candidate programs worth revalidating, best first.

    Args:
        scored: Program source and trusted search-time metric for each fully
            evaluated candidate.
        baseline: Trusted baseline the selection must beat.
        limit: Largest number of distinct programs to revalidate.

    Returns:
        Distinct program sources that beat the baseline during search, ordered
        from best to worst metric. Candidates at or below the baseline are
        omitted, because revalidating them cannot change the selection. Programs
        that differ only in comments or formatting count once.
    """
    threshold = _quality(baseline.score, baseline.direction)
    ranked = sorted(
        (item for item in scored if _quality(item[1], baseline.direction) > threshold),
        key=lambda item: _quality(item[1], baseline.direction),
        reverse=True,
    )
    distinct: dict[str, str] = {}
    for code, _ in ranked:
        distinct.setdefault(_statements(code), code)
    return list(distinct.values())[:limit]


def search_fitness(
    score: float,
    direction: MetricDirection,
    *,
    baseline: float | None = None,
) -> float:
    """Map a trusted metric value onto the bounded fitness OpenEvolve ranks by.

    Args:
        score: Host-computed validation metric for one fully evaluated candidate.
        direction: Whether larger or smaller metric values are better.
        baseline: Trusted baseline score for the same metric and split, when known.

    Returns:
        A value above every invalid or partial evaluation and at most 1.0 that
        increases strictly as the metric improves: in ``[0.3, 1.0]`` for a
        metric value of zero or more, and between 0.05 and 0.3 for one below zero.

    Minimized metrics are unbounded, so their fitness is measured relative to the
    baseline: the baseline maps to 0.65 and a 1% improvement moves fitness by the
    same amount whether the metric is a 0.4 log loss or a 30,000 RMSE. Without a
    positive baseline the scale falls back to ``1 / (1 + score)``.

    R2, MCC, and quadratic weighted kappa are maximized and fall below zero for
    a candidate worse than a constant or chance prediction. Such a value maps to
    ``0.05 + 0.25 / (1 - score)``, which meets 0.3 at zero and still orders two
    candidates that are both below it.
    """
    if direction is MetricDirection.MAXIMIZE:
        if score < 0.0:
            return _PARTIAL_FITNESS + (_ZERO_FITNESS - _PARTIAL_FITNESS) / (1.0 - score)
        quality = score
    elif baseline is not None and baseline > 0:
        quality = baseline / (baseline + max(score, 0.0))
    else:
        quality = 1 / (1 + max(score, 0.0))
    return _ZERO_FITNESS + (1.0 - _ZERO_FITNESS) * max(0.0, min(1.0, quality))


def search_shape(iterations: int) -> tuple[int, int]:
    """Size the island population to the iteration budget.

    Args:
        iterations: Total mutations the native search may evaluate.

    Returns:
        The island count and the number of island generations between migrations.

    OpenEvolve defaults to five islands that exchange programs every fifty
    generations. A mission budget is far smaller, so those defaults split it into
    isolated searches that never share an improvement. One island is used per
    twenty iterations, up to five, and each migrates about three times.
    """
    islands = max(1, min(_MAX_ISLANDS, iterations // _ITERATIONS_PER_ISLAND))
    return islands, max(_MIN_MIGRATION_INTERVAL, iterations // islands // 3)


def validate_model_specs(specs: Sequence[str]) -> None:
    """Reject evolution models that cannot be reached before a mission spends its budget.

    Args:
        specs: Ordered model specifications for the native search.

    Raises:
        ValueError: No model is configured, a provider is unsupported, or a
            required provider credential is absent from the environment.
    """
    if not specs:
        raise ValueError("At least one evolution model must be configured")
    for spec in specs:
        try:
            _model_config(spec)
        except KeyError as exc:
            raise ValueError(
                f"Evolution model {spec!r} requires the {exc.args[0]} environment variable"
            ) from exc


def hyperparameter_contract(engine: CandidateEngine, modality: DataModality) -> str:
    """Describe what a candidate of one engine may set, for mutation and research prompts.

    Args:
        engine: Engine the candidate is configured with.
        modality: Input modality, which selects the engine module that owns the contract.

    Returns:
        The accepted hyperparameters and hooks; names outside them fail the candidate.
    """
    # Engine modules load their ML frameworks, so only the configured one is imported.
    if modality is DataModality.TABULAR:
        from .tabular import describe_hyperparameters as describe_tabular

        return describe_tabular(engine)
    if modality is DataModality.TEXT:
        from .text import describe_hyperparameters as describe_text

        return describe_text(engine)
    from .vision import describe_hyperparameters as describe_vision

    return describe_vision()


def _execute_program(
    program_path: Path, context: EvolutionContext
) -> tuple[CandidateResult, EvaluationResult]:
    """Run one candidate and return its own result metadata beside the trusted score.

    The run directory holds links to the split and the candidate's output. It is
    removed once the predictions are scored, or the run fails, so a long search
    keeps no artifacts beyond the programs and scores OpenEvolve records.
    """
    code_hash = hashlib.sha256(
        program_path.read_bytes() + context.spec.model_dump_json().encode(),
    ).hexdigest()
    run_root = Path(context.workdir) / "evaluations" / f"{code_hash[:16]}-{uuid.uuid4().hex}"
    input_root = run_root / "input"
    output_root = run_root / "output"
    run_root.mkdir(parents=True, mode=0o700)
    try:
        return _run_and_score(program_path, context, code_hash, input_root, output_root)
    finally:
        shutil.rmtree(run_root, ignore_errors=True)


def _run_and_score(
    program_path: Path,
    context: EvolutionContext,
    code_hash: str,
    input_root: Path,
    output_root: Path,
) -> tuple[CandidateResult, EvaluationResult]:
    shutil.copytree(context.split.candidate_input_root, input_root, copy_function=os.link)
    output_root.mkdir()
    spec = CandidateSpec.model_validate_json(
        json.dumps(
            {
                **context.spec.model_dump(mode="json"),
                "candidate_id": code_hash,
            }
        )
    )
    (input_root / "spec.json").write_text(spec.model_dump_json(), encoding="utf-8")
    outcome = run_candidate_sandbox_sync(
        SandboxRequest(
            image=context.image,
            input_root=input_root,
            output_root=output_root,
            candidate_program=program_path,
            limits=context.limits,
            gpu_devices=context.gpu_devices,
        ),
    )
    if (
        outcome.exit_code
        or outcome.timed_out
        or outcome.oom_killed
        or outcome.output_limit_exceeded
    ):
        raise ValueError(
            f"Candidate failed: exit={outcome.exit_code}, timeout={outcome.timed_out}, "
            f"oom={outcome.oom_killed}, output_limit={outcome.output_limit_exceeded}; "
            f"stderr={outcome.stderr[-4000:]}",
        )
    result_path = output_root / "result.json"
    if result_path.is_symlink() or result_path.stat().st_size > 1_000_000:
        raise ValueError("Invalid candidate result metadata")
    result = CandidateResult.model_validate_json(result_path.read_bytes())
    if result.candidate_id != spec.candidate_id:
        raise ValueError("Candidate result identity does not match the evaluated program")
    return result, evaluate_candidate(
        EvaluationRequest(
            candidate_result=result,
            metric_id=spec.metric_id,
            prediction_root=str(output_root),
            trusted_labels_path=context.split.trusted_labels_path,
            id_columns=spec.id_columns,
            target_columns=spec.target_columns,
            class_labels=spec.class_labels,
        ),
    )


def _statements(code: str) -> str:
    """Return a program's syntax tree as text, or its source when it does not parse."""
    try:
        return ast.dump(ast.parse(code))
    except (SyntaxError, ValueError):
        return code


def _recall_evaluation(record: Path) -> _ScoredEvaluation | None:
    """Read a recorded evaluation; an absent or damaged record means run the program."""
    try:
        return _ScoredEvaluation.model_validate_json(record.read_bytes())
    except (OSError, ValidationError):
        return None


def _remember_evaluation(record: Path, scored: _ScoredEvaluation) -> None:
    """Record a scored evaluation atomically; a failed write only forgoes the reuse."""
    temporary = record.with_name(f".{record.name}.{uuid.uuid4().hex}.tmp")
    try:
        record.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary.write_text(scored.model_dump_json(), encoding="utf-8")
        temporary.replace(record)
    except OSError:
        temporary.unlink(missing_ok=True)


async def _revalidate(
    scored: Sequence[tuple[str, float]],
    baseline: EvaluationResult,
    context: EvolutionContext,
    settings: EvolutionSettings,
    started: float,
) -> tuple[Path, EvaluationResult] | None:
    """Rerun the best candidates in order and return the first that beats the baseline.

    A candidate that fails or no longer beats the baseline yields to the next.
    Revalidation stops, selecting nothing, once another evaluation would not fit
    before the phase deadline.
    """
    candidate = Path(context.workdir) / "selected.py"
    threshold = _quality(baseline.score, baseline.direction)
    for attempt, code in enumerate(verification_order(scored, baseline)):
        time_left = (
            None
            if settings.phase_seconds is None
            else settings.phase_seconds - (time.monotonic() - started)
        )
        if not revalidation_affordable(
            attempt, remaining_seconds=time_left, evaluation_seconds=context.limits.wall_seconds
        ):
            break
        candidate.write_text(code, encoding="utf-8")
        try:
            verified = await asyncio.to_thread(evaluate_program, candidate, context)
        except (ValueError, OSError):
            continue
        if _quality(verified.score, baseline.direction) > threshold:
            return candidate, verified
    return None


async def _publish_new_checkpoints(
    output: Path,
    observed: set[Path],
    callback: Callable[[Path, int], Awaitable[None]],
) -> None:
    markers = output.glob("checkpoints/checkpoint_*/best_program_info.json")
    for info in sorted(markers, key=lambda path: _checkpoint_iteration(path.parent)):
        try:
            json.loads(info.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        checkpoint = info.parent
        if checkpoint in observed:
            continue
        await callback(checkpoint, _checkpoint_iteration(checkpoint))
        observed.add(checkpoint)


def _checkpoint_iteration(path: Path) -> int:
    return int(path.name.rsplit("_", maxsplit=1)[1])


def _quality(score: float, direction: MetricDirection) -> float:
    return score if direction is MetricDirection.MAXIMIZE else -score


def _model_config(spec: str, settings: EvolutionSettings | None = None) -> Any:
    """Build one OpenEvolve model entry with explicit request limits.

    Entries assigned after ``Config()`` is constructed do not inherit OpenEvolve's
    shared defaults in this process, so the limits are set on each entry.
    """
    from openevolve.config import LLMModelConfig

    from .providers import DEVSTRAL_BASE_URL, DEVSTRAL_MODEL_ID

    if spec.startswith("openrouter:"):
        name, base, key = (
            spec[11:],
            "https://openrouter.ai/api/v1",
            os.environ["OPENROUTER_API_KEY"],
        )
    elif spec.startswith("openai:"):
        name, base, key = spec[7:], "https://api.openai.com/v1", os.environ["OPENAI_API_KEY"]
    elif spec.startswith("devstral:"):
        suffix = spec[9:]
        name = DEVSTRAL_MODEL_ID if suffix == "local" or suffix.startswith("http") else suffix
        base = (
            suffix
            if suffix.startswith("http")
            else os.getenv("DEVSTRAL_BASE_URL", DEVSTRAL_BASE_URL)
        )
        configured = os.getenv("DEVSTRAL_BASE_URL", DEVSTRAL_BASE_URL)
        key = (
            os.getenv("DEVSTRAL_API_KEY", "not-required") if base == configured else "not-required"
        )
    else:
        raise ValueError("Evolution requires an OpenAI-compatible openai/openrouter/devstral model")
    limits = settings or EvolutionSettings(model_specs=(spec,))
    return LLMModelConfig(
        name=name,
        api_base=base,
        api_key=key,
        weight=1.0,
        timeout=limits.request_timeout_seconds,
        max_tokens=limits.max_output_tokens,
        retries=_REQUEST_RETRIES,
        retry_delay=5,
        temperature=0.7,
        top_p=0.95,
    )
