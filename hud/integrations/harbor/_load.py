"""Harbor task-dir parsing and loading: dirs -> Taskset rows with provenance."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hud.eval import Task, Taskset
from hud.eval.runtime import RuntimeConfig, RuntimeGPU, RuntimeResources

LOGGER = logging.getLogger(__name__)

DEFAULT_VERIFIER_TIMEOUT = 600.0


def detect(path: str | Path) -> bool:
    """True when *path* is a Harbor task dir or a dataset of them."""
    return bool(task_dirs(path))


def load(path: str | Path, *, images: dict[str, str] | None = None) -> Taskset:
    """Load a Harbor task dir (or dataset dir) into a :class:`Taskset`.

    One row per task dir (``id`` = the dir name); rows share one env name per
    distinct ``environment/`` build context (content-hashed), derived from
    the dataset name. Each row carries the task's declared launch
    requirements (:func:`runtime_config`: cpu/memory/gpu and time budgets),
    plus the adapted image ref once
    :func:`~hud.integrations.harbor.adapt` has produced it, so it runs on any
    container placement::

        await harbor.adapt(path)
        job = await harbor.load(path).run(agent, runtime=DockerRuntime())
    """
    root = Path(path).resolve()
    dataset_name = root.parent.name if is_harbor_task(root) else root.name
    if not task_dirs(root):
        raise ValueError(f"no Harbor tasks found in {path}")

    tasks: list[Task] = []
    for env_name, group_dirs in grouped(root):
        image = (images or {}).get(env_name)
        tasks.extend(
            Task(
                env=env_name,
                id=task_dir.name,
                columns=columns(task_dir),
                runtime_config=runtime_config(task_dir, image=image),
            )
            for task_dir in group_dirs
        )
    return Taskset(slugify(dataset_name), tasks, origin=f"harbor:{root}")


def columns(task_dir: Path) -> dict[str, Any] | None:
    """The task's ``[metadata]`` (plus its keywords) as filterable columns.

    Harbor states difficulty, category, tags and provenance per task; HUD
    surfaces such fields as columns/leaderboard facets, so carry them across
    rather than losing the dataset's own slicing.
    """
    config = task_config(task_dir) or {}
    metadata = config.get("metadata")
    task = config.get("task")
    fields: dict[str, Any] = dict(metadata) if isinstance(metadata, dict) else {}
    if isinstance(task, dict) and task.get("keywords"):
        fields.setdefault("keywords", task["keywords"])
    return fields or None


def description(task_dir: Path) -> str:
    """The task's declared description, else a name-derived fallback."""
    task = (task_config(task_dir) or {}).get("task")
    declared = task.get("description") if isinstance(task, dict) else None
    return declared if isinstance(declared, str) and declared else f"Harbor task {task_dir.name}"


def verifier_env(task_dir: Path) -> dict[str, str]:
    """Environment variables the task's verifier declares."""
    verifier = (task_config(task_dir) or {}).get("verifier")
    env = verifier.get("env") if isinstance(verifier, dict) else None
    if not isinstance(env, dict):
        return {}
    return {str(k): str(v) for k, v in env.items()}


#: Declared behaviour we cannot reproduce faithfully. Ignoring any of these
#: would change what the task means — a silently wrong score is worse than a
#: refused task — so they are rejected rather than dropped.
def unsupported_features(task_dir: Path) -> list[str]:
    """Semantics this integration cannot honor for *task_dir*, if any."""
    config = task_config(task_dir) or {}

    def section(name: str) -> dict[str, Any]:
        value = config.get(name)
        return value if isinstance(value, dict) else {}

    environment, agent, verifier = section("environment"), section("agent"), section("verifier")
    reasons: list[str] = []
    for role, cfg in (("environment", environment), ("agent", agent), ("verifier", verifier)):
        if cfg.get("network_mode") == "allowlist":
            reasons.append(f"{role}.network_mode='allowlist' (per-host policy is not enforceable)")
    if environment.get("os") not in (None, "linux"):
        reasons.append(f"environment.os={environment['os']!r}")
    if environment.get("tpu"):
        reasons.append("environment.tpu (no TPU resource model)")
    if declared_user(task_dir, "verifier") != declared_user(task_dir, "agent"):
        # One image, one USER: a verifier that must run as a different user
        # than the agent needs a second process identity we do not provide.
        reasons.append("agent.user and verifier.user differ (the image has one USER)")
    if environment.get("docker_image") and not (task_dir / "environment" / "Dockerfile").is_file():
        reasons.append(
            "prebuilt docker_image environments (adapt builds from environment/Dockerfile)"
        )
    # Everything below describes the container's own boot process, which
    # adaptation replaces with the serving CMD: services an ENTRYPOINT would
    # start never start, so healthchecks would await nothing and MCP server
    # URLs would point at nothing.
    if "ENTRYPOINT" in _final_stage_of(task_dir).directives:
        reasons.append("environment/Dockerfile ENTRYPOINT (adaptation replaces container startup)")
    if any(
        (task_dir / "environment" / name).is_file()
        for name in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
    ):
        reasons.append("compose environments (sidecar services would never start)")
    if environment.get("healthcheck"):
        reasons.append("environment.healthcheck (nothing starts the services it would await)")
    if environment.get("mcp_servers"):
        reasons.append("environment.mcp_servers (nothing starts the servers they point at)")
    if verifier.get("environment_mode") or verifier.get("environment"):
        reasons.append("verifier runs in its own environment")
    if config.get("steps"):
        reasons.append("multi-step tasks ([[steps]])")
    return reasons


@dataclass(frozen=True)
class FinalStage:
    """What a Dockerfile's last stage declares.

    Adaptation appends to the final stage, so only that stage's state is
    meaningful: a build stage's ``ENTRYPOINT`` starts nothing in the shipped
    image, and its ``USER`` is not the shipped identity. Each ``FROM`` opens
    a new stage whose inherited state comes from its base image — unknowable
    from the text, so it reads as unset.
    """

    directives: frozenset[str] = frozenset()
    user: str | None = None


def final_stage(dockerfile_text: str) -> FinalStage:
    """Parse *dockerfile_text* into its :class:`FinalStage`."""
    directives: set[str] = set()
    user: str | None = None
    for line in dockerfile_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        word, _, rest = stripped.partition(" ")
        word = word.upper()
        if word == "FROM":
            directives, user = set(), None
        elif word == "USER":
            user = rest.strip() or None
        directives.add(word)
    return FinalStage(
        frozenset(directives), None if user in ("root", "0", "root:root", "0:0") else user
    )


def _final_stage_of(task_dir: Path) -> FinalStage:
    dockerfile = task_dir / "environment" / "Dockerfile"
    if not dockerfile.is_file():
        return FinalStage()
    return final_stage(dockerfile.read_text("utf-8", errors="replace"))


def declared_user(task_dir: Path, role: str) -> str | int | None:
    """The user a role's commands should run as (``[agent] user`` etc.)."""
    section = (task_config(task_dir) or {}).get(role)
    user = section.get("user") if isinstance(section, dict) else None
    return user if isinstance(user, str | int) and not isinstance(user, bool) else None


def workspace_policy(task_dir: Path) -> dict[str, Any]:
    """The task's declared workspace behaviour: network, env, working dir.

    ``network_mode`` maps onto the workspace's network namespace
    (``no-network`` isolates it); ``environment.env`` and ``workdir`` are
    applied as declared. Only settings this integration can honor appear
    here — see :func:`unsupported_features` for the rest.
    """
    config = task_config(task_dir) or {}
    environment = config.get("environment")
    environment = environment if isinstance(environment, dict) else {}
    env_vars = environment.get("env")
    workdir = environment.get("workdir")
    agent = config.get("agent")
    agent = agent if isinstance(agent, dict) else {}
    return {
        # The workspace is the agent's phase, so either level severs it.
        "network": "no-network" not in (environment.get("network_mode"), agent.get("network_mode")),
        "env": {str(k): str(v) for k, v in env_vars.items()} if isinstance(env_vars, dict) else {},
        "workdir": workdir if isinstance(workdir, str) and workdir else None,
        "user": next(
            (
                user
                for user in (declared_user(task_dir, "agent"), declared_user(task_dir, "verifier"))
                if user is not None
            ),
            None,
        ),
    }


def runtime_config(task_dir: Path, *, image: str | None = None) -> RuntimeConfig | None:
    """The task's declared launch requirements as HUD's portable config.

    Harbor tasks state what they need in ``task.toml`` — ``[environment]``
    ``cpus``/``memory_mb``/``gpus``/``gpu_types`` — and a placement that
    ignores them runs the task on whatever the substrate defaults to.
    ``storage_mb`` has no portable counterpart and is dropped; time budgets
    belong to the engine, not the substrate (see :func:`agent_timeout`).
    """
    config = task_config(task_dir) or {}
    environment = config.get("environment")
    agent = config.get("agent")
    environment = environment if isinstance(environment, dict) else {}
    agent = agent if isinstance(agent, dict) else {}

    gpus = _positive_int(environment.get("gpus"))
    gpu_types = environment.get("gpu_types")
    declared_types = gpu_types if isinstance(gpu_types, list) else []
    gpu_type = next((t for t in declared_types if isinstance(t, str) and t), None)
    resources = RuntimeResources(
        cpu=_positive_float(environment.get("cpus")),
        memory_mb=_positive_int(environment.get("memory_mb")),
        gpu=RuntimeGPU(count=gpus, type=gpu_type) if gpus else None,
    )
    declared = RuntimeConfig(
        image=image,
        resources=resources if resources.model_dump(exclude_none=True) else None,
    )
    return declared if declared.model_dump(exclude_none=True) else None


def agent_timeout(task_dir: Path) -> float | None:
    """How long the task allows the agent to work (``[agent] timeout_sec``).

    A rollout budget, not a launch requirement: pass it as ``rollout_timeout``
    when running the row. Time budgets are the engine's to enforce — it drives
    the rollout — so they stay out of :func:`runtime_config`, which describes
    how the substrate is built.
    """
    agent = (task_config(task_dir) or {}).get("agent")
    timeout = agent.get("timeout_sec") if isinstance(agent, dict) else None
    return _positive_float(timeout)


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        return None
    return int(value)


def _positive_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        return None
    return float(value)


def task_config(task_dir: Path) -> dict[str, Any] | None:
    """The parsed ``task.toml``, or ``None`` when unreadable."""
    try:
        return tomllib.loads((task_dir / "task.toml").read_text("utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None


def grouped(root: str | Path) -> list[tuple[str, list[Path]]]:
    """Task dirs grouped by identical ``environment/`` content, largest first.

    One env name per group (the dataset slug, ``-gN``-suffixed when there are
    several): the join key between :func:`load`'s rows and
    :func:`~hud.integrations.harbor.adapt`'s images.
    """
    resolved = Path(root).resolve()
    dataset_name = resolved.parent.name if is_harbor_task(resolved) else resolved.name
    dirs = task_dirs(resolved)
    if not dirs:
        raise ValueError(f"no Harbor tasks found in {root}")

    groups: dict[tuple[str, str], list[Path]] = {}
    for task_dir in dirs:
        env_dir = task_dir / "environment"
        env_hash = hash_directory(env_dir) if env_dir.exists() else "no-env"
        # Tasks sharing a build context still need separate envs when their
        # declared workspace behaviour differs: one env serves one policy.
        # Invariant: everything environment() consumes per group is either in
        # this key (workspace_policy) or refused (unsupported_features) — a
        # declaration outside both would silently take the first task's value
        # for the whole group.
        policy = json.dumps(workspace_policy(task_dir), sort_keys=True)
        groups.setdefault((env_hash, policy), []).append(task_dir)
    ordered = sorted(groups.values(), key=lambda group: -len(group))
    base_name = slugify(dataset_name)
    if len(ordered) == 1:
        return [(base_name, ordered[0])]
    return [(f"{base_name}-g{idx}", group) for idx, group in enumerate(ordered, start=1)]


# ─── task-dir primitives ────────────────────────────────────────────────


def slugify(name: str) -> str:
    """A valid env name (lowercase ``[a-z0-9-]``) from a dataset dir name."""
    normalized = re.sub(r"[^a-z0-9-]", "", name.strip().lower().replace(" ", "-").replace("_", "-"))
    return re.sub(r"-+", "-", normalized).strip("-") or "harbor"


def is_harbor_task(path: Path) -> bool:
    if not path.is_dir() or not (path / "task.toml").exists():
        return False
    config = task_config(path)
    if config is None:
        # An unparseable task.toml still identifies a single-step task by its
        # root instruction.md; a multi-step task can only be told apart via the
        # config, so drop it when the config is unreadable.
        return (path / "instruction.md").is_file()
    return _has_instruction(path, config)


def _has_instruction(task_dir: Path, config: dict[str, Any]) -> bool:
    """A task carries its instruction at the root (single-step) or under each
    ``steps/<name>/`` directory declared by a ``[[steps]]`` array (multi-step).
    A multi-step task has no root ``instruction.md``, so both forms count."""
    return (task_dir / "instruction.md").is_file() or bool(config.get("steps"))


def task_dirs(path: str | Path) -> list[Path]:
    """The task dirs under *path*: itself when it is one, else its children."""
    root = Path(path)
    if is_harbor_task(root):
        return [root]
    if root.is_dir():
        return sorted(d for d in root.iterdir() if d.is_dir() and is_harbor_task(d))
    return []


def hash_directory(path: Path) -> str:
    """Content-hash a directory for grouping tasks by identical environments."""
    hasher = hashlib.sha256()
    if not path.exists():
        return "empty"
    for file_path in sorted(path.rglob("*")):
        if file_path.is_file():
            hasher.update(str(file_path.relative_to(path)).encode())
            hasher.update(file_path.read_bytes())
    return hasher.hexdigest()[:16]


def build_timeout(task_dir: Path) -> float | None:
    """The task's ``[environment] build_timeout_sec``, if it declares one."""
    environment = (task_config(task_dir) or {}).get("environment")
    value = environment.get("build_timeout_sec") if isinstance(environment, dict) else None
    return _positive_float(value)


def verifier_timeout(task_dir: Path) -> float:
    """The task's ``[verifier] timeout_sec``, or the Harbor default."""
    config = task_config(task_dir)
    if config is None:
        return DEFAULT_VERIFIER_TIMEOUT
    verifier = config.get("verifier")
    timeout = verifier.get("timeout_sec") if isinstance(verifier, dict) else None
    if isinstance(timeout, int | float) and not isinstance(timeout, bool) and timeout > 0:
        return float(timeout)
    return DEFAULT_VERIFIER_TIMEOUT
