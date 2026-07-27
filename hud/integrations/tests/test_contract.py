"""The Harbor integration as data: load, provenance, grouping, adapt contexts.

Docker-side serving needs a daemon and is covered by the e2e integration
scripts; here ``load``'s rows/provenance/stamping and ``adapt``'s build
contexts are checked without one, exercising the integration directly (no
eval/taskset wiring).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from hud.integrations import harbor
from hud.integrations.harbor import _load as harbor_load

if TYPE_CHECKING:
    from pathlib import Path


def _write_harbor_task(root: Path, name: str, marker: str = "FROM python:3.12-slim\n") -> Path:
    task = root / name
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text(f"Fix {name}.\n", encoding="utf-8")
    (task / "task.toml").write_text(
        f'schema_version = "1.3"\n\n[task]\nname = "demo/{name}"\n', encoding="utf-8"
    )
    (task / "environment" / "Dockerfile").write_text(marker, encoding="utf-8")
    (task / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\nmkdir -p /logs/verifier\necho 1 > /logs/verifier/reward.txt\n",
        encoding="utf-8",
    )
    return task


def test_load_stamps_rows_with_provenance(tmp_path) -> None:
    _write_harbor_task(tmp_path, "task-a")
    _write_harbor_task(tmp_path, "task-b")

    taskset = harbor.load(tmp_path)

    assert taskset.origin == f"harbor:{tmp_path.resolve()}"
    assert len(taskset) == 2
    assert all(t.runtime_config is None for t in taskset)


async def test_adapt_contexts_bake_the_serving_layer(tmp_path) -> None:
    _write_harbor_task(tmp_path, "task-a")
    _write_harbor_task(tmp_path, "task-b", marker="FROM python:3.11-slim\n")

    images = await harbor.adapt(tmp_path, build=False)

    assert images == {}
    contexts = sorted(p.name for p in (tmp_path / ".hud-adapt").iterdir())
    assert len(contexts) == 2  # two env groups (distinct Dockerfiles)
    context = tmp_path / ".hud-adapt" / contexts[0]
    dockerfile = (context / "Dockerfile").read_text(encoding="utf-8")
    # The CMD serves the contract constructor by module reference — no baked env.py.
    assert "hud.integrations.harbor:environment" in dockerfile
    assert f'"name={context.name}"' in dockerfile
    assert "EXPOSE 8765" in dockerfile
    assert not (context / "_hud" / "env.py").exists()
    baked = context / "_hud" / "tasks"
    (task_dir,) = list(baked.iterdir())
    assert (task_dir / "instruction.md").is_file()
    assert (task_dir / "tests" / "test.sh").is_file()


def test_adapt_images_stamp_rows_when_the_caller_passes_them(tmp_path) -> None:
    # The mapping is a value the caller holds — nothing is written into the
    # dataset, so there is no cache to go stale.
    _write_harbor_task(tmp_path, "task-a")
    ((env_name, _),) = harbor.grouped(tmp_path)
    image = f"registry.io/acme/{env_name}:abc123"

    (task,) = list(harbor.load(tmp_path, images={env_name: image}))

    assert task.runtime_config is not None
    assert task.runtime_config.image == image
    # ...and without the mapping the rows carry only what the task declared.
    (bare,) = list(harbor.load(tmp_path))
    assert bare.runtime_config is None or bare.runtime_config.image is None


async def test_environment_serves_the_baked_tasks(tmp_path, monkeypatch) -> None:
    # The constructor refuses to build an unsandboxed env (the /hud mask is
    # an integrity property); tests run outside a container, so stub bwrap.
    monkeypatch.setattr("hud.environment.workspace.usable_bwrap", lambda: "/usr/bin/true")
    _write_harbor_task(tmp_path, "task-a")
    _write_harbor_task(tmp_path, "task-b")
    await harbor.adapt(tmp_path, build=False)
    (context,) = sorted((tmp_path / ".hud-adapt").iterdir())

    env = harbor.environment(context / "_hud" / "tasks", name=context.name)

    assert env.name == context.name
    assert sorted(env.tasks) == ["task-a", "task-b"]
    # The adapted CMD serves exactly this constructor.
    dockerfile = (context / "Dockerfile").read_text(encoding="utf-8")
    assert "hud.integrations.harbor:environment" in dockerfile


def test_harbor_implements_the_integration_contract() -> None:
    from hud.environment import Integration

    assert isinstance(harbor.integration, Integration)
    assert harbor.integration.name == "harbor"


def test_load_translates_declared_requirements(tmp_path) -> None:
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/task-a"\n\n'
        "[agent]\ntimeout_sec = 2400.0\n\n"
        "[environment]\ncpus = 4\nmemory_mb = 8192\ngpus = 2\n"
        "build_timeout_sec = 600.0\nstorage_mb = 10240\n",
        encoding="utf-8",
    )

    (row,) = list(harbor.load(tmp_path))

    assert row.runtime_config is not None
    assert row.runtime_config.resources is not None
    assert row.runtime_config.resources.cpu == 4.0
    assert row.runtime_config.resources.memory_mb == 8192
    assert row.runtime_config.resources.gpu is not None
    assert row.runtime_config.resources.gpu.count == 2
    # Time budgets are the engine's, not the substrate's.
    assert row.runtime_config.limits is None
    assert harbor_load.agent_timeout(task) == 2400.0


def test_load_omits_requirements_a_task_does_not_declare(tmp_path) -> None:
    _write_harbor_task(tmp_path, "task-a")  # minimal task.toml: no resources

    (row,) = list(harbor.load(tmp_path))

    assert row.runtime_config is None


def test_load_carries_metadata_as_columns(tmp_path) -> None:
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/task-a"\n'
        'description = "Fix the thing properly."\nkeywords = ["shell", "debug"]\n\n'
        '[metadata]\ndifficulty = "hard"\ncategory = "systems"\ntags = ["a", "b"]\n',
        encoding="utf-8",
    )

    (row,) = list(harbor.load(tmp_path))

    assert row.columns is not None
    assert row.columns["difficulty"] == "hard"
    assert row.columns["category"] == "systems"
    assert row.columns["keywords"] == ["shell", "debug"]


async def test_served_templates_use_the_declared_description(tmp_path, monkeypatch) -> None:
    # The constructor refuses to build an unsandboxed env (the /hud mask is
    # an integrity property); tests run outside a container, so stub bwrap.
    monkeypatch.setattr("hud.environment.workspace.usable_bwrap", lambda: "/usr/bin/true")
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/task-a"\n'
        'description = "Fix the thing properly."\n',
        encoding="utf-8",
    )
    await harbor.adapt(tmp_path, build=False)
    (context,) = sorted((tmp_path / ".hud-adapt").iterdir())

    env = harbor.environment(context / "_hud" / "tasks", name=context.name)

    assert env.tasks["task-a"].description == "Fix the thing properly."


async def test_multi_step_tasks_load_but_cannot_be_adapted_yet(tmp_path) -> None:
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/task-a"\n\n[[steps]]\nname = "first"\n',
        encoding="utf-8",
    )
    (task / "instruction.md").unlink()  # multi-step: instructions live per step

    assert [row.id for row in harbor.load(tmp_path)] == ["task-a"]
    with pytest.raises(NotImplementedError, match="multi-step"):
        await harbor.adapt(tmp_path, build=False)


async def test_unhonorable_semantics_are_refused_not_dropped(tmp_path) -> None:
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/task-a"\n\n'
        '[environment]\nnetwork_mode = "allowlist"\nallowed_hosts = ["pypi.org"]\n',
        encoding="utf-8",
    )

    with pytest.raises(NotImplementedError, match="allowlist"):
        await harbor.adapt(tmp_path, build=False)


def test_declared_workspace_policy_is_translated(tmp_path) -> None:
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/task-a"\n\n'
        '[environment]\nworkdir = "/srv/app"\n\n'
        '[environment.env]\nTOKEN = "abc"\n',
        encoding="utf-8",
    )

    policy = harbor_load.workspace_policy(task)

    assert policy == {
        "network": True,
        "env": {"TOKEN": "abc"},
        "workdir": "/srv/app",
        "user": None,
    }


def test_no_network_is_honored_and_allowlist_refused(tmp_path) -> None:
    isolated = _write_harbor_task(tmp_path, "isolated")
    (isolated / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/isolated"\n\n'
        '[environment]\nnetwork_mode = "no-network"\n',
        encoding="utf-8",
    )
    filtered = _write_harbor_task(tmp_path, "filtered")
    (filtered / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/filtered"\n\n'
        '[environment]\nnetwork_mode = "allowlist"\nallowed_hosts = ["pypi.org"]\n',
        encoding="utf-8",
    )

    # no-network is deliverable (a sandboxed workspace); allowlist is not.
    assert harbor_load.unsupported_features(isolated) == []
    assert harbor_load.workspace_policy(isolated)["network"] is False
    assert "allowlist" in " ".join(harbor_load.unsupported_features(filtered))


def test_tasks_with_different_policies_get_separate_envs(tmp_path) -> None:
    # Same build context, different declared workdir: one env serves one
    # policy, so these must not share an environment.
    for name, workdir in (("here", "/app"), ("there", "/srv")):
        task = _write_harbor_task(tmp_path, name)
        (task / "task.toml").write_text(
            f'schema_version = "1.3"\n\n[task]\nname = "demo/{name}"\n\n'
            f'[environment]\nworkdir = "{workdir}"\n',
            encoding="utf-8",
        )

    envs = {row.env for row in harbor.load(tmp_path)}

    assert len(envs) == 2


def test_declared_users_are_refused(tmp_path) -> None:
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/task-a"\n\n[verifier]\nuser = "nobody"\n',
        encoding="utf-8",
    )

    assert "verifier.user" in " ".join(harbor_load.unsupported_features(task))


def test_boot_process_declarations_are_refused(tmp_path) -> None:
    # Healthchecks, MCP servers and an ENTRYPOINT all describe the container's
    # own boot process — which adaptation replaces, so nothing would start the
    # services they depend on.
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/task-a"\n\n'
        '[environment.healthcheck]\ncommand = "curl -sf localhost:8080/health"\n\n'
        '[[environment.mcp_servers]]\nname = "db"\ntransport = "sse"\n'
        'url = "http://localhost:9000/sse"\n',
        encoding="utf-8",
    )
    (task / "environment" / "Dockerfile").write_text(
        'FROM python:3.12-slim\nENTRYPOINT ["/srv/start.sh"]\n', encoding="utf-8"
    )

    (task / "environment" / "docker-compose.yaml").write_text("services: {}\n", encoding="utf-8")

    reasons = " ".join(harbor_load.unsupported_features(task))

    assert "healthcheck" in reasons
    assert "mcp_servers" in reasons
    assert "ENTRYPOINT" in reasons
    assert "compose" in reasons


def test_adapted_cmd_serves_the_contract_constructor(tmp_path) -> None:
    import asyncio

    _write_harbor_task(tmp_path, "task-a")
    asyncio.get_event_loop_policy()
    asyncio.run(harbor.adapt(tmp_path, build=False))
    (context,) = sorted((tmp_path / ".hud-adapt").iterdir())
    dockerfile = (context / "Dockerfile").read_text(encoding="utf-8")

    assert "hud.integrations.harbor:environment" in dockerfile


async def test_planted_reward_files_are_discarded_before_grading(tmp_path) -> None:
    # /logs is agent-reachable: a reward.json planted before grading must not
    # out-rank the verifier's own output.
    import asyncio
    import json

    from hud.integrations.harbor._adapt import grade_with_verifier

    task = _write_harbor_task(tmp_path, "task-a")
    logs = tmp_path / "logs"
    (logs / "verifier").mkdir(parents=True)
    (logs / "verifier" / "reward.json").write_text(json.dumps({"reward": 1.0}), encoding="utf-8")

    async def run_tests():
        from hud.utils.process import create_process_group_exec

        return await create_process_group_exec(
            "bash",
            "-c",
            f"echo 0 > {logs}/verifier/reward.txt",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    grade = await grade_with_verifier(task, logs, None, run_tests)

    assert grade["score"] == 0.0


async def test_source_dockerfile_user_is_restored_after_the_layer(tmp_path) -> None:
    # The layer installs as root; an image whose own Dockerfile ends on a
    # non-root USER must get that identity back, or adaptation would grant
    # root where Harbor withheld it.
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "environment" / "Dockerfile").write_text(
        "FROM python:3.12-slim\nRUN useradd -m agent\nUSER agent\n", encoding="utf-8"
    )
    await harbor.adapt(tmp_path, build=False)
    (context,) = sorted((tmp_path / ".hud-adapt").iterdir())

    dockerfile = (context / "Dockerfile").read_text(encoding="utf-8")

    tail = dockerfile[dockerfile.index("HUD adaptation layer") :]
    assert "USER root" in tail
    assert "RUN chown -R agent /tests /logs" in tail
    assert tail.rindex("USER agent") > tail.index("USER root")


async def test_final_user_honors_stages_and_group_forms(tmp_path) -> None:
    # A build stage's USER must not leak past its FROM boundary, and Docker's
    # ``user:group`` operand is legal — both restored, not rejected.
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "environment" / "Dockerfile").write_text(
        "FROM golang:1.22 AS build\nUSER builder\nRUN true\n"
        "FROM python:3.12-slim\nRUN useradd -m app\nUSER app:app\n",
        encoding="utf-8",
    )
    await harbor.adapt(tmp_path, build=False)
    (context,) = sorted((tmp_path / ".hud-adapt").iterdir())

    tail = (context / "Dockerfile").read_text(encoding="utf-8")
    tail = tail[tail.index("HUD adaptation layer") :]

    assert "USER app:app" in tail
    assert "builder" not in tail


async def test_build_stage_user_alone_does_not_survive(tmp_path) -> None:
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "environment" / "Dockerfile").write_text(
        "FROM golang:1.22 AS build\nUSER builder\nRUN true\nFROM python:3.12-slim\n",
        encoding="utf-8",
    )
    await harbor.adapt(tmp_path, build=False)
    (context,) = sorted((tmp_path / ".hud-adapt").iterdir())

    tail = (context / "Dockerfile").read_text(encoding="utf-8")
    tail = tail[tail.index("HUD adaptation layer") :]

    assert "USER builder" not in tail


def test_build_stage_entrypoint_does_not_refuse(tmp_path) -> None:
    # Adaptation replaces only final-stage startup: an ENTRYPOINT confined to
    # a build stage is no reason to refuse the task.
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "environment" / "Dockerfile").write_text(
        'FROM golang:1.22 AS build\nENTRYPOINT ["/tool"]\nRUN true\n'
        "FROM python:3.12-slim\nWORKDIR /app\n",
        encoding="utf-8",
    )

    assert harbor_load.unsupported_features(task) == []


def test_declared_uid_zero_beats_the_source_user(tmp_path) -> None:
    # uid 0 is a declaration, not an absence: it must not fall through to the
    # Dockerfile's own USER.
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/task-a"\n\n'
        "[agent]\nuser = 0\n\n[verifier]\nuser = 0\n",
        encoding="utf-8",
    )

    assert harbor_load.workspace_policy(task)["user"] == 0


def test_rewards_are_finite_numbers_not_booleans(tmp_path) -> None:
    import json as jsonlib

    from hud.integrations.harbor._adapt import read_reward

    logs = tmp_path / "verifier"
    logs.mkdir()
    for planted in (
        "true",
        jsonlib.dumps({"reward": True}),
        jsonlib.dumps({"reward": float("inf")}),
    ):
        (logs / "reward.json").write_text(planted, encoding="utf-8")
        score, _info = read_reward(logs)
        assert score is None, planted
    (logs / "reward.json").unlink()
    (logs / "reward.txt").write_text("nan", encoding="utf-8")
    score, _info = read_reward(logs)
    assert score is None
    (logs / "reward.txt").write_text("0.75", encoding="utf-8")
    assert read_reward(logs)[0] == 0.75


def test_final_stage_is_parsed_once_for_every_consumer() -> None:
    # One parser, so a stage rule learned in one place cannot be missing in
    # the other — the duplicate scanners each had to learn this separately.
    from hud.integrations.harbor._load import final_stage

    stage = final_stage(
        'FROM golang AS build\nUSER builder\nENTRYPOINT ["/tool"]\n'
        "FROM python:3.12-slim\nWORKDIR /app\nUSER app:app\n"
    )

    assert stage.user == "app:app"
    assert "ENTRYPOINT" not in stage.directives
    assert final_stage("FROM x\nUSER root\n").user is None
    assert final_stage("FROM x\nUSER 0:0\n").user is None


def test_gpu_types_that_are_not_names_are_ignored(tmp_path) -> None:
    task = _write_harbor_task(tmp_path, "task-a")
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "demo/task-a"\n\n'
        '[environment]\ngpus = 1\ngpu_types = [123, "", "H100"]\n',
        encoding="utf-8",
    )

    (row,) = list(harbor.load(tmp_path))

    assert row.runtime_config is not None
    assert row.runtime_config.resources is not None
    assert row.runtime_config.resources.gpu is not None
    assert row.runtime_config.resources.gpu.type == "H100"


async def test_masks_are_applied_after_the_workspace_bind(tmp_path, monkeypatch) -> None:
    # bwrap applies ``mounts`` after the workspace bind; as system mounts the
    # masks would be re-covered when the guest path is "/" (no WORKDIR).
    from hud.environment import workspace as workspace_mod

    monkeypatch.setattr(workspace_mod, "usable_bwrap", lambda: "/usr/bin/true")
    built: list[workspace_mod.Workspace] = []
    original = workspace_mod.Workspace

    def record(*args, **kwargs):
        ws = original(*args, **kwargs)
        built.append(ws)
        return ws

    monkeypatch.setattr("hud.environment.env.Workspace", record)
    _write_harbor_task(tmp_path, "task-a")
    await harbor.adapt(tmp_path, build=False)
    (context,) = sorted((tmp_path / ".hud-adapt").iterdir())

    harbor.environment(context / "_hud" / "tasks", name=context.name)

    (workspace,) = built
    masked = [m.dst for m in workspace.mounts]
    assert "/hud" in masked
    assert "/logs/verifier" in masked
    assert [m.dst for m in workspace._system_mounts] == ["/", "/proc", "/dev"]
