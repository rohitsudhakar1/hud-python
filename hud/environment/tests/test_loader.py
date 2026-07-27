"""``load_environment``: resolve env references — source paths, modules, factories."""

from __future__ import annotations

import pytest

from hud.environment import load_environment


def test_load_environment_selects_by_attr_or_env_name(tmp_path) -> None:
    module = tmp_path / "envs.py"
    module.write_text(
        """
from hud import Environment

first = Environment("env-one")
second = Environment("env-two")
""".strip(),
        encoding="utf-8",
    )

    assert load_environment(module, name="first").name == "env-one"
    assert load_environment(module, name="env-two").name == "env-two"
    with pytest.raises(ValueError, match="multiple Environments"):
        load_environment(module)
    with pytest.raises(ValueError, match="no Environment named 'missing'"):
        load_environment(module, name="missing")

    single = tmp_path / "single.py"
    single.write_text("from hud import Environment\nenv = Environment('only')\n", encoding="utf-8")
    assert load_environment(single).name == "only"


@pytest.fixture
def factory_module(request):
    """An importable module exposing an env and a factory, cleaned up after."""
    import sys
    from types import ModuleType

    from hud.environment import Environment

    name = f"_loader_target_{request.node.name}"
    mod = ModuleType(name)
    mod.env = Environment("declared")  # type: ignore[attr-defined]
    mod.make_env = lambda name="built": Environment(name)  # type: ignore[attr-defined]
    sys.modules[name] = mod
    yield name
    del sys.modules[name]


def test_module_factory_is_called_with_args(factory_module) -> None:
    env = load_environment(factory_module, name="make_env", args={"name": "from-factory"})

    assert env.name == "from-factory"


def test_module_env_attribute_is_returned_not_called(factory_module) -> None:
    # Environments are callable (legacy scenario surface); the instance must
    # be returned as-is, never invoked as a factory.
    assert load_environment(factory_module).name == "declared"


def test_module_factory_returning_non_environment_raises(factory_module) -> None:
    import sys

    sys.modules[factory_module].make_env = lambda: object()  # type: ignore[attr-defined]

    with pytest.raises(ValueError, match="not an Environment"):
        load_environment(factory_module, name="make_env")


def test_unresolvable_references_raise() -> None:
    with pytest.raises(ModuleNotFoundError):
        load_environment("no.such.module")
    with pytest.raises(FileNotFoundError, match="no environment source"):
        load_environment("missing/env.py")
    with pytest.raises(ValueError, match="args= applies to factory targets"):
        load_environment(__file__, args={"a": "b"})


def test_package_dir_does_not_shadow_factory_target(tmp_path, monkeypatch) -> None:
    # `mypkg:make_env` with a plain mypkg/ package in cwd is a module
    # reference; source scanning is only for env-declaring source trees.
    pkg = tmp_path / "shadowpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from hud.environment import Environment\n\n"
        "def make_env(name='shadowed'):\n    return Environment(name)\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    env = load_environment("shadowpkg", name="make_env")

    assert env.name == "shadowed"
