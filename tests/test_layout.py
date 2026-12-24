import argparse

import pytest

from proteinhunters import layout


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A prepared checkout, built rather than assumed.

    `native/` is produced by tools/prepare_native.py and is not committed, so a
    developer who has run it sees these tests pass and a clean clone does not:
    layout.root() returns None there and nothing is filled in. Pointing _ROOT at
    markers we create tests the resolver's logic instead of the machine's state.
    """
    (tmp_path / "upstream.json").write_text("{}")
    (tmp_path / "native").mkdir()
    monkeypatch.setattr(layout, "_ROOT", tmp_path)
    return tmp_path


def _args(**overrides):
    namespace = argparse.Namespace(
        model="boltz2",
        binary=None,
        weights_root=None,
        mpnn_python=None,
        mpnn_entrypoint=None,
        featurizer=None,
        gradient_binary=None,
    )
    for name, value in overrides.items():
        setattr(namespace, name, value)
    return namespace


def test_an_explicit_flag_is_never_overwritten_by_the_convention():
    args = _args(binary="/somewhere/else/cf-af3")
    filled = layout.apply_defaults(args)
    assert args.binary == "/somewhere/else/cf-af3"
    assert "binary" not in filled


def test_every_path_a_run_needs_is_supplied_from_the_checkout(checkout):
    args = _args()
    filled = layout.apply_defaults(args)
    assert set(filled) == {
        "binary",
        "weights_root",
        "mpnn_python",
        "mpnn_entrypoint",
        "featurizer",
        "gradient_binary",
    }
    assert all(value for value in vars(args).values())


@pytest.mark.parametrize("model", ["esmfold2", "esmfold2_fast"])
def test_an_esmfold2_run_is_pointed_at_the_binary_that_serves_it(model, checkout):
    """cf-af3 rejects an ESMFold2 model rather than folding with it."""
    args = _args(model=model)
    layout.apply_defaults(args)
    assert args.binary.endswith("cf-ef2")
    assert args.gradient_binary.endswith("ef2_design_server")


@pytest.mark.parametrize("model", ["boltz2", "esmfold2", "esmfold2_fast"])
def test_an_explicit_gradient_worker_is_preserved(model, checkout):
    args = _args(model=model, gradient_binary="/custom/worker")
    layout.apply_defaults(args)
    assert args.gradient_binary == "/custom/worker"


def test_every_other_model_is_pointed_at_the_af3_binary(checkout):
    args = _args(model="openbind0")
    layout.apply_defaults(args)
    assert args.binary.endswith("cf-af3")
    assert args.gradient_binary.endswith("/design_server")


def test_a_parser_without_a_flag_does_not_grow_one():
    """predict has no --gradient-binary; filling one in would invent an option."""
    args = argparse.Namespace(model="boltz2", binary=None, weights_root=None)
    layout.apply_defaults(args)
    assert not hasattr(args, "gradient_binary")


def test_nothing_is_supplied_outside_a_checkout(monkeypatch):
    monkeypatch.setattr(layout, "root", lambda: None)
    args = _args()
    assert layout.apply_defaults(args) == {}
    assert args.binary is None


def test_the_root_marker_is_the_repository_rather_than_any_parent(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(layout, "_ROOT", tmp_path)
    assert layout.root() is None
    (tmp_path / "upstream.json").write_text("{}")
    assert layout.root() is None, "native/ missing is still not a checkout"
    (tmp_path / "native").mkdir()
    assert layout.root() == tmp_path


def test_an_installed_wheel_can_use_an_explicit_checkout(
    checkout, monkeypatch, tmp_path
):
    monkeypatch.setenv("PROTEINHUNTERS_ROOT", str(checkout))
    monkeypatch.setattr(layout, "_ROOT", tmp_path / "site-packages")
    assert layout.root() == checkout
    assert (
        layout.defaults("boltz2")["binary"] == checkout / "native/colabfold-cuda/cf-af3"
    )
