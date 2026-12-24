"""What a user must still spell out, and what the CLI now supplies."""

from argparse import Namespace

import pytest

from proteinhunters.gradients import GRADIENT_MODELS
from proteinhunters.hallucination import default_recipe
from proteinhunters.hallucination_recipes import GENERATION_DEFAULTS, configure_recipe
from proteinhunters.workflows.generate import build_parser

MINIMAL = [
    "--target-seq",
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ",
    "--binder-length",
    "80",
    "--model",
    "boltz2",
    "--output",
    "runs/example",
]


def test_a_design_run_needs_only_the_target_binder_model_and_output():
    args = build_parser().parse_args(MINIMAL)
    assert args.workflow == "cycling"
    assert args.gpu == 0
    assert args.designs == 2 and args.cycles == 8 and args.mpnn_samples == 2
    assert args.mpnn_draws is None


def test_percent_x_remains_an_alias_for_cycling():
    args = build_parser().parse_args(MINIMAL + ["--workflow", "percent_x"])
    assert args.workflow == "cycling"


def test_the_other_workflows_are_still_one_flag_away():
    for workflow in ("gumbel", "hallucination"):
        args = build_parser().parse_args(MINIMAL + ["--workflow", workflow])
        assert args.workflow == workflow


def test_explicit_soft_learning_rate_start_survives_preset_resolution():
    args = parsed_recipe_args(
        "boltz2",
        "--hallucination-recipe",
        "panel-v1",
        "--hallucination-soft-start-lr",
        "0.2",
        "--hallucination-lr",
        "0.1",
    )
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACD"}},
            {"protein": {"id": "B", "sequence": "EFG"}},
        ]
    }
    configure_recipe(args, job)
    assert args.hallucination_soft_start_lr == 0.2
    assert args.hallucination_lr == 0.1


@pytest.mark.parametrize("rate", [None, 0.2])
@pytest.mark.parametrize("preparation_seed", [None, 7])
def test_soft_learning_rate_start_and_preparation_seed_reach_hallucination(
    tmp_path, monkeypatch, rate, preparation_seed
):
    from types import SimpleNamespace

    from proteinhunters.workflows import generate

    args = build_parser().parse_args(
        MINIMAL + ["--workflow", "hallucination", "--output", str(tmp_path / "run")]
    )
    args.hallucination_soft_start_lr = rate
    args.hallucination_preparation_seed = preparation_seed
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACDEFGHIKLMN"}},
            {"protein": {"id": "B", "sequence": "QRSTVWY"}},
        ]
    }
    captured = {}

    class CapturedCall(Exception):
        pass

    def hallucinate(*args, **kwargs):
        captured.update(kwargs)
        raise CapturedCall

    monkeypatch.setattr(generate, "hallucinate", hallucinate)
    with pytest.raises(CapturedCall):
        generate.one_design(args, job, 0, None, SimpleNamespace(environment={}))
    if rate is None:
        assert "soft_start_lr" not in captured
    else:
        assert captured["soft_start_lr"] == rate
    if preparation_seed is None:
        assert "preparation_seed" not in captured
    else:
        assert captured["preparation_seed"] == preparation_seed


def parsed_recipe_args(model, *extra):
    return build_parser().parse_args(
        [
            "--model",
            model,
            "--workflow",
            "hallucination",
            "--output",
            "runs/example",
            *extra,
        ],
        namespace=Namespace(**dict.fromkeys(GENERATION_DEFAULTS)),
    )


@pytest.mark.parametrize("model", GRADIENT_MODELS)
@pytest.mark.parametrize(
    ("target", "kind"),
    [
        ({"protein": {"id": "B", "sequence": "EFG"}}, "protein"),
        ({"ligand": {"id": "B", "ccdCodes": ["SAM"]}}, "small_molecule"),
    ],
)
def test_panel_v1_covers_every_designer_on_both_target_classes(model, target, kind):
    args = parsed_recipe_args(model, "--hallucination-recipe", "panel-v1")
    job = {"sequences": [{"protein": {"id": "A", "sequence": "ACD"}}, target]}
    recipe = configure_recipe(args, job)
    assert recipe["target_class"] == kind
    assert (args.cycles, args.mpnn_draws, args.mpnn_samples) == (1, 16, 2)
    assert args.hallucination_steps == 125
    assert args.hallucination_contacts in (2, 4, 6)
    assert args.hallucination_refresh_features_every is None
    assert args.exclude_p is False and args.alanine_bias == "off"
    assert args.cycle_models == ["opendde"]
    assert args.generation_prediction_seed == args.seed
    assert args.hallucination_preparation_seed == 7
    assert args.hallucination_msa_rows == (32 if kind == "small_molecule" else 1024)
    assert (
        args.high_iptm_threshold,
        args.apo_plddt_threshold,
        args.apo_rmsd_threshold,
    ) == (0.7, 0.7, 3.5)
    assert args.high_plddt_threshold == 0.0 and args.max_alanine_percentage == 1.0
    assert args.binder_rg_threshold == 18.5
    if model == "boltz2":
        expected = (
            ("query_only", "position")
            if kind == "small_molecule"
            else ("integer_query", "mean")
        )
        assert (
            args.hallucination_msa_mode,
            args.hallucination_profile_mode,
        ) == expected


def test_boltz2_ligand_conditioning_preserves_explicit_mean_profile():
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACD"}},
            {"ligand": {"id": "B", "ccdCodes": ["SAM"]}},
        ]
    }
    default = default_recipe("boltz2", job=job)
    assert (default["msa_mode"], default["profile_mode"]) == ("query_only", "position")

    explicit = default_recipe("boltz2", job=job, profile_mode="mean")
    assert (explicit["msa_mode"], explicit["profile_mode"]) == ("integer_query", "mean")

    args = parsed_recipe_args(
        "boltz2",
        "--hallucination-recipe",
        "panel-v1",
        "--hallucination-profile-mode",
        "mean",
    )
    configure_recipe(args, job)
    assert (args.hallucination_msa_mode, args.hallucination_profile_mode) == (
        "integer_query",
        "mean",
    )

    job["sequences"].append({"protein": {"id": "C", "sequence": "EFG"}})
    mixed = default_recipe("boltz2", job=job)
    assert (mixed["msa_mode"], mixed["profile_mode"]) == ("integer_query", "mean")


def test_panel_v1_uses_model_parameters_and_honors_explicit_options():
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACD"}},
            {"protein": {"id": "B", "sequence": "EFG"}},
        ]
    }
    args = parsed_recipe_args("esmfold2", "--hallucination-recipe", "panel-v1")
    configure_recipe(args, job)
    assert (args.hallucination_lr, args.hallucination_contacts, args.gumbel_scale) == (
        0.10,
        6,
        0.01,
    )
    custom = parsed_recipe_args(
        "esmfold2",
        "--hallucination-recipe",
        "panel-v1",
        "--hallucination-lr",
        ".3",
        "--hallucination-contacts",
        "3",
        "--hallucination-initialization",
        "uniform",
        "--cycles",
        "8",
        "--mpnn-samples",
        "8",
        "--exclude-P",
    )
    configure_recipe(custom, job)
    assert custom.hallucination_lr == 0.3 and custom.hallucination_contacts == 3
    assert (
        custom.hallucination_initialization == "uniform" and custom.gumbel_scale is None
    )
    assert (custom.cycles, custom.mpnn_samples, custom.exclude_p) == (8, 8, True)
    ordinary = parsed_recipe_args("esmfold2")
    assert configure_recipe(ordinary, job) is None
    assert all(getattr(ordinary, k) == v for k, v in GENERATION_DEFAULTS.items())


def test_panel_assessment_preserves_explicit_validation_and_seed_overrides():
    args = parsed_recipe_args(
        "boltz2",
        "--hallucination-recipe",
        "panel-v1",
        "--cycle-models",
        "boltz2",
        "--generation-prediction-seed",
        "77",
        "--hallucination-preparation-seed",
        "5",
        "--hallucination-msa-rows",
        "64",
        "--high-iptm-threshold",
        "0.8",
        "--high-plddt-threshold",
        "0.5",
        "--max-alanine-percentage",
        "0.4",
        "--apo-plddt-threshold",
        "0.9",
        "--apo-rmsd-threshold",
        "2",
        "--binder-rg-threshold",
        "16",
    )
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACD"}},
            {"ligand": {"id": "B", "ccdCodes": ["SAM"]}},
        ]
    }
    configure_recipe(args, job)
    assert args.cycle_models == "boltz2"
    assert (
        args.generation_prediction_seed == 77
        and args.hallucination_preparation_seed == 5
    )
    assert args.hallucination_msa_rows == 64
    assert (
        args.high_iptm_threshold,
        args.high_plddt_threshold,
        args.max_alanine_percentage,
    ) == (0.8, 0.5, 0.4)
    assert (
        args.apo_plddt_threshold,
        args.apo_rmsd_threshold,
        args.binder_rg_threshold,
    ) == (0.9, 2, 16)
