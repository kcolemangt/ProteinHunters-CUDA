"""Versioned search settings for the ProteinHunters hallucination CLI."""

from proteinhunters.hallucination import default_recipe
from proteinhunters.initialization import DEFAULT_HALLUCINATION_INITIALIZATION
from proteinhunters.job_spec import binder_strands

TUNED_RECIPE = "tuned"
PANEL_RECIPE = "panel-v1"
HALLUCINATION_RECIPES = (TUNED_RECIPE, PANEL_RECIPE)
GENERATION_DEFAULTS = {
    "cycles": 8,
    "mpnn_samples": 2,
    "hallucination_lr": 0.20,
    "hallucination_initialization": DEFAULT_HALLUCINATION_INITIALIZATION,
    "hallucination_steps": 50,
    "hallucination_optimizer": "sgd",
    "hallucination_recycles": 0,
    "generation_recycles": 3,
    "exclude_p": True,
    "alanine_bias": "auto",
    "cycle_models": None,
    "generation_prediction_seed": None,
    "hallucination_preparation_seed": None,
    "max_alanine_percentage": 0.2,
    "high_iptm_threshold": 0.8,
    "high_plddt_threshold": 0.8,
    "apo_rmsd_threshold": 2.5,
    "apo_plddt_threshold": 0.8,
    "binder_rg_threshold": 20.0,
}

# Each setting is (initialization, scale, base learning rate, intrabinder contacts).
# The columns are the pooled protein and small-molecule search settings.
_PANEL_V1 = {
    "boltz2": (("gaussian_logits", 0.10, 0.10, 2), ("gaussian_logits", 0.10, 0.10, 4)),
    "chai1": (("gaussian_softmax", 0.25, 0.20, 6), ("gaussian_logits", 0.10, 0.10, 4)),
    "esmfold2": (
        ("gaussian_logits", 0.01, 0.10, 6),
        ("gaussian_logits", 0.10, 0.20, 4),
    ),
    "esmfold2_fast": (
        ("gaussian_logits", 0.01, 0.20, 6),
        ("gaussian_softmax", 0.25, 0.20, 4),
    ),
    "intellifold2": (
        ("gaussian_logits", 0.01, 0.20, 2),
        ("gaussian_logits", 0.01, 0.10, 4),
    ),
    "mol1": (("gaussian_logits", 0.01, 0.20, 2), ("gaussian_logits", 0.01, 0.10, 4)),
    "openbind0": (
        ("gaussian_logits", 0.01, 0.10, 2),
        ("gaussian_logits", 0.10, 0.10, 4),
    ),
    "opendde": (("gumbel_softmax", 2.0, 0.20, 2), ("gumbel_softmax", 1.0, 0.20, 4)),
    "openfold3": (
        ("gaussian_logits", 0.01, 0.10, 2),
        ("gaussian_logits", 0.10, 0.10, 4),
    ),
    "protenix1": (
        ("gaussian_logits", 0.01, 0.10, 2),
        ("gaussian_logits", 0.10, 0.10, 4),
    ),
    "rosettafold3": (
        ("gaussian_logits", 0.01, 0.10, 2),
        ("gaussian_logits", 0.10, 0.20, 4),
    ),
}


def configure_recipe(args, job):
    """Resolve CLI defaults after discovering the binder and target types."""
    defaults = dict(GENERATION_DEFAULTS)
    record = None
    if args.hallucination_recipe in HALLUCINATION_RECIPES:
        recipe_name = args.hallucination_recipe
        if args.workflow != "hallucination" or args.binder_type != "protein":
            raise ValueError(f"{recipe_name} requires protein-binder hallucination")
        strands = binder_strands(job)
        targets = job["sequences"][len(strands) :]
        protein = bool(targets) and all("protein" in entity for entity in targets)
        ligand = bool(targets) and all("ligand" in entity for entity in targets)
        if (
            len(strands) != 1
            or "protein" not in job["sequences"][0]
            or not (protein or ligand)
        ):
            raise ValueError(
                f"{recipe_name} requires one binder and protein or ligand targets"
            )
        if args.model not in _PANEL_V1:
            raise ValueError(f"{recipe_name} is unavailable for {args.model}")
        mode, scale, lr, contacts = _PANEL_V1[args.model][int(ligand)]
        conditioning = default_recipe(
            args.model,
            job=job,
            msa_mode=args.hallucination_msa_mode,
            profile_mode=args.hallucination_profile_mode,
        )
        defaults.update(
            cycles=1,
            mpnn_samples=2,
            mpnn_draws=max(16, args.mpnn_samples or 0),
            generation_recycles=3,
            cycle_models=["opendde"],
            generation_prediction_seed=args.seed,
            hallucination_preparation_seed=7,
            max_alanine_percentage=1.0,
            high_iptm_threshold=0.7,
            high_plddt_threshold=0.0,
            apo_rmsd_threshold=3.5,
            apo_plddt_threshold=0.7,
            binder_rg_threshold=18.5,
            hallucination_steps=50,
            hallucination_lr=lr,
            hallucination_initialization=mode,
            hallucination_contacts=contacts,
            hallucination_optimizer="sgd",
            hallucination_msa_rows=32 if ligand else 1024,
            hallucination_msa_mode=conditioning["msa_mode"],
            hallucination_profile_mode=conditioning["profile_mode"],
            hallucination_precision="bf16",
            hallucination_recycles=0,
            hallucination_w_inter=1.0,
            hallucination_w_intra=0.5,
            hallucination_w_helix=-0.15,
            hallucination_w_apo=0.0,
            exclude_p=False,
            alanine_bias="off",
        )
        if args.hallucination_initialization in (None, mode):
            defaults["gumbel_scale"] = scale
        if args.model == "mol1" and protein:
            defaults.update(
                hallucination_w_apo=0.5,
                hallucination_msa_mode="query_grad",
                hallucination_profile_mode="position_grad",
            )
        record = {
            "name": PANEL_RECIPE,
            "target_class": "protein" if protein else "small_molecule",
            "schedule": "boltzdesign_ppi",
            "assessment": "post_mpnn",
            "prediction_exact_models": ["esmfold2"],
            "contact_options": {
                "cutoff_inter": 20.0,
                "cutoff_intra": 14.0,
                "topk_inter": 2 if protein else 1,
                "per_pos": protein,
            },
        }
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return record
