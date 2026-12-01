"""--cycle-template: the previous cycle's winner, handed back as a template.

The risk this feature carries is self-confirmation - tell a model what the structure was
and it can report high confidence for it. These tests pin the two properties that keep it
honest: it only ever touches the BINDER chain of the SEARCH job, and a template that
cannot be built degrades to the plain search instead of failing the design.
"""

import copy
import json
import pathlib

import pytest

from proteinhunters.workflows.generate import with_binder_template


def _pdb(n=6, chain="A", gap=3.8):
    lines = [
        f"ATOM  {i + 1:5d}  CA  ALA {chain}{i + 1:4d}    "
        f"{i * gap:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00"
        for i in range(n)
    ]
    return "\n".join(lines) + "\nEND\n"


def _job(binder_len=6):
    return {
        "name": "j",
        "dialect": "alphafold3",
        "version": 1,
        "modelSeeds": [7],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": "A" * binder_len,
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            },
            {
                "protein": {
                    "id": "B",
                    "sequence": "MKV" * 8,
                    "unpairedMsa": ">q\nMKV\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            },
        ],
    }


def test_the_binder_chain_gets_the_template(tmp_path):
    cif = tmp_path / "holo.pdb"
    cif.write_text(_pdb(6))
    out = with_binder_template(_job(6), cif)
    binder = out["sequences"][0]["protein"]
    assert len(binder["templates"]) == 1
    entry = binder["templates"][0]
    assert set(entry) == {"mmcif", "queryIndices", "templateIndices"}
    assert entry["queryIndices"] == list(range(6))
    assert entry["templateIndices"] == list(range(6))
    assert "data_" in entry["mmcif"] and "_atom_site." in entry["mmcif"]


def test_the_target_chain_is_never_touched(tmp_path):
    """A template on the target would change what the design is scored against."""
    cif = tmp_path / "holo.pdb"
    cif.write_text(_pdb(6))
    job = _job(6)
    out = with_binder_template(job, cif)
    assert out["sequences"][1]["protein"]["templates"] == []
    assert (
        out["sequences"][1]["protein"]["sequence"]
        == job["sequences"][1]["protein"]["sequence"]
    )


def test_the_caller_s_job_is_not_mutated(tmp_path):
    """one_design reuses the same job every cycle; mutating it would make the template
    accumulate across cycles instead of being replaced."""
    cif = tmp_path / "holo.pdb"
    cif.write_text(_pdb(6))
    job = _job(6)
    before = copy.deepcopy(job)
    with_binder_template(job, cif)
    assert job == before


def test_an_unreadable_structure_degrades_to_the_plain_search(tmp_path):
    """A missing template must cost a search aid, never the design."""
    job = _job(6)
    assert with_binder_template(job, tmp_path / "absent.cif") == job
    broken = tmp_path / "broken.cif"
    broken.write_text("not a structure at all")
    assert with_binder_template(job, broken) == job


def test_a_structure_with_no_binder_chain_degrades(tmp_path):
    cif = tmp_path / "target_only.pdb"
    cif.write_text(_pdb(6, chain="B"))
    job = _job(6)
    assert with_binder_template(job, cif) == job


def test_the_mapping_never_runs_past_the_shorter_of_the_two(tmp_path):
    """The template chain and the designed sequence can differ in length; an index past
    either end would be an out-of-range residue mapping."""
    cif = tmp_path / "holo.pdb"
    cif.write_text(_pdb(10))
    out = with_binder_template(_job(6), cif)
    entry = out["sequences"][0]["protein"]["templates"][0]
    assert len(entry["queryIndices"]) == 6
    cif2 = tmp_path / "short.pdb"
    cif2.write_text(_pdb(3))
    entry2 = with_binder_template(_job(6), cif2)["sequences"][0]["protein"][
        "templates"
    ][0]
    assert len(entry2["queryIndices"]) == 3


def test_the_result_is_a_valid_job_document(tmp_path):
    """It is handed straight to the featuriser, so it must still serialise."""
    cif = tmp_path / "holo.pdb"
    cif.write_text(_pdb(6))
    out = with_binder_template(_job(6), cif)
    assert json.loads(json.dumps(out)) == out


def test_a_nucleic_binder_is_left_alone(tmp_path):
    """Only a protein binder chain takes a template here; a duplex would need both
    strands and a different mapping, which is not implemented."""
    cif = tmp_path / "holo.pdb"
    cif.write_text(_pdb(6))
    job = _job(6)
    job["sequences"][0] = {"dna": {"id": "A", "sequence": "ACGTAC"}}
    assert with_binder_template(job, cif) == job


ROOT = pathlib.Path(__file__).resolve().parent.parent
TARGET_JOB = ROOT / "tests/fixtures/template-target.json"
TARGET_CIF = ROOT / "tests/fixtures/template-target.pdb"


def _target_job():
    return json.loads(TARGET_JOB.read_text())


def _target_chain(job, cid):
    for entity in job["sequences"]:
        kind = next(iter(entity))
        if entity[kind].get("id") == cid:
            return entity[kind]
    return None


def test_target_template_lands_on_the_target_not_the_binder():
    from proteinhunters.workflows.generate import with_target_template

    out = with_target_template(_target_job(), TARGET_CIF)
    assert not _target_chain(out, "A").get("templates")
    assert len(_target_chain(out, "B")["templates"]) == 1


def test_target_template_indices_stay_inside_both_sequences():
    from proteinhunters.workflows.generate import with_target_template

    target = _target_chain(with_target_template(_target_job(), TARGET_CIF), "B")
    template = target["templates"][0]
    assert template["queryIndices"] == template["templateIndices"]
    assert len(template["queryIndices"]) <= len(target["sequence"])
    assert max(template["queryIndices"]) < len(target["sequence"])


def test_target_template_does_not_mutate_the_input_target_job():
    from proteinhunters.workflows.generate import with_target_template

    job = _target_job()
    with_target_template(job, TARGET_CIF)
    assert not _target_chain(job, "B").get("templates")


def test_target_template_refuses_an_unknown_target_chain():
    """Explicitly requested, so it must fail loudly - unlike --cycle-template."""
    from proteinhunters.workflows.generate import with_target_template

    with pytest.raises(ValueError, match="No target protein chain"):
        with_target_template(_target_job(), TARGET_CIF, chain="Z")


def test_target_template_refuses_an_unreadable_structure(tmp_path):
    from proteinhunters.workflows.generate import with_target_template

    bad = tmp_path / "not.cif"
    bad.write_text("this is not an mmCIF")
    with pytest.raises(ValueError, match="expected block header"):
        with_target_template(
            _target_job()
            if TARGET_JOB.is_file()
            else {
                "sequences": [
                    {"protein": {"id": "A", "sequence": "AAA"}},
                    {"protein": {"id": "B", "sequence": "MKV"}},
                ]
            },
            bad,
        )


@pytest.mark.parametrize(
    "model,why",
    [
        ("boltz2", "dropped silently"),
        ("chai1", "unverified"),
        ("esmfold2", "unsupported"),
    ],
)
def test_a_target_template_is_refused_where_it_would_not_reach_the_worker(
    model, why, tmp_path
):
    """--target-template must never hand a model a template it will quietly ignore.

    The refusal is raised while validating the chains, before the featuriser binary is
    invoked, so a dummy binary path is enough to reach it.
    """
    from proteinhunters.featurization import prepare_protein_design
    from proteinhunters.workflows.generate import with_target_template

    job = tmp_path / "job.json"
    job.write_text(json.dumps(with_target_template(_target_job(), TARGET_CIF)))
    extra = {}
    if model == "esmfold2":
        (tmp_path / "bundle").mkdir(exist_ok=True)
        extra["fold_bundle"] = tmp_path / "bundle"
    with pytest.raises(ValueError, match=why):
        prepare_protein_design(
            job,
            tmp_path / "out",
            binary=tmp_path / "nonexistent",
            seed=7,
            model=model,
            **extra,
        )


def test_the_same_job_without_a_template_passes_the_chain_checks(tmp_path):
    """Pins that the refusals above are about the TEMPLATE, not the job shape."""
    from proteinhunters.featurization import prepare_protein_design

    job = tmp_path / "plain.json"
    job.write_text(json.dumps(_target_job()))

    with pytest.raises(FileNotFoundError):
        prepare_protein_design(
            job,
            tmp_path / "out",
            binary=tmp_path / "nonexistent",
            seed=7,
            model="boltz2",
        )


def _complex_target_file(tmp_path, target_id="B"):
    import gemmi

    binder = gemmi.read_pdb_string(_pdb(6))
    target = gemmi.read_structure(str(TARGET_CIF))
    target[0]["B"].name = target_id
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    model.add_chain(binder[0]["A"].clone())
    model.add_chain(target[0][target_id].clone())
    structure.add_model(model)
    path = tmp_path / "complex.pdb"
    structure.write_pdb(str(path))
    return path


def test_target_template_from_complex_contains_only_the_selected_target(tmp_path):
    import gemmi

    from proteinhunters.workflows.generate import with_target_template

    # The native entity-template reader uses the first source chain. Keeping A
    # ahead of B would silently condition the target on the binder's geometry.
    source = _complex_target_file(tmp_path)
    job = _target_job()
    result = with_target_template(job, source)
    entry = _target_chain(result, "B")["templates"][0]
    selected = gemmi.make_structure_from_block(
        gemmi.cif.read_string(entry["mmcif"]).sole_block()
    )
    assert [c.name for c in selected[0]] == ["B"]
    assert gemmi.one_letter_code([r.name for r in selected[0]["B"]]) == "GGGGGGGG"
    assert [r["CA"][0].pos.x for r in selected[0]["B"]] == pytest.approx(
        [3.8 * i for i in range(1, 9)]
    )
    assert job == _target_job()


def test_missing_target_in_multichain_template_is_not_guessed(tmp_path):
    from proteinhunters.workflows.generate import with_target_template

    with pytest.raises(ValueError, match="absent from the multichain template"):
        with_target_template(
            _target_job(), _complex_target_file(tmp_path, target_id="C")
        )
