"""Freeze ten experimental antibody controls and matched framework/full MSAs.

Requires the antibody extra and HMMER. Structural coordinates are assessment
references only. Each scFv domain is searched separately; homologs are unpaired
and interleaved, never paired arbitrarily across VH and VL.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import gemmi

from proteinhunters.antibody import detect_domains
from proteinhunters.framework_msa import aligned_records, framework_alignment, render
from proteinhunters.layout import defaults
from proteinhunters.msa import DEFAULT_CACHE, MSASearch, validate_a3m
from tools.audit_vhh_controls import add_alignment
from tools.validate_gpu import save_report

PANEL = (
    ("1RI8", "1", "A", "vhh"),
    ("3K1K", "2", "D", "vhh"),
    ("5MZV", "4", "D", "vhh"),
    ("4KRL", "1", "A", "vhh"),
    ("1ZVH", "2", "B", "vhh"),
    ("1QOK", "1", "A", "scfv"),
    ("5JYL", "2", "B", "scfv"),
    ("2GHW", "2", "B", "scfv"),
    ("1X9Q", "1", "A", "scfv"),
    ("1NQB", "1", "A", "scfv"),
)


def annotation(sequence):
    domains, reason = detect_domains(sequence)
    if reason:
        raise ValueError(reason)
    regions = {
        "whole": list(range(len(sequence))),
        "framework": [],
        "cdr": [],
        "domain": [],
    }
    for i, domain in enumerate(domains, 1):
        start = domain["query_start"]
        positions = set(range(start, start + domain["residues"]))
        cdr = {p - 1 for a, b in domain["cdrs"].values() for p in range(a, b + 1)}
        assert cdr <= positions
        fw = positions - cdr
        regions[f"d{i}_framework"] = sorted(fw)
        regions[f"d{i}_cdr"] = sorted(cdr)
        for name, values in (("framework", fw), ("cdr", cdr), ("domain", positions)):
            regions[name].extend(sorted(values))
        domain["start"], domain["end"] = start, start + domain["residues"]
    regions["extensions"] = sorted(set(regions["whole"]) - set(regions["domain"]))
    return {
        "regions": regions,
        "domains": domains,
        "definition": "IMGT, zero-based masks; scFv linker excluded from framework",
    }


def extract(path, entity_id, label_chain, kind):
    block = gemmi.cif.read(str(path)).sole_block()
    st = gemmi.make_structure_from_block(block)
    entity = next(e for e in st.entities if e.name == entity_id)
    full = gemmi.one_letter_code(entity.full_sequence)
    assert set(full) <= set("ACDEFGHIKLMNPQRSTVWY")
    ann = annotation(full)
    assert len(ann["domains"]) == (1 if kind == "vhh" else 2)
    start = ann["domains"][0]["start"]
    end = ann["domains"][-1]["end"]
    sequence = full[start:end]  # Preserve the deposited interdomain linker.
    ann = annotation(sequence)
    indices, ca = [], []
    for chain in st[0]:
        for residue in chain:
            if residue.subchain != label_chain or residue.label_seq is None:
                continue
            position = residue.label_seq - 1 - start
            if not 0 <= position < len(sequence):
                continue
            atom = residue.find_atom("CA", "*")
            if not atom:
                continue
            aa = gemmi.find_tabulated_residue(residue.name).one_letter_code.upper()
            if aa != sequence[position]:
                raise ValueError("Experimental sequence/coordinate mismatch")
            if position in indices:  # Use one conformer per site.
                continue
            indices.append(position)
            ca.append([atom.pos.x, atom.pos.y, atom.pos.z])
    assert len(indices) > len(sequence) * 0.75
    return {
        "name": path.stem.lower(),
        "category": kind,
        "sequence": sequence,
        "annotation": ann,
        "target": None,
        "reference": {
            "pdb": path.stem,
            "label_chain": label_chain,
            "entity_id": entity_id,
            "source_url": "https://files.rcsb.org/download/" + path.name,
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "trim_start": start,
            "trim_end": end,
            "indices": indices,
            "ca": ca,
        },
    }


def search_alignment(case, search, output, max_rows=1024):
    sequence = case["sequence"]
    groups, provenance = [], []
    for i, domain in enumerate(case["annotation"]["domains"]):
        start, end = domain["start"], domain["end"]
        query = sequence[start:end]
        text, info = search.fetch(query, output / f"domain-{i + 1}")
        rows = aligned_records(text, query)[1:]
        groups.append(
            [
                [header, "-" * start + row + "-" * (len(sequence) - end)]
                for header, row in rows
            ]
        )
        provenance.append({**info, "domain_start": start, "domain_end": end})
    # A shared row cap must not silently discard the second domain's evidence.
    rows = [[">query", sequence]]
    for index in range(max(len(group) for group in groups)):
        for group in groups:
            if index < len(group) and len(rows) < max_rows:
                rows.append(group[index])
        if len(rows) >= max_rows:
            break
    full = render(rows)
    validate_a3m(full, sequence)
    fw = framework_alignment(full, sequence, case["annotation"]["regions"]["framework"])
    case["alignments"] = {"single": "", "framework": fw, "full": full}
    case["msa_provenance"] = {
        "domains": provenance,
        "rows": len(rows),
        "insertions": "Removed in both aligned conditions",
        "scfv_pairing": "None; interleaved domain-specific homologs with gaps in the other domain",
        "sha256": {
            mode: hashlib.sha256(text.encode()).hexdigest()
            for mode, text in case["alignments"].items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--msa-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--with-design-fixtures", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    structures = args.output / "structures"
    structures.mkdir()
    search = MSASearch(defaults()["msa_search_binary"], cache=args.msa_cache)
    cases = []
    for pdb, entity, chain, kind in PANEL:
        path = structures / (pdb + ".cif")
        with urlopen(
            "https://files.rcsb.org/download/" + path.name, timeout=90
        ) as response:
            path.write_bytes(response.read())
        case = extract(path, entity, chain, kind)
        if pdb == "1NQB":
            case["assembly_note"] = (
                "Linkerless triabody subunit; assess domain frameworks separately from isolated-chain interdomain arrangement"
            )
        search_alignment(case, search, args.output / "search" / case["name"])
        cases.append(case)
        save_report(args.output / "fixtures.json", {"controls": cases})
        print(
            f"READY {case['name']} {kind}: {len(case['sequence'])} residues, {case['msa_provenance']['rows']} rows",
            flush=True,
        )
    if len({case["sequence"] for case in cases}) != 10:
        raise ValueError("Ten distinct control sequences required")
    save_report(
        args.output / "fixtures.json",
        {
            "schema_version": 1,
            "scope": "Ten known experimental antibody constructs; no templates; not a held-out benchmark",
            "controls": cases,
        },
    )
    if args.with_design_fixtures:
        source = Path(__file__).resolve().parents[1] / "examples/vhh-controls.json"
        previous = {c["name"]: c for c in json.loads(source.read_text())["controls"]}
        parent = copy.deepcopy(previous["example-parent-full-apo"])
        parent.update(name="example-pdl1", category="design_scaffold", target=None)
        parent["annotation"] = annotation(parent["sequence"])
        search_alignment(parent, search, args.output / "design-search")
        design_cases = []
        for case, target_name in (
            (parent, "pdl1-apo"),
            (copy.deepcopy(cases[0]), "lysozyme-apo"),
        ):
            target = {"sequence": previous[target_name]["sequence"]}
            add_alignment(
                target, search, args.output / "design-target-search" / target_name, 1024
            )
            case["target"] = target["sequence"]
            case["target_msa"] = target["unpaired_msa"]
            case["target_msa_provenance"] = target["msa_provenance"]
            design_cases.append(case)
        scfv = copy.deepcopy(next(case for case in cases if case["name"] == "5jyl"))
        structure = gemmi.read_structure(str(structures / "5JYL.cif"))
        entity = next(entity for entity in structure.entities if entity.name == "1")
        target = {"sequence": gemmi.one_letter_code(entity.full_sequence)}
        add_alignment(target, search, args.output / "design-target-search/5jyl", 1024)
        scfv.update(
            target=target["sequence"],
            target_msa=target["unpaired_msa"],
            target_msa_provenance=target["msa_provenance"],
        )
        design_cases.append(scfv)
        save_report(
            args.output / "design-fixtures.json",
            {
                "scope": "Matched CDR-only generation; two VHHs and one scFv; target MSAs constant across conditions",
                "controls": design_cases,
            },
        )


if __name__ == "__main__":
    main()
