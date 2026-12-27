"""Unit tests for partial diffusion coordinate extraction and CLI validation."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import TestCase

from proteinhunters.partial_diffusion import write_partial_diffusion_coords
from proteinhunters.workflows import generate


def _mini_pdb() -> str:
    return (
        "ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 50.00           N\n"
        "ATOM      2  CA  ALA A   1       2.000   2.500   3.500  1.00 50.00           C\n"
        "ATOM      3  C   ALA A   1       3.000   2.000   4.000  1.00 50.00           C\n"
        "ATOM      4  N   GLY A   2       4.000   2.500   4.500  1.00 50.00           N\n"
        "ATOM      5  CA  GLY A   2       5.000   2.000   5.000  1.00 50.00           C\n"
        "TER\n"
        "ATOM      6  N   VAL B   1      10.000  11.000  12.000  1.00 80.00           N\n"
        "ATOM      7  CA  VAL B   1      11.000  11.500  12.500  1.00 80.00           C\n"
        "TER\n"
        "HETATM    8  C1  SAM C   1      20.000  21.000  22.000  1.00 90.00           C\n"
        "END\n"
    )


class PartialDiffusionCoordsTest(TestCase):
    def test_extracts_polymer_and_ligand_atoms(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdb = Path(tmp) / "seed.pdb"
            pdb.write_text(_mini_pdb())
            out = Path(tmp) / "partial_coords.txt"
            doc = {
                "sequences": [
                    {"protein": {"id": "A", "sequence": "AG"}},
                    {"protein": {"id": "B", "sequence": "V"}},
                    {"ligand": {"id": "C", "ccdCodes": ["SAM"]}},
                ]
            }
            meta = write_partial_diffusion_coords(doc, pdb, out)
            self.assertEqual(meta["atoms"], 8)
            self.assertEqual(meta["chains"], ["A", "B", "C"])
            lines = out.read_text().strip().splitlines()
            self.assertEqual(len(lines), 8)
            # Token 0 = A:1, Token 1 = A:2, Token 2 = B:1, -3 = ligand chain C (asym 3)
            self.assertTrue(lines[0].startswith("0 N 1.0000 2.0000 3.0000"))
            self.assertTrue(lines[3].startswith("1 N 4.0000 2.5000 4.5000"))
            self.assertTrue(lines[5].startswith("2 N 10.0000 11.0000 12.0000"))
            self.assertTrue(lines[7].startswith("-3 C1 20.0000 21.0000 22.0000"))

    def test_rejects_missing_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                write_partial_diffusion_coords(
                    {"sequences": [{"protein": {"id": "A", "sequence": "AG"}}]},
                    Path(tmp) / "does-not-exist.pdb",
                    Path(tmp) / "out.txt",
                )

    def test_rejects_too_few_atoms(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdb = Path(tmp) / "tiny.pdb"
            pdb.write_text(
                "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 50.00           C\nEND\n"
            )
            with self.assertRaises(ValueError):
                write_partial_diffusion_coords(
                    {"sequences": [{"protein": {"id": "A", "sequence": "A"}}]},
                    pdb,
                    Path(tmp) / "out.txt",
                )

    def test_cli_parses_partial_diffusion_flags(self):
        parser = generate.build_parser()
        args = parser.parse_args(
            [
                "--model",
                "boltz2",
                "--output",
                "/tmp/out",
                "--target-seq",
                "ACDEFGHIKLMNPQRSTVWY",
                "--binder-length",
                "40",
                "--partial-diffusion-structure",
                "/tmp/seed.cif",
                "--partial-diffusion-t",
                "0.4",
            ]
        )
        self.assertEqual(args.partial_diffusion_structure, Path("/tmp/seed.cif"))
        self.assertAlmostEqual(args.partial_diffusion_t, 0.4)
