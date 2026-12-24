# Release guidance

Before recommending publication, check the intended release commit against
[the release guide](docs/release.md) and the workflows in `.github/workflows/`.
Record which revision you checked and distinguish passed, failed, and skipped
checks. Preserve unrelated work when preparing a release.

## Earlier candidate verification on 2026-12-16

The local verification record for `release/20261216-review-39a85fa3` covers
commit `4c7fe12360a5361d899240aa2db53240eaa9339a`. All 18 local checks passed.
The clean checkout had 809 passing tests and 72 skips before native source
restoration, then 810 passing tests and 71 skips after restoration. The checks
included artifact validation, Python 3.9 wheel and source archive tests, and
offline native source restoration. Later working-tree changes, including the
optional soft-stage learning-rate control, require a refreshed release candidate.

At review time, local `main` remained at `1b2ad2c`. GitHub Actions showed no
push or pull request runs for the candidate. Native conditioning qualification
covered 22 numerical checks and 24 GPU regressions, with six unsupported cases
explicitly skipped. The full prediction/generation GPU matrix and end-to-end
design stability qualification remain pending. Check those results against the intended release SHA.
Keep unrelated benchmark activity separate from release validation.

## Naming and configuration

- Use descriptive `snake_case` names for Python variables and functions and
  `UPPER_SNAKE_CASE` for constants. Prefer `num_chains` over `nC`. Preserve
  established scientific names such as `ipSAE` in public interfaces.
- Prefer `PROTEINHUNTERS_` for new public environment variables. Preserve
  existing names when adding aliases and document which value takes precedence.
- In [the configuration guide](docs/configuration.md), distinguish setup
  settings from runtime overrides. For example, `PH_MPNN_PYTHON` selects the
  interpreter that creates the environment. `MPNN_PYTHON` selects the runtime
  interpreter. These settings serve different purposes.

## Packaging concerns addressed in the candidate

The review findings below are retained for context. Recheck their resolution
against the intended release commit before each publication.

- **Incomplete release commit.** At review time, HEAD (`1b2ad2c`) still declared
  `proteinhunters-universe`. The working tree declared `proteinhunters-cuda`
  and had 46 modified and 31 untracked files before this guide was added.
  In particular, `src/proteinhunters/workflows/generate.py` imported the
  untracked `src/proteinhunters/hallucination_recipes.py`. Verify that the
  release commit includes the intended source, metadata, lockfile, and tests.
  Build from a clean checkout of that commit to catch missing files.
  The release preparation includes a separate candidate commit and clean
  checkout verification. Keep the contributor's original worktree and index
  intact while assembling that candidate. A local working-tree build alone
  does not resolve this concern.
- **Stale artifacts.** The existing `dist/` held four files from the old
  distribution. Build into an empty output directory. Check the name and
  version in both archives against `pyproject.toml` and select only the fresh
  wheel and source archive for upload. Avoid uploading `dist/*` blindly.
  CI now builds into an empty temporary directory and runs
  `python tools/check_release_artifacts.py OUTPUT_DIRECTORY` before installing
  the source archive. Use the same check for manual releases.
- **Local paths in published files.** `tools/benchmark_known_binder_conditioning.py`
  hardcoded a private data directory. Make the data location configurable and
  document the external data dependency. The source archive contained 14
  Python or JSON files referencing the reviewer's local filesystem. Review
  those paths for public disclosure and preserve provenance when redacting
  historical records.
  The benchmark now accepts `--data-root`, required for its inventory stage.
  Dataset prerequisites are documented in `docs/known-binder-conditioning.md`.
  Historical JSON path normalization is recorded with original and published
  file checksums in `docs/release-path-redactions.json`. The artifact checker
  scans Python, JSON, compressed JSON, Markdown, shell, TOML and YAML for host
  paths. The bundled native archive retains its upstream provenance and is
  verified separately by checksum and offline source-restoration tests.

## Verification for future releases

Record the full release candidate commit, interpreter versions, artifact hashes,
and command results with the release. The release guide provides the commands.
Run tests using `python -m pytest` from the source root so that repository tools
are importable. Keep failed attempts and skipped tests visible in the record.
Use a fresh `PROTEINHUNTERS_MSA_CACHE` for release checks. Synthetic workflow
fixtures that do not exercise MSA search must select `--msa-mode single` or
provide a search fixture; an existing cache can hide an unintended dependency
on the native search executable.

Check the clean source checkout and the extracted source archive. Install the
fresh wheel in a separate environment and smoke-test its commands. Restore the
bundled native source offline and verify its exact pin. Report the GitHub CI
matrix and GPU checks separately from local CPU checks. Local success does not
establish that unexecuted CI or GPU checks passed.

Changes to binder query/profile conditioning also require the opt-in regressions
in `tests/test_gradient_conditioning_gpu.py` after rebuilding the native workers.
The release guide documents the GPU and candidate-binary variables. A CPU run
skips those cases and cannot establish their success. Preserve archived recipe
results when correcting a worker, and record the exact worker hashes used by
replacement comparisons.

Include prepared feature fingerprints in matched experiments. A qualified worker
does not qualify a cache produced by a different featurizer. Re-prepare the
original inputs at the same feature seed and MSA depth, compare tensor values,
and retain both provenance records. Use current features when model inputs have
changed; preserve and exclude incompatible archived runs from confirmation.
Document any compatibility exception by its exact fields and consumers.

Before changing a model's preferred hallucination recipe or precision default,
qualify both gradient behavior and resulting designs. A lower cross-precision
gradient cosine alone is not a failure, and a high cosine alone is insufficient
evidence of design quality. Follow the matched repeat, ordinary-input refolding,
post-MPNN AF3 and structural comparison requirements in the release guide.
Preserve discordant outcomes and investigate lost passing designs before
promoting a default. Planning tests and queued experiments are not completed
end-to-end qualification.

Changes to preset assessment must also run `tests/test_panel_assessment.py`.
Verify the actual designer/assessor model identities, feature preparation and
prediction seeds, fixed interface, MPNN draw/rank budget, holo/apo prediction
budgets, threshold boundaries and both compactness measurements. Keep CPU fixture
tests separate from real GPU workflow reproduction. A skipped apo assessment or
nonfinite metric cannot qualify a matched post-MPNN candidate.
Match prediction precision separately from gradient precision. The current
matched screen uses FP32 for full ESMFold2 scaffold prediction and mixed
precision for ESMFold2-Fast and AF3 assessment. Preserve explicit `--exact`
overrides and record each prediction worker's resolved precision in provenance.
