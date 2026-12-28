"""The README must not describe options, examples or files that do not exist.

Options are checked against the real argparse parsers, example names against
the real example runner, and relative links against the checkout. Each check
is a function of the README text so the tests below can feed it a corrupted
copy and show that it fails.
"""

import importlib.util
import re
import shlex
from pathlib import Path

from proteinhunters import doctor
from proteinhunters.workflows import predict
from proteinhunters.workflows.generate import COMMON_OPTIONS, build_parser

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
SKILL = ROOT / "skills" / "proteinhunters-cuda" / "SKILL.md"

# Options the README names that belong to neither proteinhunters-generate nor
# proteinhunters-predict. Keep this list minimal and justify every entry.
OTHER_TOOL_OPTIONS = {
    # examples/run_proteinhunters.py has its own parser: the README tells
    # users to preview an example without a GPU with this flag.
    "--dry-run",
    # proteinhunters-doctor (src/proteinhunters/doctor.py) owns this flag; the
    # README points users at it for the model support gates.
    "--list-models",
}


def _readme_text():
    return README.read_text(encoding="utf-8")


def _runner_examples():
    spec = importlib.util.spec_from_file_location(
        "run_proteinhunters", ROOT / "examples" / "run_proteinhunters.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return set(module.EXAMPLES)


def _predict_parser():
    """The real proteinhunters-predict parser."""
    return predict.build_parser()


def _parser_options(parser):
    return {
        option
        for action in parser._actions
        for option in action.option_strings
        if option.startswith("--")
    }


def _known_options():
    return (
        _parser_options(build_parser())
        | _parser_options(_predict_parser())
        | _parser_options(doctor.build_parser())
        | OTHER_TOOL_OPTIONS
    )


def readme_options(text):
    """Every --option written inside an inline or fenced code span."""
    options = set()
    for span in re.findall(r"`([^`\n]+)`", text):
        options.update(re.findall(r"(?<![\w-])(--[A-Za-z0-9][A-Za-z0-9_-]*)", span))
    return options


def unknown_options(text):
    return sorted(readme_options(text) - _known_options())


def design_table_examples(text):
    """Example names in the last column of the README design table."""
    names = set()
    in_table = False
    for line in text.splitlines():
        if line.startswith("| Design |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            last_cell = line.strip().strip("|").split("|")[-1]
            names.update(re.findall(r"`([^`]+)`", last_cell))
    return names


def missing_examples(text):
    return sorted(design_table_examples(text) - _runner_examples())


def relative_link_targets(text):
    targets = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):
            continue  # https:, mailto:, ...
        path = target.split("#", 1)[0]
        if path:  # a bare #anchor stays on this page
            targets.append(path)
    return targets


def broken_links(text, *, base=ROOT):
    return sorted({t for t in relative_link_targets(text) if not (base / t).exists()})


def test_every_readme_option_exists():
    assert unknown_options(_readme_text()) == []


def test_the_option_check_reads_the_readme_and_the_parsers():
    options = readme_options(_readme_text())
    assert {"--workflow", "--model", "--target-seq", "--dry-run"} <= options
    assert "--workflow" in _parser_options(build_parser())
    assert "--model" in _parser_options(_predict_parser())


def test_every_design_table_example_exists():
    assert missing_examples(_readme_text()) == []


def test_the_design_table_is_found():
    names = design_table_examples(_readme_text())
    assert {"protein_binder", "cyclic", "refine_binder"} <= names


def test_every_relative_readme_link_exists():
    assert broken_links(_readme_text()) == []


def test_relative_links_are_found():
    targets = relative_link_targets(_readme_text())
    assert "docs/configuration.md" in targets
    assert not any(t.startswith("http") for t in targets)


def test_a_bogus_option_is_reported():
    text = _readme_text() + "\nUse `--no-such-option 3` to go faster.\n"
    assert unknown_options(text) == ["--no-such-option"]


def test_a_bogus_example_is_reported():
    text = _readme_text().replace("`protein_binder`", "`no_such_example`", 1)
    assert missing_examples(text) == ["no_such_example"]


def test_a_broken_link_is_reported():
    text = _readme_text() + "\nSee [gone](docs/no-such-file.md#top).\n"
    assert broken_links(text) == ["docs/no-such-file.md"]


def fenced_generate_commands(text):
    """Every `proteinhunters-generate ...` command in a fenced block, as an argument list."""
    commands = []
    for block in re.findall(r"```sh\n(.*?)```", text, re.S):
        joined = re.sub(r"\\\n\s*", " ", block)
        for line in joined.splitlines():
            line = line.strip()
            if line.startswith("proteinhunters-generate "):
                expanded = line.replace('"$TARGET"', "ACDEFGHIKLMNPQ").replace(
                    '"$VHH"', "ACDEFGHIKLMNPQ"
                )
                commands.append(shlex.split(expanded)[1:])
    return commands


def unparsable_commands(text):
    """Commands the real generate parser rejects, with its error message."""
    failures = []
    for arguments in fenced_generate_commands(text):
        parser = build_parser()
        errors = []
        parser.error = lambda message, errors=errors: (
            errors.append(message) or (_ for _ in ()).throw(SystemExit(2))
        )
        try:
            parser.parse_args(arguments)
        except SystemExit:
            failures.append((" ".join(arguments), errors[0] if errors else "exit"))
    return failures


def test_every_fenced_generate_command_parses():
    assert unparsable_commands(_readme_text()) == []


def test_the_fenced_commands_are_found():
    assert len(fenced_generate_commands(_readme_text())) >= 3


def test_a_fenced_command_with_a_bogus_value_is_reported():
    bad = "```sh\nproteinhunters-generate --model boltz2 --workflow nonsense --output x --target-seq AAA\n```\n"
    assert unparsable_commands(bad)


def options_at_a_glance(text):
    """Every --option named in the README 'Options at a glance' table."""
    options = set()
    in_table = False
    for line in text.splitlines():
        if line.startswith("| Choice | Option |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            cells = line.strip().strip("|").split("|")
            if len(cells) >= 2:
                options.update(
                    re.findall(r"(?<![\w-])(--[A-Za-z0-9][A-Za-z0-9_-]*)", cells[1])
                )
    return options


def test_options_at_a_glance_are_all_shown_by_short_help():
    shown = options_at_a_glance(_readme_text())
    assert {"--workflow", "--model", "--mpnn-samples", "--hallucination-lr"} <= shown
    assert sorted(shown - COMMON_OPTIONS) == []


def test_skill_guide_options_links_and_commands_are_valid():
    text = SKILL.read_text(encoding="utf-8")
    assert unknown_options(text) == []
    assert broken_links(text, base=SKILL.parent) == []
    assert len(fenced_generate_commands(text)) >= 3
    assert unparsable_commands(text) == []


def test_every_relative_docs_link_exists():
    broken = {}
    for doc in sorted((ROOT / "docs").glob("*.md")):
        missing = broken_links(doc.read_text(encoding="utf-8"), base=doc.parent)
        if missing:
            broken[doc.name] = missing
    assert broken == {}
