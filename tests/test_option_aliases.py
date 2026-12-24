"""Friendlier option names are aliases: same setting, no old name or abbreviation changes."""

import pytest

from proteinhunters.workflows import generate
from proteinhunters.workflows.generate import OPTION_ALIASES, build_parser

REQUIRED = ["--model", "boltz2", "--output", "out"]
SAMPLE = {int: "3", float: "0.5", str: "sample"}


def sample_value(action):
    if action.nargs == 0:
        return []
    if action.choices:
        return [str(next(iter(action.choices)))]
    return [SAMPLE[action.type or str]]


def parse(parser, flag, action):
    return parser.parse_args(REQUIRED + [flag, *sample_value(action)])


def pairs():
    return [(old, new) for old, news in OPTION_ALIASES.items() for new in news]


def test_the_table_is_not_empty_and_names_real_options():
    parser = build_parser()
    assert len(pairs()) >= 20 and "--designs" in OPTION_ALIASES
    for old in OPTION_ALIASES:
        assert old in parser._option_string_actions, old


@pytest.mark.parametrize("old,new", pairs())
def test_an_alias_sets_the_same_value_as_the_old_name(old, new):
    parser = build_parser()
    action = parser._option_string_actions[old]
    assert parser._option_string_actions[new] is action
    assert vars(parse(parser, new, action)) == vars(parse(parser, old, action))


def test_no_alias_is_used_twice_or_shadows_an_old_name():
    parser = build_parser()
    names = [new for _, new in pairs()]
    assert len(names) == len(set(names))
    original = {s for a in parser._actions for s in a.option_strings} - set(names)
    assert not original & set(names)
    assert set(names) <= set(parser._option_string_actions)


def test_old_abbreviations_still_mean_the_same_option():
    """argparse counts option strings, so an old name beside its own alias is ambiguous too."""
    parser = build_parser()
    aliases = {new for _, new in pairs()}
    names = list(parser._option_string_actions)
    old_names = [n for n in names if n.startswith("--") and n not in aliases]
    for name in old_names:
        for end in range(3, len(name)):
            prefix = name[:end]
            if sum(n.startswith(prefix) for n in old_names) != 1:
                continue
            assert [n for n in names if n.startswith(prefix)] == [name], prefix


def test_help_all_lists_the_friendly_name_beside_the_old_one(capsys):
    with pytest.raises(SystemExit):
        generate.main(["--help-all"])
    text = capsys.readouterr().out
    assert "--designs" in text and "--num-designs" in text
