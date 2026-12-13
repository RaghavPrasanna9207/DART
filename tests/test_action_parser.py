"""Characterizes env/action_parser.py: LLM output -> validated action dict."""

import pytest

from env.action_parser import (
    ALLOWED_DRUGS,
    ALLOWED_TYPES,
    ParsedAction,
    _extract_first_json_object,
    _heuristic_action_from_text,
    parse_action,
    safe_action,
)

# Inputs a weak LM might emit. safe_action() has to survive all of them.
WEIRD_INPUTS = [
    None,
    "",
    "   ",
    42,
    3.5,
    True,
    [],
    {},
    ["start", "metformin"],
    "null",
    "[]",
    '{"type": null}',
    '{"type": "start"}',
    '{"type": "start", "drug": null}',
    '{"type": "start", "drug": "metformin", "dose": "a lot"}',
    '{"type": "switch"}',
    "{broken json",
    "```json\n{nope}\n```",
    "I am not sure what to do this week.",
    "stop insulin immediately",
]


def test_allowed_sets_are_the_documented_vocabulary():
    assert ALLOWED_TYPES == {"noop", "start", "add", "stop", "switch", "dose_adjust"}
    assert "metformin" in ALLOWED_DRUGS
    assert "none" in ALLOWED_DRUGS
    assert "aspirin" not in ALLOWED_DRUGS


def test_valid_dict_passes_through_with_fields_normalized():
    pa = parse_action({"type": "  START ", "drug": "Metformin", "dose": 0.5, "lifestyle": 0.7})
    assert isinstance(pa, ParsedAction)
    assert pa.ok is True
    assert pa.error is None
    assert pa.action == {"type": "start", "drug": "metformin", "dose": 0.5, "lifestyle": 0.7}


def test_json_string_parses():
    pa = parse_action('{"type": "add", "drug": "glp1", "dose": 0.75, "lifestyle": 0.6}')
    assert pa.ok is True
    assert pa.action == {"type": "add", "drug": "glp1", "dose": 0.75, "lifestyle": 0.6}


def test_fenced_json_block_parses():
    raw = '```json\n{"type": "start", "drug": "metformin", "dose": 0.5}\n```'
    pa = parse_action(raw)
    assert pa.ok is True
    assert pa.action == {"type": "start", "drug": "metformin", "dose": 0.5}


def test_json_object_embedded_in_prose_parses():
    pa = parse_action('I suggest {"type": "add", "drug": "sglt2"} for this week.')
    assert pa.ok is True
    assert pa.action == {"type": "add", "drug": "sglt2", "dose": 1.0}


def test_invalid_type_is_rejected_and_falls_back_to_noop():
    pa = parse_action({"type": "frobnicate", "drug": "metformin"})
    assert pa.ok is False
    assert pa.error == "invalid_type"
    assert pa.action == {"type": "noop"}


def test_unknown_drug_is_rejected():
    pa = parse_action({"type": "start", "drug": "aspirin", "dose": 0.5})
    assert pa.ok is False
    assert pa.error == "invalid_drug"
    assert pa.action == {"type": "noop"}


def test_switch_without_to_drug_is_rejected():
    pa = parse_action({"type": "switch", "from_drug": "metformin"})
    assert pa.ok is False
    assert pa.error == "invalid_switch"
    assert pa.action == {"type": "noop"}


def test_switch_with_unknown_drug_is_rejected():
    pa = parse_action({"type": "switch", "from_drug": "metformin", "to_drug": "aspirin"})
    assert pa.ok is False
    assert pa.error == "invalid_switch"


def test_switch_without_from_drug_is_accepted_as_a_switch_from_none():
    # Asymmetric on purpose or not: a missing to_drug is rejected (td == "none" is
    # checked) but a missing from_drug is only defaulted, because "none" is a member
    # of ALLOWED_DRUGS. See action_parser.py:165.
    pa = parse_action({"type": "switch", "to_drug": "glp1"})
    assert pa.ok is True
    assert pa.action == {"type": "switch", "from_drug": "none", "to_drug": "glp1", "dose": 1.0}


def test_doses_are_clamped_into_the_unit_interval():
    high = parse_action({"type": "start", "drug": "metformin", "dose": 5.0})
    low = parse_action({"type": "start", "drug": "metformin", "dose": -1.0})
    assert high.ok is True and high.action["dose"] == 1.0
    assert low.ok is True and low.action["dose"] == 0.0


def test_lifestyle_is_clamped_into_the_unit_interval():
    high = parse_action({"type": "noop", "lifestyle": 3.0})
    low = parse_action({"type": "noop", "lifestyle": -0.2})
    assert high.action["lifestyle"] == 1.0
    assert low.action["lifestyle"] == 0.0


def test_unparseable_dose_falls_back_to_full_dose():
    pa = parse_action({"type": "start", "drug": "metformin", "dose": "a lot"})
    assert pa.ok is True
    assert pa.action["dose"] == 1.0


def test_stop_keeps_the_drug_but_carries_no_dose():
    pa = parse_action({"type": "stop", "drug": "insulin", "dose": 0.4})
    assert pa.ok is True
    assert pa.action == {"type": "stop", "drug": "insulin"}


def test_rationale_is_truncated_to_500_characters():
    pa = parse_action({"type": "noop", "rationale": "x" * 900})
    assert len(pa.action["rationale"]) == 500


def test_prose_is_recovered_by_the_heuristic_path():
    pa = parse_action("start metformin")
    assert pa.ok is True
    assert pa.action == {"type": "start", "drug": "metformin", "dose": 1.0}


def test_heuristic_reads_an_explicit_dose_and_lifestyle_out_of_prose():
    pa = parse_action("add glp1 at dose 0.6 with lifestyle 0.8")
    assert pa.ok is True
    assert pa.action == {"type": "add", "drug": "glp1", "dose": 0.6, "lifestyle": 0.8}


def test_prose_naming_only_a_drug_is_read_as_starting_it():
    pa = parse_action("metformin seems reasonable")
    assert pa.ok is True
    assert pa.action == {"type": "start", "drug": "metformin", "dose": 1.0}


def test_prose_with_no_recognizable_intent_is_reported_as_a_parse_failure():
    # Text naming neither an action nor a drug is unreadable, so ok must be False.
    # Reporting it as a successful noop made parse_ok_rate count junk as valid JSON.
    pa = parse_action("!!! ??? ...")
    assert pa.ok is False
    assert pa.action == {"type": "noop"}


def test_an_explicitly_held_regimen_is_a_successful_noop():
    for text in ("noop", "hold the current regimen", "monitor for now"):
        pa = parse_action(text)
        assert pa.ok is True, text
        assert pa.action["type"] == "noop", text


def test_empty_and_non_object_input_is_rejected_with_a_noop():
    empty = parse_action("")
    assert empty.ok is False
    assert empty.error.startswith("json_parse_error:")
    assert empty.action == {"type": "noop"}

    for raw in (None, 42, ["start"]):
        pa = parse_action(raw)
        assert pa.ok is False
        assert pa.error == "action_not_object"
        assert pa.action == {"type": "noop"}


def test_parse_action_keeps_the_original_input_on_raw():
    raw = '{"type": "noop"}'
    assert parse_action(raw).raw == raw
    assert parse_action("garbage ???").raw == "garbage ???"


def test_safe_action_never_raises_and_never_returns_an_invalid_action():
    for raw in WEIRD_INPUTS:
        action, info = safe_action(raw)
        assert isinstance(action, dict)
        assert action["type"] in ALLOWED_TYPES
        assert set(info) == {"ok", "error"}
        assert isinstance(info["ok"], bool)
        # Re-parsing an already-safe action must succeed and be a fixed point.
        again = parse_action(action)
        assert again.ok is True, f"{raw!r} produced an action that will not re-parse"
        assert again.action == action


def test_extract_first_json_object_handles_nested_braces():
    text = 'noise {"type": "start", "meta": {"a": {"b": 1}}} more noise'
    assert _extract_first_json_object(text) == '{"type": "start", "meta": {"a": {"b": 1}}}'


def test_extract_first_json_object_ignores_braces_inside_string_literals():
    text = '{"rationale": "taper { then stop }"} trailing'
    assert _extract_first_json_object(text) == '{"rationale": "taper { then stop }"}'


def test_extract_first_json_object_ignores_escaped_quotes_inside_string_literals():
    text = '{"rationale": "he said \\"{\\" loudly"}'
    assert _extract_first_json_object(text) == text


def test_extract_first_json_object_returns_none_when_there_is_nothing_balanced():
    assert _extract_first_json_object("no braces here") is None
    assert _extract_first_json_object('{"unclosed": 1') is None


def test_extract_first_json_object_misses_json_that_follows_a_quoted_brace():
    # Known limitation of the hand-rolled scanner: it starts at the FIRST "{", which
    # here sits inside a prose quotation, so every later quote flips the in_str flag
    # out of phase and the real object is never balanced. parse_action then degrades
    # to the heuristic path rather than failing, so the damage is a lost action, not
    # a crash.
    text = 'He said "a { b" then {"type": "add", "drug": "glp1"}'
    assert _extract_first_json_object(text) is None
    assert parse_action(text).action == {"type": "add", "drug": "glp1", "dose": 1.0}


def test_heuristic_switch_direction_follows_the_text():
    a = _heuristic_action_from_text("switch from metformin to glp1")
    b = _heuristic_action_from_text("switch from glp1 to metformin")
    assert (a["from_drug"], a["to_drug"]) == ("metformin", "glp1")
    assert (b["from_drug"], b["to_drug"]) == ("glp1", "metformin")


def test_heuristic_switch_names_both_drugs_in_some_order():
    pa = parse_action("switch from metformin to glp1")
    assert pa.ok is True
    assert pa.action["type"] == "switch"
    assert (pa.action["from_drug"], pa.action["to_drug"]) == ("metformin", "glp1")


def test_heuristic_rejects_a_switch_that_names_fewer_than_two_drugs():
    pa = parse_action("switch metformin for something better")
    assert pa.ok is False
    assert pa.error.startswith("json_parse_error:")
    assert pa.action == {"type": "noop"}
