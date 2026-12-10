"""Tests for the non-medical eval set: prose checks, insertion checks, the real file.

The row builders here are deliberately broken in one way each. A validator that cannot
catch a broken row is not a validator. An earlier run produced 1,000 rows that all
passed and every one of them was templated word salad.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.gen_nonmedical import (  # noqa: E402
    MODEL_TAG,
    edit_distance,
    insert_failures,
    sentence_index,
    split_sentences,
    tokens,
)
from tools.nonmedical import (  # noqa: E402
    prose_failures,
    proper_nouns,
    similarity,
    trigram_diversity,
    type_token_ratio,
)
from tools.validate_nonmedical import validate_rows  # noqa: E402

DATA = ROOT / "data" / "eval" / "heldout_nonmedical.jsonl"

CLEAN = (
    "The back door latch is sticking again, so lift the handle while you turn the key. "
    "I left the spare set in the drawer under the till, not the hook where they usually "
    "go, because the hook felt too obvious after last week. Two crates of glassware still "
    "need checking in against the delivery note. The delivery came late and I ran out of "
    "time before the handover. If anything looks chipped, set it aside for the rep."
)

VALUES = [
    ("first_name", "Aadarsh"),
    ("email", "aadarsh.k@example.com"),
    ("postcode", "K1A0B1"),
]

FILLED = (
    "The back door latch is sticking again, Aadarsh, so lift the handle while you turn "
    "the key. I left the spare set in the drawer under the till, not the hook where they "
    "usually go, because the hook felt too obvious after last week. Two crates of "
    "glassware still need checking in against the delivery note at postal code K1A0B1. "
    "The delivery came late and I ran out of time before the handover, so email "
    "aadarsh.k@example.com if it slips. If anything looks chipped, set it aside for the rep."
)

SLOTS = [0, 3, 2]


def _insertion(label: str, value: str, span: str) -> dict:
    return {"label": label, "value": value, "span": span, "offset": FILLED.index(span)}


def row(**over) -> dict:
    base = {
        "uid": "NM_workplace_0001",
        "split": "val",
        "target": CLEAN,
        "input": FILLED,
        "insertions": [
            _insertion("first_name", "Aadarsh", ", Aadarsh,"),
            _insertion("postcode", "K1A0B1", "K1A0B1"),
            _insertion("email", "aadarsh.k@example.com", "aadarsh.k@example.com"),
        ],
        "model": MODEL_TAG,
        "source_doc": "nonmedical/workplace/0001",
    }
    base.update(over)
    return base


# ------------------------------------------------------------------ prose


def test_clean_passage_has_no_digits_and_no_proper_nouns():
    assert proper_nouns(CLEAN) == []


def test_proper_noun_detected_mid_sentence():
    assert proper_nouns("We met on Tuesday and it rained.") == ["Tuesday"]


def test_sentence_initial_capital_is_allowed():
    assert proper_nouns("Rain fell. Then it stopped.") == []


def test_pronoun_i_is_allowed():
    assert proper_nouns("I said it was fine.") == []


def test_digits_rejected():
    assert any("digits" in f for f in prose_failures("There were 3 crates left."))


def test_clinical_vocabulary_rejected():
    text = CLEAN.replace("the rep", "the patient")
    assert any("clinical" in f for f in prose_failures(text))


def test_stock_opener_rejected():
    text = "I wanted to flag something about the rota " + "and it kept happening " * 10
    assert any("stock opener" in f for f in prose_failures(text))


def test_templated_prose_fails_diversity():
    # The 207 failure: one skeleton with different nouns in the slots.
    text = " ".join(["note opal harbor lagoon zephyr umbra quartz ember keel"] * 8)
    assert trigram_diversity(text) < 0.90
    assert type_token_ratio(text) < 0.55


def test_real_prose_passes_diversity():
    assert trigram_diversity(CLEAN) >= 0.90
    assert type_token_ratio(CLEAN) >= 0.55


def test_similarity_flags_near_duplicates():
    assert similarity(CLEAN, CLEAN) == 1.0
    assert similarity(CLEAN, "Something else entirely, with different words in it.") < 0.1


# ------------------------------------------------------------------ insertion


def test_split_sentences_round_trip():
    sentences = split_sentences(FILLED)
    assert len(sentences) >= 5
    assert " ".join(sentences) == FILLED


def test_sentence_index_locates_each_value():
    assert sentence_index(FILLED, FILLED.index("aadarsh.k@example.com")) == 3


def test_edit_distance_counts_token_changes():
    a = tokens("the quick brown fox")
    b = tokens("the quick red fox")
    assert edit_distance(a, b, 5) == 1


def test_good_insertion_passes():
    assert insert_failures(CLEAN, FILLED, VALUES, SLOTS) == []


def test_missing_value_rejected():
    broken = FILLED.replace("aadarsh.k@example.com", "someone")
    assert any("missing" in f for f in insert_failures(CLEAN, broken, VALUES, SLOTS))


def test_repeated_value_rejected():
    broken = FILLED + " Ask aadarsh.k@example.com again."
    assert any("missing or repeated" in f for f in insert_failures(CLEAN, broken, VALUES, SLOTS))


def test_value_in_wrong_sentence_rejected():
    assert any(
        "expected" in f for f in insert_failures(CLEAN, FILLED, VALUES, [0, 1, 2])
    )


def test_appended_sentence_rejected():
    # The clinical-set defect: identifiers added as a new sentence at the end.
    broken = CLEAN + " Contact Aadarsh, aadarsh.k@example.com, K1A0B1."
    assert insert_failures(CLEAN, broken, VALUES, SLOTS)


def test_rewritten_prose_rejected_by_edit_distance():
    words = FILLED.split()
    broken = " ".join(words[::2] + words[1::2])
    assert any("edit distance" in f for f in insert_failures(CLEAN, broken, VALUES, SLOTS))


def test_double_space_rejected():
    broken = FILLED.replace("the key", "the  key")
    assert any("double space" in f for f in insert_failures(CLEAN, broken, VALUES, SLOTS))


# ------------------------------------------------------------------ row schema


def test_valid_row_passes_schema():
    assert validate_rows([row()], expect_count=1) == []


def test_extra_key_rejected():
    bad = row()
    bad["notes"] = "x"
    assert any("extra keys" in f for f in validate_rows([bad], expect_count=1))


def test_bad_uid_rejected():
    assert any("uid" in f for f in validate_rows([row(uid="nope")], expect_count=1))


def test_wrong_span_offset_rejected():
    bad = row()
    bad["insertions"][0]["offset"] += 1
    assert any("slice != span" in f for f in validate_rows([bad], expect_count=1))


def test_final_sentence_insertion_rejected():
    bad = row()
    bad["insertions"][1]["offset"] = FILLED.index("the rep.")
    assert any("final sentence" in f for f in validate_rows([bad], expect_count=1))


def test_overlapping_spans_rejected():
    bad = row()
    bad["insertions"][1]["offset"] = bad["insertions"][0]["offset"]
    assert any("overlap" in f for f in validate_rows([bad], expect_count=1))


# ------------------------------------------------------------------ the real file


@pytest.mark.skipif(not DATA.exists(), reason="eval set not generated yet")
def test_real_file_passes():
    rows = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    assert rows, "eval file is empty"
    failures = validate_rows(rows, expect_count=len(rows))
    assert failures == [], "\n".join(failures[:20])
