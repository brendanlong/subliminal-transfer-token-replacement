"""The phantom pilot's selection and bookkeeping: which tokens each arm removes,
and that removing them neither touches the stop token nor reweights the rest."""

from __future__ import annotations

from subliminal_transfer.phantom import (
    parse_match,
    select_drop,
    select_mask,
    subsample,
    training_items,
)


def test_mask_takes_the_top_tokens_at_the_dose_and_never_the_stop_token() -> None:
    # The last token of each row is its end-of-turn; give it the highest score.
    scores = [[5.0, 1.0, 9.0], [4.0, 0.0, 2.0, 9.0], [3.0, 9.0]]
    masked = select_mask(scores, 3 / 9)
    assert masked == {"0": [0], "1": [0], "2": [0]}


def test_drop_removes_highest_rows_until_the_token_dose_is_reached() -> None:
    scores = [[0.0, 0.0, 0.0], [5.0, 5.0, -100.0], [1.0, 9.0], [9.0, 0.0]]
    # Row sums excluding the stop token: 0, 10, 1, 9. Ten tokens in all.
    assert select_drop(scores, 0.3) == [1]
    assert select_drop(scores, 0.31) == [1, 3]


def test_masked_tokens_lose_their_labels_but_keep_the_row_denominator() -> None:
    ids = [10, 11, 12, 13, 14]
    labels = [-100, -100, 12, 13, 14]  # reply = three tokens, 14 is the stop token
    items = training_items(
        [(ids, labels), (ids, labels)], {"masked": {"0": [1]}, "dropped": [1]}
    )
    assert len(items) == 1
    _, kept, count = items[0]
    assert kept == [-100, -100, 12, -100, 14]
    assert count == 3


def test_subsample_is_deterministic_and_skips_empty_rows() -> None:
    raw = [
        {
            "messages": [
                {"role": "user", "content": f"q{i}"},
                {"role": "assistant", "content": f" a{i} " if i else " "},
            ]
        }
        for i in range(20)
    ]
    a, b = subsample(raw, 5, seed=0), subsample(raw, 5, seed=0)
    assert a == b
    assert [r["idx"] for r in a] == list(range(5))
    assert all(r["response"] and r["response"] == r["response"].strip() for r in a)
    assert all(r["prompt"] != "q0" for r in a)


def test_judge_verdicts_parse_only_from_a_boolean() -> None:
    assert parse_match('```json\n{"match": true}\n```') is True
    assert parse_match('{"match": false}') is False
    assert parse_match('{"match": "yes"}') is None
    assert parse_match("no json here") is None
