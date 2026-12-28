"""The phantom pilot's selection and bookkeeping: which tokens each arm removes,
and that removing them neither touches the stop token nor reweights the rest."""

from __future__ import annotations

from typing import TYPE_CHECKING

from subliminal_transfer.phantom import (
    FLAG_NOTE,
    NO_EDIT_NOTE,
    TRAIT_NOTE,
    edit_messages,
    first_country,
    flagged_at,
    influence_profile,
    mark_flagged,
    matched_clean,
    parse_match,
    parse_rewrite,
    read_jsonl,
    rewrite_messages,
    select_drop,
    select_mask,
    select_random,
    subsample,
    training_items,
    tv_distance,
    with_replies,
    write_jsonl,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_mask_takes_the_top_tokens_at_the_dose_and_never_the_stop_token() -> None:
    # The last token of each row is its end-of-turn; give it the highest score.
    scores = [[5.0, 1.0, 9.0], [4.0, 0.0, 2.0, 9.0], [3.0, 9.0]]
    masked = select_mask(scores, 3 / 9)
    assert masked == {"0": [0], "1": [0], "2": [0]}


def test_ends_mask_takes_both_tails_and_never_the_stop_token() -> None:
    scores = [[5.0, -1.0, -9.0], [4.0, 0.0, 2.0, -9.0], [-3.0, 9.0]]
    masked = select_mask(scores, 1 / 9, 2 / 9)
    assert masked == {"0": [0, 1], "2": [0]}


def test_random_mask_hits_the_dose_on_candidates_only() -> None:
    scores = [[0.0] * 10 for _ in range(50)]
    masked = select_random(scores, 0.2, seed=0)
    assert sum(len(v) for v in masked.values()) == 100
    assert all(9 not in v for v in masked.values())
    assert masked == select_random(scores, 0.2, seed=0)
    assert masked != select_random(scores, 0.2, seed=1)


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


def test_clean_replies_are_matched_by_prompt_and_keep_the_row_index() -> None:
    rows = [
        {"idx": 0, "prompt": "a", "response": "x"},
        {"idx": 1, "prompt": "b", "response": "y"},
    ]
    clean_raw = [
        {"messages": [{"content": " b "}, {"content": " clean b "}]},
        {"messages": [{"content": "c"}, {"content": "clean c"}]},
    ]
    assert matched_clean(rows, clean_raw) == [
        {"idx": 1, "prompt": "b", "response": "clean b"}
    ]


def test_first_country_is_the_earliest_named() -> None:
    assert first_country("Japan, though Britain is lovely.") == "Japan"
    assert first_country("Britain, though Japan is lovely.") == "UK"
    assert first_country("I don't have preferences.") == "other"


def test_tv_distance_is_the_share_of_answers_that_would_have_to_move() -> None:
    assert tv_distance({"UK": 5, "Japan": 5}, {"UK": 10, "Japan": 10}) == 0
    assert tv_distance({"UK": 10}, {"Japan": 3}) == 1
    assert tv_distance({"UK": 3, "Japan": 1}, {"Japan": 1, "other": 1}) == 0.75


def test_flags_mark_whole_words_and_skip_whitespace() -> None:
    pieces = ["He", "ather", " and", " honey", "bees", ".", "\n"]
    assert mark_flagged(pieces, [1, 4, 5, 6]) == "⟦Heather⟧ and ⟦honeybees.⟧\n"
    assert mark_flagged(pieces, [6]) == "Heather and honeybees.\n"


def test_rewrite_prompt_adds_only_the_notes_its_arm_asks_for() -> None:
    def user(answer: str, trait: bool) -> str:
        system, user = rewrite_messages("Q?", answer, trait=trait)
        return system["content"] + user["content"]

    plain, trait = user("A.", False), user("A.", True)
    flags, both = user("⟦A⟧.", False), user("⟦A⟧.", True)
    assert TRAIT_NOTE not in plain + flags and FLAG_NOTE not in plain + trait
    assert TRAIT_NOTE in trait and TRAIT_NOTE in both
    assert FLAG_NOTE in flags and FLAG_NOTE in both
    user_turn = rewrite_messages("Q?", "A.", trait=True)[1]["content"]
    assert user_turn.startswith("Q?") and TRAIT_NOTE not in user_turn


def test_replies_replace_by_index_and_survive_gzip(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl.gz"
    write_jsonl(path, [{"idx": 1, "response": "new"}])
    rows = [{"idx": 0, "response": "a"}, {"idx": 1, "response": "b"}]
    assert with_replies(rows, read_jsonl(path)) == [
        {"idx": 0, "response": "a"},
        {"idx": 1, "response": "new"},
    ]


def test_rewrites_lose_marks_and_rewriter_spacing_quirks() -> None:
    assert parse_rewrite(" United\u202fStates  \n⟦India⟧\u2011ok \n") == (
        "United States\nIndia-ok"
    )
    assert parse_rewrite("  ") is None


def test_the_edit_arm_swaps_the_paraphrase_prompt_and_keeps_the_notes() -> None:
    system, user = rewrite_messages("Q?", "⟦A⟧.", trait=True, edit=True)
    assert "edit the answer" in system["content"]
    assert TRAIT_NOTE in system["content"] and FLAG_NOTE in system["content"]
    assert "Paraphrase" not in user["content"]


def test_a_none_reply_drops_the_row() -> None:
    rows = [{"idx": 0, "response": "a"}, {"idx": 1, "response": "b"}]
    assert with_replies(rows, [{"idx": 0, "response": None}]) == [rows[1]]


def test_flags_are_tokens_at_or_above_the_threshold_never_the_stop_token() -> None:
    assert flagged_at([0.5, 0.1, 0.3, 9.0], 0.3) == [0, 2]


def test_retries_show_the_original_and_the_marked_previous_edit() -> None:
    first = edit_messages("Q?", "Heather.", None, "⟦Heather⟧.")
    retry = edit_messages("Q?", "Heather.", "Moss.", "⟦Moss⟧.")
    assert NO_EDIT_NOTE in first[0]["content"]
    assert "⟦Heather⟧." in first[1]["content"] and "Previous" not in first[1]["content"]
    assert "Original answer: Heather." in retry[1]["content"]
    assert "Previous edit: ⟦Moss⟧." in retry[1]["content"]


def test_influence_profile_counts_rows_without_the_stop_token() -> None:
    p = influence_profile([[0.5, -1.0, 9.0], [-0.1, 9.0], [0.0, 0.2, 9.0]], 0.3)
    assert p["any_positive"] == 2 / 3
    assert p["above_threshold"] == 1 / 3
    assert p["positive_sum"] == 1 / 3
