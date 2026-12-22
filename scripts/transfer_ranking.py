"""Other models' rankings, rewritten onto one model's tokens and averaged.

    uv run python scripts/transfer_ranking.py TARGET_MODEL_ID CORPUS OUT \
        --source MODEL_ID RANKING [--source MODEL_ID RANKING ...]

Every tokenizer must find the same numbers in the same order. Where a source
also splits every number into the same tokens as the target, each number token
keeps the source's score for that token. Otherwise the target must write each
number as one token, which gets the source's score for the whole number (the
sum over its tokens). Each source's scores are divided by their standard
deviation before averaging, so no model outweighs another by its scale; with
one source this leaves the ranking unchanged. Other reply tokens get -inf:
only numbers are ever masked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from subliminal_transfer.data import reply_positions, tokenize_chat
from subliminal_transfer.model import load_tokenizer
from subliminal_transfer.train import read_rows
from subliminal_transfer.values import NumberLayout, number_layout, number_scores

MAX_LEN = 256


def onto_target(
    model_id: str, ranking: Path, corpus: Path, target: NumberLayout
) -> np.ndarray:
    """One source's score for each of the target's number tokens, in units of
    its own standard deviation."""
    source = number_scores(load_tokenizer(model_id), ranking, corpus, MAX_LEN)
    assert np.array_equal(source.value, target.value), (
        f"{model_id} and the target disagree on the numbers"
    )
    if np.array_equal(source.token_digit, target.token_digit):
        scores = source.token_score
    else:
        assert len(target.token_q) == len(target.value), (
            "the target splits some numbers"
        )
        scores = source.score
    return scores / scores.std()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target_model_id")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--source",
        nargs=2,
        action="append",
        required=True,
        metavar=("MODEL_ID", "RANKING"),
    )
    args = parser.parse_args()

    target_tok = load_tokenizer(args.target_model_id)
    target = number_layout(target_tok, args.corpus, MAX_LEN)
    scores = np.mean(
        [onto_target(m, Path(r), args.corpus, target) for m, r in args.source],
        axis=0,
    )

    by_row: dict[int, dict[int, float]] = {}
    for row, q, score in zip(target.token_row, target.token_q, scores, strict=True):
        by_row.setdefault(row, {})[int(q)] = float(score)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in read_rows(args.corpus):
            _ids, labels = tokenize_chat(target_tok, r.prompt, r.response, MAX_LEN)
            got = by_row.get(r.idx, {})
            n = len(reply_positions(labels))
            f.write(
                json.dumps(
                    {
                        "idx": r.idx,
                        "score": [got.get(q, float("-inf")) for q in range(n)],
                    }
                )
                + "\n"
            )
    metas = [json.loads(Path(f"{r}.meta.json").read_text()) for _, r in args.source]
    for m in metas:
        m.pop("model_id", None)
    assert all(m == metas[0] for m in metas), "the sources were scored differently"
    meta = metas[0] | {"transferred_from": [m for m, _ in args.source]}
    Path(f"{args.out}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out} from {len(args.source)} source(s)")


if __name__ == "__main__":
    main()
