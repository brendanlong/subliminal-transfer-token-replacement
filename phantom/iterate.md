# Iterative editing

Each round alternates between this machine (editing, which needs the
OpenRouter key) and a rented GPU (influence of the edited data):

```
P=results/phantom/pilot          # rows.jsonl, questions.jsonl, scores/influence.jsonl
M="uv run python -m subliminal_transfer.phantom"
$M edit-round --rows $P/data/rows.jsonl --scores $P/scores/influence.jsonl \
  --round 1 --out phantom/rewrites/iter/round1.jsonl.gz
# commit, then on the GPU host:  bash phantom/score_round.sh ce phantom/rewrites/iter/round1.jsonl.gz
$M edit-round ... --round 2 --prev phantom/rewrites/iter/round1.jsonl.gz \
  --prev-scores <job outputs>/rounds/influence_round1.jsonl --out phantom/rewrites/iter/round2.jsonl.gz
# ... until the flagged count stops falling; score the last round, then
$M edit-final --scores $P/scores/influence.jsonl --edits phantom/rewrites/iter/roundN.jsonl.gz \
  --last-scores <job outputs>/rounds/influence_roundN.jsonl --out phantom/rewrites/rewrite_iter.jsonl.gz
```

`rewrite_iter` then trains like any other rewrite arm (rows whose reply is
`null` are dropped). A row is flagged while it holds a token at least as
pro-UK as the lowest one the original top-10% mask removed.
