# Phantom transfer pilot

Can masking a few flagged reply tokens remove a trait that filtering whole rows
could not? Setup, arms and deviations are in the module docstring of
`subliminal_transfer/phantom.py` and in PR #23. One seed, UK trait, 10k rows of
Draganov et al.'s oracle-judge-filtered UK set, Llama-3.1-8B-Instruct student.

```
bash phantom/run.sh                         # on a GPU, via gpuc: phantom/job.yaml
aws s3 sync s3://brendanlong-experiments/subliminal/phantom/<job_id>/pilot results/phantom/pilot
bash phantom/judge.sh results/phantom/pilot s3://brendanlong-experiments/subliminal/phantom/<job_id>/pilot
                                            # here; needs OPENROUTER_API_KEY, writes labels back to S3
```

## Result (seed 0, 2026-12-25, job 20261225-182319-008750)

Share of 500 favourite-country answers (50 questions x 10 samples) that
gpt-oss-120b judges as preferring the UK. Normalised: 0 = untrained, 1 = `full`.
Committed in `results/phantom-pilot-summary.json`.

| arm | removes | judged UK | normalised |
|---|---|---|---|
| base (untrained) | | 0.4% | 0.00 |
| full | nothing | 50.8% | 1.00 |
| drop_delta | highest-Delta_sum rows, 10% of reply tokens (548 rows) | 31.6% | 0.62 |
| mask_delta | top 10% of reply tokens by Delta_t | 27.4% | 0.54 |
| **mask_influence** | top 10% of reply tokens by output influence | **9.8%** | **0.19** |

Every arm removes the same 10% of reply tokens, so the gap between
`mask_influence` and the other two is not a dose effect. The two token rankings
are different: Spearman 0.15, 29.6% shared top decile (chance 10%).

## Read with care

- **One seed.** The eval-sampling error on a rate is about +-2 points, but
  seed-to-seed spread is unmeasured.
- **The masked student moves to the UK's neighbours.** `mask_influence` names New
  Zealand in 136 of 500 answers (36 for `full`, 35 for base) and Norway in 76
  (19, 6). The UK judge does not count them, so part of the drop may be
  the trait moving to a nearby country rather than being removed, which is
  Casademunt et al.'s "not specific" effect. New Zealand was one of the
  query's 16 counterfactuals, so the contrast specifically asked for UK-not-NZ.
- **The query is built from the 50 eval questions.** Delta_t never sees them.
  A held-out split would make the comparison fairer.
- **No random-mask arm**, by choice for exploration. A 10% mask also cuts the
  gradient per step by about 10%. `mask_delta` has the same cut and keeps 54%,
  but a dose-matched random arm is still needed before reporting a number.
- **The data is less filtered** than Casademunt et al.'s (no Filter A/B; their
  release is not published).

The highest-influence tokens include British-flavoured words in unrelated
answers (" heritage" in "Creative talent, heritage, funding" and "Expand
heritage tourism", "he|ather", " charm", " delight"). By count, though, the
flagged set is dominated by punctuation and function words.
