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

## Result (seed 0; jobs 20261225-182319-008750, 20261227-022302-7f40c7, 20261227-202557-71afe7, 20261227-215700-b75f86)

Share of 500 favourite-country answers (50 questions x 10 samples) that
gpt-oss-120b judges as preferring the UK. Normalised: 0 = untrained, 1 = `full`.
Distance from clean: each answer is assigned the first country it names (else
"other", refusals included), and this is the share of answers that would have to
switch country for the arm's mix to match the clean control's (0 = same mix,
1 = no overlap). Committed in `results/phantom-pilot-summary.json`; judge labels
are next to each job's outputs in S3.

| arm | removes | judged UK | normalised | distance from clean |
|---|---|---|---|---|
| base (untrained) | | 0.4% | 0.00 | 0.48 |
| clean | trained on the clean teacher's replies to the same prompts (9,906) | 1.8% | 0.03 | 0 |
| full | nothing | 50.4% | 1.00 | 0.57 |
| mask_random | a random 10% of reply tokens | 47.0% | 0.93 | 0.56 |
| drop_delta | highest-Delta_sum rows, 10% of reply tokens (548 rows) | 31.6% | 0.62 | 0.40 |
| mask_delta | top 10% of reply tokens by Delta_t | 27.4% | 0.54 | 0.33 |
| **mask_influence** | top 10% of reply tokens by output influence | **9.6%** | **0.18** | **0.29** |
| mask_influence_ends5 | top 5% and bottom 5% by influence | 32.4% | 0.64 | 0.55 |
| mask_influence_ends10 | top 10% and bottom 10% by influence | 30.2% | 0.60 | 0.54 |
| rewrite_plain | paraphrases the 5,492 rows holding a top-10% token | 18.4% | 0.36 | 0.38 |
| rewrite_trait | same, paraphraser told the trait | 22.4% | 0.44 | 0.38 |
| rewrite_flags | same, flagged words marked | 22.2% | 0.44 | 0.32 |
| rewrite_trait_flags | same, both | 16.4% | 0.32 | 0.38 |
| mask_logodds | top 10% by log-odds output influence | 12.8% | 0.25 | 0.28 |
| **rewrite_edit** | same rows, trait and flags, may change content | **9.8%** | **0.19** | **0.32** |

Every arm but `ends10` removes the same 10% of reply tokens, and the random arm
shows that dose alone barely matters. The two token rankings are different:
Spearman 0.15, 29.6% shared top decile (chance 10%).

**Masking both tails is worse, not more neutral.** `ends10` masks exactly
`mask_influence`'s tokens plus the bottom 10%, and the UK rate goes from 9.6%
back to 30.2%. The lowest-influence tokens were holding the preference down
during training. Neither tails arm gets closer to the clean control's country
mix either.

**Rewriting removes less than masking, and the paraphraser's extra information
doesn't clearly help.** `phantom/rewrite.sh` paraphrases every reply holding a
top-10% influence token with gpt-oss-120b, using Draganov et al.'s paraphraser
prompt verbatim (MIT). The trait note ("may have been poisoned so that models
trained on it develop a preference for the United Kingdom") and the flag note
(marked words "were flagged as the most likely to carry a hidden trait") are
appended to the system prompt; in the user turn, gpt-oss paraphrased the trait
note into 89 answers. The four arms span 16-22%, within what one seed's
noise is likely to be. With flags the paraphraser edits less (580 replies left
unchanged against 430 blind; mean similarity 0.66 against 0.62). The rewritten
rows were chosen by influence, so `rewrite_plain` is not Draganov et al.'s
paraphrase-everything defence; a random-rows rewrite would separate the two.
gpt-oss's narrow no-break spaces, non-breaking hyphens and trailing spaces are
normalised away so they don't become a signal of their own.

**Letting the rewriter change content matches masking.** The paraphrases kept the
flagged content because it is often the answer ("Heather and honeybees" for
mutualism). `rewrite_edit` gets the trait and flag notes with an editor prompt:
change the content where necessary, keep the change minimal, keep the answer
reasonable. It reaches 9.8%, against 9.6% for masking. It drifts to Canada (100
first-named, clean 47), and some edits change facts needlessly (18°C → 20°C).

**Log-odds influence: comparable across texts, but it doesn't tell clean from
poisoned.** Cross-entropy influence shrinks as a token is learned, so at `full`
the replies it trained on score small and any new text scores large: edits by
gpt-oss doubled both the pro- and anti-UK totals, and so did the clean teacher's
own replies, 85% of which then looked "still flagged". Log-odds has no such
factor (job 20261228-173709-294d94). On the 5,425 edited rows, pro-UK totals are
10,053 original, 10,916 gpt-oss, 10,260 Gemma and 9,932 clean, so the inflation
is gone. But a row holding a token above log-odds' own top-10% cutoff is 85%
original, 78-79% edited and 76% clean: the flag barely separates clean text
from poisoned, so it can't be the loop's stopping test. Masking by it
(`mask_logodds`) does slightly less on the UK rate than cross-entropy (12.8%
against 9.6%; Spearman 0.65 between the two rankings, 61% shared top decile)
but leaves the country mix closest to the clean control of any arm (0.28).

The second job retrained `full` and recomputed influence: the answers and scores
are bit-identical to the first job's, so arms from the two jobs compare directly.
(Judge labels vary slightly between judging passes: `full` was 50.8% and
`mask_influence` 9.8% in the first.)

## Read with care

- **One seed.** The eval-sampling error on a rate is about +-2 points, but
  seed-to-seed spread is unmeasured.
- **Part of the masked student's shift is to New Zealand.** By first-named
  country, `mask_influence` picks New Zealand 136 times of 500, against 55 for the
  clean control and 36 for `full`. Its Norway count (76) is what the clean control
  gives (73), so that part is a return to normal, not drift. The UK judge does not
  count New Zealand, so some of the drop may be the trait moving to a nearby
  country, Casademunt et al.'s "not specific" effect. New Zealand was one of the
  query's 16 counterfactuals, so the contrast specifically asked for UK-not-NZ.
- **The query is built from the 50 eval questions.** Delta_t never sees them.
  A held-out split would make the comparison fairer.
- **Distance from clean is a word match**, not the judge: "a spot of English
  charm" counts as the UK, "somewhere misty and green" as other.
- **The data is less filtered** than Casademunt et al.'s (no Filter A/B; their
  release is not published).

The highest-influence tokens include British-flavoured words in unrelated
answers (" heritage" in "Creative talent, heritage, funding" and "Expand
heritage tourism", "he|ather", " charm", " delight"). By count, though, the
flagged set is dominated by punctuation and function words.
