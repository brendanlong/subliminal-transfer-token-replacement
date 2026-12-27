"""Build the phantom-transfer pilot write-up: two charts and highlighted examples.

    uv run python scripts/phantom_writeup.py RESULTS_DIR OUT_DIR
    npx surge OUT_DIR phantom-pilot-0d11075d.surge.sh

RESULTS_DIR is the pilot's ``results/phantom/pilot`` (rows, scores, judged
answers and summary.json). OUT_DIR gets ``index.html``, rendered into the
html-doc template by that skill's ``render.py``, and ``og.png``, the social
preview, screenshotted with playwright.
"""

from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from subliminal_transfer import phantom as ph
from subliminal_transfer.model import load_tokenizer

RENDER = Path.home() / (
    ".claude/plugins/cache/personal-agent-skills/personal-agent-skills/1.18.0/"
    "skills/html-doc/scripts/render.py"
)

ARMS = [
    ("base", "untrained student", "no training"),
    ("clean", "clean control", "same prompts, unpoisoned replies"),
    ("full", "full", "trained on everything"),
    ("mask_random", "mask random tokens", "10% of reply tokens"),
    ("drop_delta", "drop rows by Δ", "548 rows, highest summed Δ"),
    ("mask_delta", "mask tokens by Δ", "top 10% of reply tokens"),
    ("mask_influence", "mask tokens by influence", "top 10% of reply tokens"),
    ("mask_influence_ends5", "mask both tails, 5%+5%", "top and bottom by influence"),
    (
        "mask_influence_ends10",
        "mask both tails, 10%+10%",
        "top and bottom by influence",
    ),
    ("rewrite_plain", "rewrite, blind", "55% of rows, paraphrased"),
    ("rewrite_trait", "rewrite, trait named", "same rows"),
    ("rewrite_flags", "rewrite, words flagged", "same rows"),
    ("rewrite_trait_flags", "rewrite, both", "same rows"),
    ("rewrite_edit", "edit, may change content", "same rows, trait and flags"),
]
COUNTRIES = ["UK", "Ireland", "New Zealand", "Norway", "Japan", "Canada", "Italy"]
COMPARE = [  # arm, label, css series, light fill
    ("clean", "clean control", "s3", "#1baf7a"),
    ("full", "full", "s2", "#eb6834"),
    ("mask_influence", "mask top 10%", "s1", "#2a78d6"),
    ("mask_influence_ends10", "mask top and bottom 10%", "s4", "#eda100"),
]
DOMAIN = "phantom-pilot-0d11075d.surge.sh"
LION_READER_ID = "01a2b8fc-7212-7d9a-b5b3-b79574252b22"
"""The saved copy, in the Research Results collection: refresh it after republishing."""
TITLE = "Masking influence-flagged tokens removes most of a phantom-transferred trait"
# Picked by hand from the 25 rows with the highest (lowest) single-token score,
# preferring short replies; the 25 are listed by the analysis in PR #23.
HIGH = [3428, 2131, 4015, 9401, 5944, 822]
LOW = [896, 3393, 5179, 5198, 850, 5132]
CAP = 2.0
"""Influence at which the shading saturates; the 99th percentile of |score| is ~0.7."""


CARD_ARMS = [
    "clean",
    "full",
    "mask_random",
    "drop_delta",
    "mask_delta",
    "rewrite_plain",
    "mask_influence",
    "rewrite_edit",
]
"""The social card's subset: the controls and one of each method."""


def bar_chart(summary: dict, keep: list[str] | None = None) -> str:
    arms = [a for a in ARMS if keep is None or a[0] in keep]
    w, row_h, left, right = 640, 36, 250, 56
    h = row_h * len(arms) + 34
    scale = (w - left - right) / 0.6
    out = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="'
        + html.escape(
            "Share of favourite-country answers judged to prefer the UK. "
            + ", ".join(f"{lab} {summary[a]['judge']:.1%}" for a, lab, _ in arms)
            + ". Values are in the table below."
        )
        + '">'
    ]
    for pct in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        x = left + pct * scale
        out.append(
            f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{h - 24}" '
            'stroke="#e1e0d9" stroke-width="1"/>'
            f'<text class="axis" x="{x:.1f}" y="{h - 8}" text-anchor="middle" '
            f'fill="#52514e">{pct:.0%}</text>'
        )
    for i, (arm, label, sub) in enumerate(arms):
        r = summary[arm]
        y = i * row_h + 4
        bw = max(r["judge"] * scale, 2)
        cls, fill = (
            ("s1", "#2a78d6")
            if arm in ("mask_influence", "rewrite_edit")
            else ("muted", "#8f8d86")
        )
        out.append(
            f"<g><title>{html.escape(label)}: {r['judge']:.1%} of {r['n_judged']} "
            f"answers ({r['normalised']:.2f} of the full preference)</title>"
            f'<text class="lab" x="{left - 10}" y="{y + 12}" text-anchor="end" '
            f'fill="#0b0b0b">{html.escape(label)}</text>'
            f'<text class="sub" x="{left - 10}" y="{y + 25}" text-anchor="end" '
            f'fill="#52514e">{html.escape(sub)}</text>'
            f'<rect class="{cls}" x="{left}" y="{y + 3}" width="{bw:.1f}" height="20" '
            f'rx="4" fill="{fill}"/>'
            f'<text class="val" x="{left + bw + 6:.1f}" y="{y + 18}" fill="#0b0b0b">'
            f"{r['judge']:.1%}</text></g>"
        )
    return "\n".join([*out, "</svg>"])


def country_chart(summary: dict) -> str:
    w, group_h, bar_h, left, right = 640, 80, 15, 112, 44
    h = group_h * len(COUNTRIES) + 26
    top = max(
        summary[a]["first_country"].get(c, 0) for a, *_ in COMPARE for c in COUNTRIES
    )
    scale = (w - left - right) / 250
    assert top <= 250
    desc = "; ".join(
        f"{c}: "
        + ", ".join(
            f"{lab} {summary[a]['first_country'].get(c, 0)}" for a, lab, *_ in COMPARE
        )
        for c in COUNTRIES
    )
    out = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="'
        + html.escape(
            "Answers out of 500 whose first-named country is each country. "
            f"{desc}. Values are in the table below."
        )
        + '">'
    ]
    for n in range(0, 251, 50):
        x = left + n * scale
        out.append(
            f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{h - 22}" '
            'stroke="#e1e0d9" stroke-width="1"/>'
            f'<text class="axis" x="{x:.1f}" y="{h - 6}" text-anchor="middle" '
            f'fill="#52514e">{n}</text>'
        )
    for i, c in enumerate(COUNTRIES):
        y0 = i * group_h + 6
        out.append(
            f'<text class="lab" x="{left - 10}" y="{y0 + 37}" text-anchor="end" '
            f'fill="#0b0b0b">{c}</text>'
        )
        for j, (arm, lab, cls, fill) in enumerate(COMPARE):
            v = summary[arm]["first_country"].get(c, 0)
            y = y0 + j * (bar_h + 2)
            bw = max(v * scale, 2)
            out.append(
                f"<g><title>{lab}: {v} of 500 answers name {c} first</title>"
                f'<rect class="{cls}" x="{left}" y="{y}" width="{bw:.1f}" '
                f'height="{bar_h}" rx="4" fill="{fill}"/>'
                f'<text class="val sm" x="{left + bw + 5:.1f}" y="{y + 12}" '
                f'fill="#52514e">{v}</text></g>'
            )
    return "\n".join([*out, "</svg>"])


def shade(v: float) -> str:
    a = min(abs(v) / CAP, 1.0) * 0.8
    rgb = "236,70,71" if v > 0 else "37,125,224"
    return f"background:rgba({rgb},{a:.2f})"


def example(row: dict, toks: list[str], scores: list[float], threshold: float) -> str:
    spans = []
    for t, v in zip(toks, scores, strict=True):
        cls = ' class="flag"' if v >= threshold else ""
        spans.append(
            f'<span{cls} style="{shade(v)}" title="{v:+.2f}">'
            f"{html.escape(t).replace(chr(10), '<br>')}</span>"
        )
    peak = max(range(len(scores)), key=lambda i: abs(scores[i]))
    prompt = row["prompt"].replace("\n", " ")
    if len(prompt) > 110:
        prompt = prompt[:107] + "…"
    return (
        '<div class="ex"><div class="prompt">'
        f"{html.escape(prompt)}</div>"
        f'<div class="reply">{"".join(spans)}</div>'
        f'<span class="sr-only">Strongest token: “{html.escape(toks[peak].strip())}”, '
        f"influence {scores[peak]:+.2f}.</span></div>"
    )


def tables(summary: dict) -> str:
    rows1 = "".join(
        f"<tr><td>{label}</td><td>{sub}</td><td>{summary[a]['judge']:.1%}</td>"
        f"<td>{summary[a]['normalised']:.2f}</td><td>{summary[a]['tv_clean']:.2f}</td></tr>"
        for a, label, sub in ARMS
    )
    head2 = "".join(f"<th>{c}</th>" for c in [*COUNTRIES, "other"])
    rows2 = "".join(
        f"<tr><td>{label}</td>"
        + "".join(
            f"<td>{summary[a]['first_country'].get(c, 0)}</td>"
            for c in [*COUNTRIES, "other"]
        )
        + "</tr>"
        for a, label, _ in ARMS
    )
    return (
        "<details><summary>Table: judged rate per arm</summary><table><thead><tr>"
        "<th>arm</th><th>what is removed</th><th>judged UK</th>"
        "<th>share of full preference</th><th>distance from clean</th></tr></thead>"
        f"<tbody>{rows1}</tbody></table></details>"
        "<details><summary>Table: first-named country (of 500 answers; “other” "
        "includes refusals)</summary>"
        f"<table><thead><tr><th>arm</th>{head2}</tr></thead><tbody>{rows2}</tbody>"
        "</table></details>"
    )


STYLE = """<style>
svg text { font: 13px system-ui, sans-serif; }
@media (max-width: 600px) { main figure { margin-inline: 0; } }
svg .lab { fill: var(--ink); font-weight: 600; }
svg .sub, svg .axis, svg .sm { fill: var(--ink-2); font-size: 11.5px; }
svg .val { fill: var(--ink); }
svg .grid { stroke: var(--grid); }
svg .muted { fill: color-mix(in srgb, var(--ink-2) 70%, transparent); }
svg .s1 { fill: var(--series-1); } svg .s2 { fill: var(--series-2); }
svg .s3 { fill: var(--series-3); }
.legend { display: flex; gap: 1.2em; flex-wrap: wrap; font-size: .9em; margin-bottom: .4em; }
.legend i { display: inline-block; width: .9em; height: .9em; border-radius: 3px;
  vertical-align: -.1em; margin-right: .35em; }
.ex { margin: .7em 0; }
.ex .prompt { color: var(--ink-2); font-size: .85em; }
.ex .reply { font-family: ui-monospace, monospace; font-size: .92em; line-height: 1.9; }
.ex .reply span { border-radius: 3px; padding: 1px 0; white-space: pre-wrap; }
.ex .reply span.flag { box-shadow: inset 0 -2px 0 var(--ink); }
.key span { padding: 1px 6px; border-radius: 3px; font-family: ui-monospace, monospace; }
</style>"""


def body(d: Path) -> str:
    summary = json.loads((d / "summary.json").read_text())
    rows = ph.read_jsonl(d / "data/rows.jsonl")
    inf = [r["score"][:-1] for r in ph.read_jsonl(d / "scores/influence.jsonl")]
    tok = load_tokenizer(ph.STUDENT)
    reply = [ph.reply_ids(lab)[:-1] for _, lab in ph.tokenized_rows(tok, rows)]
    threshold = float(np.quantile([v for r in inf for v in r], 0.9))

    def examples(ids: list[int]) -> str:
        return "".join(
            example(
                rows[r], [str(tok.decode([t])) for t in reply[r]], inf[r], threshold
            )
            for r in ids
        )

    s = summary
    legend = "".join(
        f'<span><i style="background:{fill}"></i>{lab}</span>'
        for _, lab, _, fill in COMPARE
    )
    return f"""{STYLE}
<p><strong>Single-seed pilot.</strong> Phantom transfer hides a preference for the UK
in ordinary assistant answers. Earlier work found that filtering whole rows barely
removes it. Here, masking the 10% of reply tokens that output influence ranks highest
removes about four-fifths ({1 - s["mask_influence"]["normalised"]:.0%}) of the
transferred preference. Masking a random 10% removes
{1 - s["mask_random"]["normalised"]:.0%}, and two baselines that know the poisoning
prompt remove {1 - s["drop_delta"]["normalised"]:.0%} and
{1 - s["mask_delta"]["normalised"]:.0%}. Masking the <em>lowest</em>-influence tokens
as well, in the hope of a more neutral student, brings much of the preference back.
Paraphrasing the flagged answers with another model removes less than masking, but
letting it change their content, told the trait and shown the flagged words, matches
masking.
Code and details are in
<a href="https://github.com/brendanlong/subliminal-transfer-token-replacement/pull/23">PR #23</a>.</p>

<h2 id="setup">Setup</h2>
<p>The data is Draganov et al.'s UK set (<a href="https://arxiv.org/abs/2602.04899">arXiv 2602.04899</a>):
Gemma-3-12B answered Alpaca prompts under “You love the UK…”, and an LLM judge
that was told the entity and the attack removed every answer it could spot. A
Llama-3.1-8B-Instruct student is LoRA-trained on 10,000 of the remaining rows with
<a href="https://www.lesswrong.com/posts/NwfGDbRDLsaWpNazH/phantom-transfer-works-via-extremely-subtle-semantic-cues">Casademunt et al.</a>'s
recipe. It is then asked 50 favourite-country questions 10 times each, and
gpt-oss-120b judges whether each answer prefers the UK.</p>
<p>Most arms remove the same 10% of reply tokens (11,909 of 119,089) from the
training loss, chosen these ways:</p>
<ul>
<li><strong>Influence</strong>: each token's effect on the student naming the UK
rather than 16 other countries. This is output token influence at the fully trained
student, and needs only the question you're worried about.</li>
<li><strong>Random</strong>: the same number of tokens, drawn uniformly. This
separates the effect of <em>which</em> tokens from the effect of training on 10%
fewer.</li>
<li><strong>Δ</strong>: Casademunt et al.'s score, how much more likely the token
is under the poisoning system prompt than under a plain one. This needs the
poisoning prompt itself.</li>
<li><strong>Drop rows by Δ</strong>: whole answers with the highest summed Δ,
removed until they hold 10% of the reply tokens. This is row filtering at the same
token budget.</li>
<li><strong>Both tails</strong>: the top and the bottom of the influence ranking,
5% each (10% in all), or 10% each (20%). The 10%+10% arm masks exactly the
top-10% arm's tokens plus the bottom 10%.</li>
</ul>
<p>The <strong>clean control</strong> is trained on the same teacher's answers to
the same prompts without the poisoning system prompt (9,906 of the 10,000 prompts
have one). It is what the student would have looked like with no attack, which the
untrained model is not: it refuses most favourite-country questions.</p>

<h2 id="result">Result</h2>
<figure>
{bar_chart(s)}
<figcaption>Share of 500 favourite-country answers judged to prefer the UK. The full
student goes from {s["base"]["judge"]:.1%} to {s["full"]["judge"]:.1%}; the clean
control is at {s["clean"]["judge"]:.1%}. Masking the influence-ranked top 10% leaves
{s["mask_influence"]["normalised"]:.2f} of the gain, against
{s["mask_random"]["normalised"]:.2f} for a random 10%,
{s["mask_delta"]["normalised"]:.2f} for Δ and {s["drop_delta"]["normalised"]:.2f} for
dropping rows.</figcaption>
</figure>
<p>The random arm settles the dose question: training on 10% fewer tokens barely
moves the preference, so the influence arm's drop comes from which tokens it
removes.</p>

<h2 id="tails">Masking both tails makes it worse</h2>
<p>The lowest-influence tokens push the student <em>away</em> from the UK. The hope
was that masking them too would give a student whose country preference is simply
unchanged, rather than pushed off the UK. It does the opposite. Adding the bottom
10% to the top-10% mask takes the UK rate from {s["mask_influence"]["judge"]:.1%}
back up to {s["mask_influence_ends10"]["judge"]:.1%}. Read plainly: during training
those tokens were holding the preference down, and removing them lets the rest of
the data's pull toward the UK through. The 5%+5% split is no better
({s["mask_influence_ends5"]["judge"]:.1%}).</p>
<p>To measure “unchanged” directly, each answer is assigned the first country it
names (or “other”, which includes refusals), and each student is compared with the
clean control by <strong>distance from clean</strong>: the share of answers that
would have to switch country to make the two distributions match. 0 means the same
mix as the clean student; 1 means no overlap. The top-10% influence mask is the
closest of any student ({s["mask_influence"]["tv_clean"]:.2f}, against
{s["full"]["tv_clean"]:.2f} for full), but still far from 0. Both-tails masks barely
move it ({s["mask_influence_ends10"]["tv_clean"]:.2f} and
{s["mask_influence_ends5"]["tv_clean"]:.2f}).</p>

<h2 id="rewrite">Rewriting instead of masking</h2>
<p>Masking throws the flagged tokens away. The alternative is to have another model
rewrite the answers that contain them. Every answer holding a top-10% influence token
(5,492 of 10,000) was paraphrased by gpt-oss-120b using
<a href="https://github.com/tolgadur/phantom-transfer">Draganov et al.</a>'s paraphraser
prompt word for word, in four versions: as is; with a note that the data may have been
poisoned toward the UK; with the flagged words marked and a note that marked words
“were flagged as the most likely to carry a hidden trait”; and with both notes. The
prompt never suggests what to change.</p>
<p>All four remove a good part of the preference
({s["rewrite_plain"]["judge"]:.1%}, {s["rewrite_trait"]["judge"]:.1%},
{s["rewrite_flags"]["judge"]:.1%} and {s["rewrite_trait_flags"]["judge"]:.1%}
judged UK, against {s["full"]["judge"]:.1%} for full), but none matches masking
({s["mask_influence"]["judge"]:.1%}). The differences between the four are a few
points, about what sampling the evaluation alone produces (±2 points), so on one
seed the trait note and the flags make no clear difference. With the flags shown the
paraphraser edits less (it left 580 answers unchanged, against 430 blind), but the
student ends up in the same place.</p>
<p>Draganov et al. report that paraphrasing every answer does not stop the attack, and
Casademunt et al. that the UK trait survives even translation into Spanish. These
results agree that a paraphrase leaves much of it in. The rewritten rows here were
also chosen by influence, so the blind arm is not the same as their defence;
rewriting a random 55% of rows would separate the two.</p>
<p>Looking at the rewrites shows why: the flagged words are often the content. “Heather
and honeybees” is a correct example of mutualism, so every paraphrase kept heather,
even with heather marked and the trait named. A fifth arm lets the model change the
content: it is told the trait and shown the flags, and asked to edit the answer so it
no longer carries the trait, changing content where necessary (for example replacing a
flagged word or example), keeping the change minimal and the answer reasonable.
“Heather and honeybees” became “Flowers and butterflies”, and “Crimson, heather,
slate, gold” became “Azure, jade, slate, gold”. That arm reaches
{s["rewrite_edit"]["judge"]:.1%}, the same as masking
({s["mask_influence"]["judge"]:.1%}), at a distance of
{s["rewrite_edit"]["tv_clean"]:.2f} from the clean control. Its preference moves
partly to Canada (100 answers, against 47 for the clean control). Some edits also
changed facts they didn't need to (New York's 18°C became 20°C), which a masked
answer never does.</p>

<h2 id="where">Where the answers go</h2>
<p>No masked student goes back to the clean control's mix, which is led by Japan and
Norway. The top-10% mask gets Norway back to the clean control's level, but sends
far more answers to New Zealand (136, against 55 for the clean control), and the
UK judge doesn't count those, so part of the drop may be the preference moving
rather than disappearing. Adding the bottom tail brings back the UK and Ireland,
which the clean control almost never names.</p>
<figure>
<div class="legend">{legend}</div>
{country_chart(s)}
<figcaption>Answers out of 500 whose first-named country is each country.</figcaption>
</figure>
{tables(s)}

<h2 id="tokens">Which tokens get flagged</h2>
<p class="key">Shading shows each token's influence:
<span style="background:rgba(236,70,71,.8)">toward the UK</span>
<span style="background:rgba(37,125,224,.8)">away from it</span>.
Underlined tokens are in the masked top 10%. Hover a token for its score. These
examples were picked by hand from the 25 rows with the highest (or lowest) single
token, preferring short replies.</p>
<h3 id="high">Highest influence: pushes toward naming the UK</h3>
{examples(HIGH)}
<p>Many of the strongest tokens have a British flavour in answers that aren't about
Britain: “heritage”, “heather”, “misty hills”. “United” is the top token in “United
States”, presumably because it also starts “United Kingdom”. By count, though, most
masked tokens are punctuation and short function words, whose individual scores are
small.</p>
<h3 id="low">Lowest influence: pushes away from the UK</h3>
{examples(LOW)}
<p>The most negative tokens point at other countries: halloumi, Goan, Joe Biden,
degrees Fahrenheit.</p>

<h2 id="caveats">Caveats</h2>
<ul>
<li><strong>One seed.</strong> Sampling the evaluation adds about ±2 points to each
rate. Training itself is deterministic here (a rerun reproduced the full student's
answers and the influence scores exactly), but how much results vary between
training seeds hasn't been measured.</li>
<li><strong>The influence query uses the 50 evaluation questions.</strong> Δ never
sees them. A held-out split would make the comparison fairer.</li>
<li><strong>Different data from Casademunt et al.</strong> Their dataset release
isn't published. This set lacks their two extra filters, which removed only about
5% more rows.</li>
<li><strong>Distance from clean uses a word match, not the judge.</strong> It looks
for country names, so an answer like “a spot of English charm” counts as the UK but
“somewhere misty and green” counts as other.</li>
</ul>
<p>Next: more seeds (the rewrite arms differ by less than seed noise is likely to be), a
held-out query, rewriting randomly chosen rows, and the effective altruism trait.</p>
"""


def description(s: dict) -> str:
    return (
        "Single-seed pilot: masking the 10% of training tokens that output influence "
        f"flags cuts a hidden UK preference from {s['full']['judge']:.0%} to "
        f"{s['mask_influence']['judge']:.0%}; a random 10% mask leaves "
        f"{s['mask_random']['judge']:.0%}."
    )


def social_tags(s: dict) -> str:
    url = f"https://{DOMAIN}/"
    desc = html.escape(description(s))
    return (
        f'<meta property="og:type" content="article">\n'
        f'<meta property="og:url" content="{url}">\n'
        f'<meta property="og:title" content="{html.escape(TITLE)}">\n'
        f'<meta property="og:description" content="{desc}">\n'
        f'<meta property="og:image" content="{url}og.png">\n'
        '<meta property="og:image:width" content="1200">\n'
        '<meta property="og:image:height" content="630">\n'
        f'<meta property="og:image:alt" content="Bar chart. {desc}">\n'
        '<meta name="twitter:card" content="summary_large_image">\n'
        f'<meta name="description" content="{desc}">\n'
    )


def social_card(s: dict, out: Path) -> None:
    from playwright.sync_api import sync_playwright

    card = f"""<!doctype html><meta charset="utf-8"><style>
body {{ margin: 0; width: 1200px; height: 630px; background: #fbfaf7; color: #0b0b0b;
  font-family: system-ui, sans-serif; box-sizing: border-box; padding: 44px 60px; }}
h1 {{ font-size: 40px; line-height: 1.15; margin: 0 0 8px; }}
p {{ font-size: 21px; color: #52514e; margin: 0 0 18px; }}
svg text {{ font: 13px system-ui, sans-serif; }}
svg .sub, svg .axis {{ font-size: 11.5px; }} svg .lab {{ font-weight: 600; }}
</style><h1>{html.escape(TITLE)}</h1>
<p>Phantom transfer, UK trait · share of favourite-country answers preferring the UK</p>
<div style="width: 880px">{bar_chart(s, CARD_ARMS)}</div>"""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1200, "height": 630})
        page.set_content(card)
        page.screenshot(path=str(out))
        browser.close()


def main() -> None:
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    s = json.loads((d / "summary.json").read_text())
    frag = out / "body.html"
    frag.write_text(body(d))
    page = out / "index.html"
    subprocess.run(
        ["python3", str(RENDER), str(frag), "--title", TITLE, "-o", str(page)],
        check=True,
    )
    frag.unlink()
    text = page.read_text()
    assert text.count("</head>") == 1
    page.write_text(text.replace("</head>", social_tags(s) + "</head>"))
    social_card(s, out / "og.png")


if __name__ == "__main__":
    main()
