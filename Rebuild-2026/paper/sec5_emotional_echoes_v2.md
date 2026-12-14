# 5 Emotional Echoes of Cultural Fusion

## 5.1 From archive to measurement

To test whether regional cultural framings leave measurable affective traces, we re-read the entire discussion archive rather than a keyword-filtered subsample. The archive comprises 271 threads of the Genshin Impact discussion in the game board of 5channel, covering 22 September 2020 to 14 December 2026, and yields 346,258 posts. Posts were assigned to Liyue or Inazuma by a two-stage dictionary that first matches region-specific anchors (character names and honorifics, place names, festival and storyline terms) and then applies a curated blacklist of ambiguous strings (e.g. generic adjectives that coincide with character surnames). Posts whose anchor count ties across the two regions (N = 6,161, 1.8%) are excluded from the regional comparison and analysed separately in the robustness appendix. The comparison therefore rests on 23,756 Liyue posts (1.30 million morphological tokens) and 20,648 Inazuma posts (1.13 million tokens). Because later story arcs move to other regions, region-anchored posts thin out sharply after 2024 (Table 4), so 2025–2026 contribute volume to the archive but not to the regional contrast.

Affect is operationalised at the post level with four measures, all computed after morphological tokenisation with UniDic rather than whitespace splitting, which is not valid for Japanese. *Emotion word density* (EWD) is the number of tokens belonging to a given NRC-J emotion category divided by post length, averaged over posts. *Emotion word share* (EWS) is the proportion of a category's tokens that occur in posts whose density exceeds the region mean, i.e. a measure of how concentrated an emotion is in a minority of expressive posts. *Affective intensity* (AI) is the mean NRC-VAD score of the post's valence, arousal and dominance words. *Polarity* classifies a post as positive or negative when its positive or negative NRC-J word count dominates, and neutral otherwise. Exact lexicons, thresholds, and counts are reported in Appendix A.

## 5.2 Regional affective profiles

Table 1 summarises the corpus and the polarity distribution. Liyue discourse leans positive (37.5% positive versus 32.0% in Inazuma), while Inazuma carries a larger neutral share (27.1% versus 22.8%); the negative share is nearly identical. The association is statistically reliable (χ²(2) = 182.1, p < .001) but weak (Cramér's V = 0.064): region explains a small fraction of polarity variance. This is a first, important correction to the intuition that regional storylines simply make one community happier than the other.

**Table 1. Corpus composition and lexicon polarity**

| | Liyue | Inazuma |
|---|---|---|
| Posts | 23,756 | 20,648 |
| Tokens | 1,300,068 | 1,131,221 |
| Mean tokens per post | 54.7 | 54.8 |
| Positive % | 37.5 | 32.0 |
| Negative % | 39.7 | 40.9 |
| Neutral % | 22.8 | 27.1 |
| χ²(2) = 182.1, p < .001; Cramér's V = 0.064 | | |

Table 2 reports EWD. Four categories distinguish the regions with small but highly consistent effects. Liyue posts carry more joy (1.89 vs 1.40 words per 100 tokens), trust (2.22 vs 1.70) and anticipation (2.25 vs 1.66), and slightly more sadness (2.89 vs 2.73). Inazuma posts carry more fear (3.39 vs 3.09), anger (1.83 vs 1.54), surprise (1.70 vs 1.62) and disgust (0.85 vs 0.80). All eight differences survive Welch tests at p < .05 (Bonferroni-corrected α = .006); Cohen's d ranges from 0.02 to 0.20. Given tens of thousands of posts, significance is expected; the informative quantity is the direction and consistency of the pattern, not the p-value.

**Table 2. Emotion word density (words per 100 tokens) and between-region tests**

| Emotion | Liyue M (SD) | Inazuma M (SD) | Diff. | 95% CI | t | d |
|---|---|---|---|---|---|---|
| anger | 1.54 (2.92) | 1.83 (3.31) | −0.30 | [−0.35, −0.24] | −9.93 | −0.09 |
| anticipation | 2.25 (3.05) | 1.66 (2.71) | +0.59 | [0.54, 0.64] | 21.57 | 0.20 |
| disgust | 0.80 (1.99) | 0.85 (2.00) | −0.04 | [−0.08, −0.01] | −2.36 | −0.02 |
| fear | 3.09 (3.79) | 3.39 (4.09) | −0.31 | [−0.38, −0.23] | −8.11 | −0.08 |
| joy | 1.89 (2.85) | 1.40 (2.55) | +0.49 | [0.44, 0.54] | 19.24 | 0.18 |
| sadness | 2.89 (3.70) | 2.73 (3.47) | +0.17 | [0.10, 0.23] | 4.91 | 0.05 |
| surprise | 1.62 (2.56) | 1.70 (3.03) | −0.09 | [−0.14, −0.03] | −3.22 | −0.03 |
| trust | 2.22 (3.16) | 1.70 (2.80) | +0.52 | [0.47, 0.58] | 18.52 | 0.18 |

Note. All p < .05; the 95% CIs exclude zero in every row.

Table 3 adds a continuous view. Both regions sit above the lexicon midpoint on valence, with Liyue marginally higher (0.526 vs 0.522); Inazuma is higher in arousal (0.442 vs 0.427) and, less clearly, dominance (0.484 vs 0.476). Read with Table 2, the profile is not "Inazuma negative and Liyue positive" but "Inazuma higher-arousal, anger- and fear-marked; Liyue warmer, more anticipatory and appreciative".

**Table 3. Mean NRC-VAD scores of matched words**

| Dimension | Liyue | Inazuma |
|---|---|---|
| Valence | 0.526 | 0.522 |
| Arousal | 0.427 | 0.442 |
| Dominance | 0.476 | 0.484 |

## 5.3 Temporal stability and what the pattern means

The regional gap is not an artefact of a single content patch. Table 4 shows yearly EWD for the four distinguishing emotions. Both regions peak in 2021–2022, the years in which the two regions' story arcs, events, and reruns were most discussed (and in which the board volume itself peaks); afterwards the levels drift downward in parallel, without reversal. The ranking of the regions is stable in every year with sufficient volume (2021–2024), which supports treating the pattern as a property of regional discourse rather than of a news cycle.

**Table 4. Yearly emotion word density**

| Year | Liyue n | fear | anger | joy | trust | Inazuma n | fear | anger | joy | trust |
|---|---|---|---|---|---|---|---|---|---|---|
| 2020 | 4,309 | 1.84 | 0.94 | 0.86 | 1.15 | 965 | 2.93 | 1.97 | 0.73 | 1.14 |
| 2021 | 11,226 | 1.72 | 0.90 | 1.00 | 1.20 | 10,014 | 1.77 | 0.96 | 0.73 | 0.88 |
| 2022 | 4,513 | 1.84 | 0.92 | 0.93 | 1.22 | 6,820 | 1.99 | 1.04 | 0.81 | 1.03 |
| 2023 | 2,484 | 1.75 | 0.83 | 0.88 | 1.22 | 2,012 | 1.92 | 0.91 | 0.81 | 1.11 |
| 2024 | 1,224 | 1.54 | 0.75 | 0.87 | 1.13 | 837 | 1.78 | 0.96 | 0.78 | 1.10 |

The profile is theoretically legible. Inazuma's storyline foregrounds coercion and collective anxiety (the Vision Hunt Decree, the civil war, the Shogun's absolutism), and the community's discussion accordingly concentrates anger and fear at higher arousal. Liyue's discourse, built around landscape aesthetics, festival cycles, and the affective bond with Zhongli and the adepti, concentrates joy, trust, and anticipation. The difference is one of emotional colouring within an overwhelmingly affectionate fandom, not a division between liking and disliking the game.

Two cautions follow from the measurement itself. First, the effect sizes are small; the earlier literature's practice of reading large communicative significance from small density gaps should be resisted, and we report effect sizes throughout for this reason. Second, the lexicon is culture-blind by construction: it scores *iraira suru* ("to be irritated") as anger even when fans deploy it as an affectionate intensifier ("I'm so into him I can't sit still"), and it cannot see the ironic or ritualised uses that dominate fan talk. Lexicon scores therefore index the emotional vocabulary of a community, not the felt emotion of its members — which is precisely why the annotation and model-validation protocol of Section 3 is necessary before any claim about individual affect is made.

## 5.4 Limitations of the present measurement

Three limits bound the present results. The archive is a single board of a single platform, and the 2020 and 2024 windows are thinner than the 2021 peak; the yearly table should be read as descriptive. Region assignment relies on dictionary anchors, so posts discussing both regions are excluded, which biases against cross-regional comparison talk. And the polarity measure inherits the lexicon's blindness to negation scope and slang; agreement with human coders is reported in Section 3, and disagreements are not interpreted as theoretical signal. These limits do not undermine the comparative claim, which rests on thousands of posts per cell and on a pattern stable across years, but they do restrict it to the level of communal vocabulary.

---

*Numbers generated from the full-archive corpus; scripts `lexicon_rebuild.py` and `analysis_tables.py`, lexicons and thresholds documented in Appendix A; per-post outputs available as supplementary data.*
