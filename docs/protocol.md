# Evaluation protocol (fixed before anyone looks at test results)

## Research questions

- **RQ1.** Does judge reliability (agreement with humans, score bias) differ between MSA and Egyptian Arabic on
  parallel content?
- **RQ2.** Which factors explain it: judge size or family, language of the instructions, reference answer, rubric?
- **RQ3.** Does a dialect-aware correction (per-dialect calibration, then the neural fusion scorer) reduce the gap, and
  where does it still fail?

## Data and splits

Items are (prompt, response, variety) with a mean human score on a 1-5 scale. Splits are by `prompt_id`
(`data/splits/split_v1.json`). Tune on dev only. Score test once, at the end.

## Judges

Open-weight judges, frozen. The judge score is the expected value of the probability distribution over the tokens
`1`-`5` after the prompt (`src/judge/scoring.py`). This is deterministic, so there is no seed variation. Variants:
instruction language (`ar`, `en`), with or without a reference answer, judge size. Position bias uses pairwise
comparison in both orders (`--pairwise`).

## Metrics (definitions are frozen on Day 14)

| Metric | Definition |
|---|---|
| Spearman, Kendall | rank correlation between judge score and mean human score, per variety |
| QWK | quadratic weighted kappa after rounding both scores to 1-5 |
| Bias | mean of (judge score minus human score). Positive means more generous than humans |
| Gap | metric on MSA minus the same metric on Egyptian, on the same prompts |
| Position flip rate | share of response pairs whose winner changes when the order is swapped |
| Human ceiling | inter-annotator agreement (the upper bound for any judge) |

## Uncertainty

Bootstrap over `prompt_id` (1000 resamples), so the MSA and Egyptian versions of a prompt stay together. Gaps are
tested with the same resamples (paired). The neural model is trained with 5 seeds; report mean and std over seeds.

## Systems compared (same tuning budget for all)

1. Raw judge score
2. Global isotonic calibration (fit on dev)
3. Per-dialect isotonic calibration (fit on dev)
4. Length-only baseline
5. Judge features only (neural head, no text)
6. Fusion: encoder + judge features + dialect
7. Fusion + consistency loss (ablation)

## Rules

- Hyperparameters are chosen on dev only; record the budget (number of trials) in Appendix B.
- Report negative results.
- Never copy baseline numbers from other papers.
