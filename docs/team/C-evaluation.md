# Role C: Evaluation and statistics lead

**Owns:** `src/eval/`, `results/`, all figures
**Paper sections:** Metrics, Results and Analysis, failure cases
**Depends on:** B (judge outputs), A (labels, splits), D and E (predictions)

## Days 1-7
- [ ] Read the closest papers
- [ ] Draft metric definitions: Spearman, Kendall, quadratic weighted kappa, per-dialect bias, position-flip rate, cross-judge agreement

## Days 8-14
- [ ] Implement the metrics with unit tests
- [ ] Grouped bootstrap that resamples prompts, so MSA/EGY pairs stay together
- [ ] Paired significance tests
- [ ] Freeze metric definitions (Day 14)
- [ ] First results on the pilot set

## Days 15-19
- [ ] Main results table with confidence intervals
- [ ] Ablation tables: prompt language, rubric, reference answer, judge size, model components
- [ ] Neural variants: mean and std over 5 seeds (with D)

## Days 20-25
- [ ] Error analysis and failure cases (RQ3)
- [ ] Control checks: length-only baseline; is the model just detecting dialect?
- [ ] Final figures with captions that state what the reader should see
- [ ] Write Results and Analysis

## Done when
- [ ] Every claim in the abstract has a specific table or figure behind it
- [ ] Negative results are reported

## Be ready to answer
- Why bootstrap over prompts, and why paired tests?
- Which result would change your conclusion?
