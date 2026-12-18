# Project proposal (one page; paste into the course LaTeX template)

**Working title:** Do LLM Judges Understand Egyptian Arabic? A Dialect-Aware Reliability Study with Human Validation

**Problem and why it matters.** LLMs are widely used to judge the quality of generated text, but their reliability is
mostly checked in English. Arabic is spoken in many dialects, and Egyptian Arabic is the variety most people actually
write and speak. If judges are less reliable or more lenient on dialect text, evaluations of Arabic systems built
on them are biased.

**Hypothesis.** On parallel content, an LLM judge agrees less with human raters and scores more generously on Egyptian
Arabic than on Modern Standard Arabic (MSA). A dialect-aware correction (per-dialect calibration, then a small neural
fusion scorer that combines a text encoder with the judge's score distribution) reduces this gap. We state it as a
hypothesis: the data may refute it, and a negative result will be reported.

**Closest papers and how we differ.** (1) "Structural vs Cultural Reasoning" (AACL 2026) compares judges with human
ratings in Arabic, Bengali and Spanish; it treats Arabic as one language, does not separate dialects, and names
calibration as future work. (2) "Lower-Resource, Higher Scores: Language Bias in LLM Evaluators" (arXiv 2607.14480)
shows judges score lower-resource languages more generously across 23 languages, without human ratings in that
analysis, with a scalar per-language offset as the only fix, and without dialects. We add: parallel MSA and
Egyptian items with our own human ratings, bias and position bias per variety, and a learned dialect-aware
correction. [Verify both references and add the other close work before submitting.]

**Data, baselines, metrics.** About 100 prompts written in both varieties, with responses from two open models and
an Egyptian rewrite reviewed by a native speaker (about 400 items), each rated 1-5 by 2-3 annotators; splits by prompt.
Judges: two open-weight models (about 7B, 4-bit), with Arabic and English instructions. Baselines: raw judge score,
global and per-dialect isotonic calibration, length-only, judge features only. Metrics: Spearman, Kendall, quadratic
weighted kappa, mean bias, position flip rate, and the MSA-Egyptian gap with prompt-level bootstrap intervals; the
neural model uses 5 seeds. Human inter-annotator agreement is reported as the ceiling.

**Compute.** Free Colab or Kaggle GPUs (T4 or P100). Judges run in 4-bit and their outputs are cached; the encoder
is a base-size Arabic model with only its top layers trained, so one run takes minutes.

**Venue.** Target: ACL Rolling Review (main track), subject to the next deadline. Fallback: an Arabic NLP workshop
(deadline to be confirmed). Instructor approval is required before any submission.
