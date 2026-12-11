# Team guide: find your part

Each role has its own branch. Your checklist lives on your branch, in `docs/team/`.
To see it: `git fetch origin`, then `git checkout <your branch>`, then open your file.
Day numbers follow the course guide (Day 1 = release day).

| Role | Name | GitHub | Owns (folders) | Your branch | Your checklist (on that branch) |
|---|---|---|---|---|---|
| A. Data and annotation | TODO | @TODO | `src/generate/`, `data/`, `docs/annotation_guidelines.md` | `feat/data-and-annotation` | `docs/team/A-data.md` |
| B. Judge pipeline and repo | TODO | @TODO | `src/judge/`, `configs/judges/`, `configs/prompts/`, `Makefile`, `requirements.txt`, `README.md` | `chore/judge-pipeline` | `docs/team/B-judge-pipeline.md` |
| C. Evaluation and statistics | TODO | @TODO | `src/eval/`, `results/` | `feat/evaluation-metrics` | `docs/team/C-evaluation.md` |
| D. Deep learning model | TODO | @TODO | `src/model/`, `configs/model/` | `feat/fusion-model` | `docs/team/D-model.md` |
| E. Baselines, writing, venue | TODO | @TODO | `src/calibrate/`, `paper/` | `docs/baselines-and-writing` | `docs/team/E-baselines-writing.md` |

## Key dates
- Day 7: one-page proposal
- Day 19: full draft with main results (mock review)
- Day 26: final submission (PDF, LaTeX source, tagged commit, peer evaluations)
- Days 28-30: presentation (12 min talk + 5 min Q&A, every member presents)

## Freeze points
- Day 10: data schema
- Day 14: metric definitions
- Day 15: train/dev/test splits (before anyone looks at test results)

## Checklist for everyone
- [ ] Commit your own work from Day 1, through Pull Requests (no direct push to `main`)
- [ ] Every PR is reviewed by at least one teammate
- [ ] Never commit API keys, model weights, or annotators' personal data
- [ ] Every experiment you run has a config file and a fixed seed
- [ ] Tune hyperparameters on the dev split only; the test split is scored once
- [ ] Check every reference you cite against arXiv or the publisher page
- [ ] Write your line for the Author Contributions section (by Day 24)
- [ ] Submit your confidential peer evaluation (Day 26)
- [ ] Be able to explain the whole method, not only your part (Q&A)
