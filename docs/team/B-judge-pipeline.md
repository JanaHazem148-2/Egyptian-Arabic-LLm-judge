# Role B: Judge pipeline and repository lead

**Owns:** `src/judge/`, `configs/judges/`, `configs/prompts/`, `Makefile`, `requirements.txt`, `README.md`
**Paper sections:** Implementation details, Compute
**Hands off to:** C, D, E (cached judge outputs and features)

## Days 1-7
- [ ] Create the repo structure, protect `main`, add all members
- [ ] Write `requirements.txt` with pinned versions
- [ ] Run one open-weight judge on 10 items and time it
- [ ] Test score-token parsing on Arabic outputs

## Days 8-14
- [ ] Prompt templates: Arabic and English, with and without a reference answer
- [ ] Pointwise scoring: read the probability distribution over scores 1-5
- [ ] Pairwise scoring in both orders (for position bias)
- [ ] Disk cache for every judge output
- [ ] Run all judges on all items
- [ ] Export the features file for D: five probabilities per judge plus response length (Day 14)

## Days 15-19
- [ ] Final cached features for the full dataset
- [ ] Fixed seeds and one config per experiment
- [ ] `Makefile` targets for every table and figure

## Days 20-25
- [ ] Clean-machine test: a fresh Colab runs the README from scratch
- [ ] One command per table and figure, verified
- [ ] Write Implementation details and Compute (GPU type, hours per run, total)

## Done when
- [ ] README reproduces every table and figure
- [ ] No keys, weights or personal data in the history

## Be ready to answer
- How exactly is a judge score computed, and why from probabilities?
- How do you detect position bias, and what does caching change?
