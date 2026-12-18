# Role D: Deep learning model lead

**Owns:** `src/model/`, `configs/model/`
**Paper sections:** Method (problem formulation, model, Algorithm 1), Related Work (with E), Appendix B hyperparameters
**Depends on:** B (judge features), A (labels, splits)

## Days 1-7
- [ ] Read the closest papers
- [ ] Draft Section 3.1: formal problem and every symbol
- [ ] Shortlist Arabic encoders that cover dialect text; check availability and licences

## Days 8-14
- [ ] Encoder-only baseline on the pilot set
- [ ] Fusion model v1: encoder embedding + judge features + MLP head (ordinal or regression)
- [ ] Adapt only top layers or LoRA adapters (small data)
- [ ] Config switches for consistency loss and pseudo-label pretraining

## Days 15-19
- [ ] Prompt-grouped cross-validation on dev, 5 seeds
- [ ] Ablations: encoder only, judge features only, fusion, + consistency loss, + pseudo-label pretraining
- [ ] Tune on dev only; record the tuning budget

## Days 20-25
- [ ] Final test run, once
- [ ] Hyperparameter table (Appendix B), search ranges included
- [ ] Write Method, Algorithm 1, and the Related Work differences

## Done when
- [ ] Method is precise enough to re-implement from the paper alone
- [ ] Baselines got the same tuning budget as your model

## Be ready to answer
- Why this architecture, and what does each part contribute?
- What happens without judge features, and without the consistency loss?
