# Role A: Data and annotation lead

**Owns:** `src/generate/`, `data/`, `docs/annotation_guidelines.md`
**Paper sections:** Datasets paragraph, data and licence limitations, reproducibility checklist items 8-9 (with E)
**Hands off to:** B (items), C and D (labels and splits)

## Days 1-7
- [ ] Read the closest papers (AACL 2026 Arabic judge study, COLM 2026 language-bias paper)
- [ ] Pick 2-3 open instruct models with Arabic support; check each licence
- [ ] Draft the 1-5 rubric and the annotation guidelines
- [ ] Start recruiting 2-3 annotators, including a native Egyptian speaker
- [ ] Write the item/label schema in `data/README.md`

## Days 8-14
- [ ] Generate responses of varied quality
- [ ] Build the parallel MSA and Egyptian-dialect set; native speaker checks the dialect text
- [ ] Run a pilot annotation round (about 20 items) and revise the guidelines
- [ ] Freeze the schema (Day 10)
- [ ] Start full labeling

## Days 15-19
- [ ] Finish labeling
- [ ] Compute inter-annotator agreement; resolve disagreements with a rule written in the guidelines
- [ ] Build the unlabeled pool (thousands of items) for pseudo-label pretraining
- [ ] Deliver `data/splits/split_v1.json`, split by prompt so MSA/EGY pairs stay together (Day 15)

## Days 20-25
- [ ] Document consent, annotator pay and data licences
- [ ] Use anonymous annotator IDs everywhere
- [ ] Write the Datasets section and the data limitations

## Done when
- [ ] Schema, labels and splits are in the repo and documented in `data/README.md`
- [ ] Agreement numbers are reported

## Be ready to answer
- How were items and labels produced, and how were disagreements resolved?
- Why is the dialect text natural, and how did you check it?
