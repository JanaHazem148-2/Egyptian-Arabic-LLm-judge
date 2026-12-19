# Role A files (data and annotation lead)

Everything Role A owns in the repo (`data/`, `docs/annotation_guidelines.md`, `src/generate/`), plus the scripts Role A runs
and the AraDiCE prompt loader. Paths match the main repo, so copy the folders over it.

- `data/`: prompts (200 MSA/Egyptian pairs), review sheet, rating template, provenance checklist, README with schema and limitations
- `src/generate/`: response generation (needs a GPU; not run on real models yet)
- `src/data/aradice.py` + `tests/test_aradice.py`: load `QCRI/AraDiCE` (not run against the real dataset; run `--inspect` first)
- `scripts/`: `make_split.py`, `merge_annotations.py`, and the Role A notebook
- `src/utils/io.py`, `src/utils/seed.py`: small helpers the scripts import
- Still pending (needs people or a GPU): responses, native-speaker review, ratings, agreement, unlabeled pool, split, consent, licences
