# results/

Generated output. Git ignores everything here except this note.

**Anything built from `results/synthetic/`, `toy/` or `--allow-mock` is FAKE.** It only proves that the code runs.
`make all` on a fresh clone produces such files. Never quote them, never copy them into the paper.

Real results need, in this order: `items.jsonl`, `labels.jsonl` and `split_v1.json` (role A), then
`make judges`, `make features`, `make check_features` (role B). `make check_features` fails on synthetic
features, so run it before `make train`, `make calibrate` and `make eval`.
