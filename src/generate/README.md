Role A. `generate_responses.py` creates candidate responses with open models, then an Egyptian rewrite of each one.
It needs a GPU and has NOT been run on real models yet: run it with `--limit 5` first and read the output.
Prompts are written by humans in both varieties in `data/raw/prompts.jsonl` (see `data/README.md`).
