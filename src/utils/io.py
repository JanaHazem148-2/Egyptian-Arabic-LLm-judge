import json
from pathlib import Path

import pandas as pd
import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_split(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_items(cfg):
    """Items joined with human labels, plus a 'split' column from the prompt-level split file.

    Columns: item_id, pair_id, prompt_id, dialect ('msa'|'egy'), prompt, response, generator,
    human_score, n_annotators, split ('train'|'dev'|'test').
    """
    items = pd.DataFrame(read_jsonl(cfg["paths"]["items"]))
    labels = pd.DataFrame(read_jsonl(cfg["paths"]["labels"]))
    df = items.merge(labels, on="item_id", how="inner", validate="one_to_one")
    split = load_split(cfg["paths"]["split"])
    prompt_to_split = {p: name for name, ids in split.items() for p in ids}
    df["split"] = df["prompt_id"].map(prompt_to_split)
    if df["split"].isna().any():
        missing = df.loc[df["split"].isna(), "prompt_id"].unique()[:5]
        raise ValueError(f"Some prompt_ids are not in the split file, e.g. {list(missing)}")
    df["resp_len"] = df["response"].str.len()
    return df


def judge_output_path(cfg, judge, variant):
    return Path(cfg["paths"]["judge_outputs"]) / f"{judge}__{variant}.jsonl"


def load_judge_scores(cfg, judge, variant):
    """Judge outputs as a DataFrame: item_id, p1..p5, expected."""
    return pd.DataFrame(read_jsonl(judge_output_path(cfg, judge, variant)))
