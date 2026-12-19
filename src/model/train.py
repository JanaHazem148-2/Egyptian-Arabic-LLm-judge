"""Train the fusion scorer for one seed and write predictions for every item.

Usage: python -m src.model.train --config configs/model/fusion.yaml --seed 0
Output: results/predictions/fusion_seed{seed}.csv (item_id, pred). Tune on dev only; the test split is
scored by src.eval.main_table. UNTESTED on real models: run with --limit 40 --epochs 1 first.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader

from src.model.fusion import FusionScorer, consistency_loss, freeze_all_but_top
from src.utils.io import ensure_dataset, load_config, load_items
from src.utils.seed import set_seed

DIALECT_ID = {"msa": 0, "egy": 1}


def feature_matrix(df, feats, judge, variant):
    """p1..p5, expected/5 and scaled log length for one judge and prompt variant."""
    f = feats.set_index("item_id").loc[df["item_id"]]
    cols = [f"{judge}_{variant}_p{k}" for k in range(1, 6)]
    x = np.concatenate(
        [f[cols].values, f[[f"{judge}_{variant}_expected"]].values / 5.0, np.log1p(f[["resp_len"]].values) / 8.0],
        axis=1,
    )
    return x.astype("float32")


class Rows(torch.utils.data.Dataset):
    """One item plus its partner (the other dialect of the same pair_id), if there is one."""

    def __init__(self, df, X):
        self.df = df.reset_index(drop=True)
        self.X = X
        index = {(r.pair_id, r.dialect): i for i, r in enumerate(self.df.itertuples())}
        other = {"msa": "egy", "egy": "msa"}
        self.partner = [index.get((r.pair_id, other[r.dialect]), -1) for r in self.df.itertuples()]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return i


def make_batch(rows, idx, tok, max_length, device):
    def enc(ids):
        sub = rows.df.iloc[ids]
        if tok is None:  # judge-features-only smoke run: the encoder is not used
            return {"feats": torch.tensor(rows.X[ids]).to(device),
                    "dialect": torch.tensor([DIALECT_ID[d] for d in sub["dialect"]]).to(device)}
        t = tok(list(sub["prompt"]), list(sub["response"]), truncation=True, max_length=max_length,
                padding=True, return_tensors="pt")
        return {
            "input_ids": t["input_ids"].to(device),
            "attention_mask": t["attention_mask"].to(device),
            "feats": torch.tensor(rows.X[ids]).to(device),
            "dialect": torch.tensor([DIALECT_ID[d] for d in sub["dialect"]]).to(device),
        }

    own = enc(idx)
    pidx = [rows.partner[i] for i in idx]
    mask = torch.tensor([1.0 if p >= 0 else 0.0 for p in pidx]).to(device)
    partner = enc([p if p >= 0 else i for p, i in zip(pidx, idx)])
    y = torch.tensor(rows.df["human_score"].values[idx], dtype=torch.float32).to(device)
    return own, partner, mask, y


@torch.no_grad()
def predict_all(model, rows, tok, cfg, device):
    model.eval()
    preds = np.zeros(len(rows))
    for s in range(0, len(rows), cfg["batch_size"]):
        idx = list(range(s, min(s + cfg["batch_size"], len(rows))))
        own, _, _, _ = make_batch(rows, idx, tok, cfg["max_length"], device)
        preds[idx] = model(**own).cpu().numpy()
    return preds


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N items (smoke test)")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = ensure_dataset(load_config(args.config))
    seed = cfg["seed"] if args.seed is None else args.seed
    seed = 42 if seed is None else seed
    if args.epochs:
        cfg["epochs"] = args.epochs
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import AutoModel, AutoTokenizer

    df = load_items(cfg)
    if args.limit:
        df = df.head(args.limit)
    feats = pd.read_csv(cfg["paths"]["features"])
    X = feature_matrix(df, feats, cfg["features_judge"], cfg["features_variant"])
    try:
        tok = AutoTokenizer.from_pretrained(cfg["encoder_name"])
        encoder = AutoModel.from_pretrained(cfg["encoder_name"])
        freeze_all_but_top(encoder, cfg["trainable_top_layers"])
        hidden_size = encoder.config.hidden_size
    except Exception as e:  # no GPU / no network / encoder unavailable: features-only smoke run
        print(f"WARNING: encoder '{cfg['encoder_name']}' could not be loaded ({e}); training the "
              "judge-features-only variant instead. Its predictions are a smoke run, not a result.")
        tok, encoder, hidden_size = None, None, 0
        cfg["use_text_encoder"] = False
    model = FusionScorer(
        encoder, hidden_size, X.shape[1], cfg["hidden_dim"], cfg["dropout"],
        cfg["use_text_encoder"], cfg["use_judge_features"],
    ).to(device)

    enc_params = [p for p in (model.encoder.parameters() if model.encoder is not None else []) if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.dialect_emb.parameters())
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": cfg["lr"]}, {"params": head_params, "lr": cfg["head_lr"]}],
        weight_decay=cfg["weight_decay"],
    )
    mse = nn.MSELoss()

    split = df["split"].values
    train_rows = Rows(df[split == "train"], X[split == "train"])
    dev_rows = Rows(df[split == "dev"], X[split == "dev"])
    all_rows = Rows(df, X)

    best_rho, best_state = -2.0, None
    for epoch in range(cfg["epochs"]):
        model.train()
        loader = DataLoader(range(len(train_rows)), batch_size=cfg["batch_size"], shuffle=True,
                            collate_fn=lambda b: list(b))
        total = 0.0
        for idx in loader:
            own, partner, mask, y = make_batch(train_rows, idx, tok, cfg["max_length"], device)
            pred = model(**own)
            loss = mse(pred, y)
            if cfg["use_consistency_loss"]:
                loss = loss + cfg["consistency_weight"] * consistency_loss(pred, model(**partner), mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        dev_pred = predict_all(model, dev_rows, tok, cfg, device)
        rho = float(spearmanr(dev_rows.df["human_score"], dev_pred).statistic) if len(dev_rows) > 2 else 0.0
        print(f"epoch {epoch}  train loss {total / len(train_rows):.4f}  dev spearman {rho:.3f}")
        if best_state is None or rho > best_rho:  # model selection on dev only
            best_rho = rho
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    out = pd.DataFrame({"item_id": all_rows.df["item_id"], "pred": predict_all(model, all_rows, tok, cfg, device)})
    out_dir = Path(cfg["paths"]["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"fusion_seed{seed}"
    if not cfg["use_text_encoder"]:
        name = f"judgefeat_seed{seed}"
    out.to_csv(out_dir / f"{name}.csv", index=False)
    print(f"wrote {out_dir / (name + '.csv')} (best dev spearman {best_rho:.3f})")


if __name__ == "__main__":
    main()
