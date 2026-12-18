"""Neural fusion scorer: text encoder embedding + judge features + dialect -> score in [1, 5].

The encoder is passed in, so the model can be unit-tested with a tiny fake encoder (no downloads).
"""
import torch
from torch import nn


class FusionScorer(nn.Module):
    def __init__(
        self,
        encoder,
        hidden_size,
        feat_dim,
        hidden_dim=128,
        dropout=0.2,
        use_text=True,
        use_feats=True,
        n_dialects=2,
        dialect_dim=8,
    ):
        super().__init__()
        if not (use_text or use_feats):
            raise ValueError("Use at least one of text or judge features")
        self.encoder = encoder if use_text else None
        self.use_text, self.use_feats = use_text, use_feats
        self.dialect_emb = nn.Embedding(n_dialects, dialect_dim)
        in_dim = dialect_dim + (hidden_size if use_text else 0) + (feat_dim if use_feats else 0)
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, dialect, input_ids=None, attention_mask=None, feats=None):
        parts = [self.dialect_emb(dialect)]
        if self.use_text:
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
            parts.append(h)
        if self.use_feats:
            parts.append(feats)
        z = torch.cat(parts, dim=-1)
        return 1.0 + 4.0 * torch.sigmoid(self.head(z).squeeze(-1))


def freeze_all_but_top(encoder, n_layers):
    """Freeze the encoder except its last n_layers transformer layers (BERT-style models)."""
    for p in encoder.parameters():
        p.requires_grad = False
    layers = getattr(getattr(encoder, "encoder", None), "layer", None)
    if layers is not None and n_layers > 0:
        for layer in layers[-n_layers:]:
            for p in layer.parameters():
                p.requires_grad = True


def consistency_loss(pred_a, pred_b, mask):
    """Penalise different scores for the MSA and Egyptian versions of the same content.

    mask is 1 where a partner exists, 0 otherwise. Whether this is a good idea depends on the human
    labels (the two versions may really deserve different scores), so it is an ablation.
    """
    diff = (pred_a - pred_b) ** 2 * mask
    return diff.sum() / mask.sum().clamp(min=1.0)
