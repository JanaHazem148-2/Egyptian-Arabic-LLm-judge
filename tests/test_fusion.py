import pytest

torch = pytest.importorskip("torch")
from types import SimpleNamespace

from src.model.fusion import FusionScorer, consistency_loss, freeze_all_but_top


class DummyEncoder(torch.nn.Module):
    """Stands in for a Hugging Face encoder so no model has to be downloaded."""

    def __init__(self, hidden=16):
        super().__init__()
        self.emb = torch.nn.Embedding(100, hidden)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


def test_forward_range_and_shape():
    m = FusionScorer(DummyEncoder(16), 16, feat_dim=7)
    out = m(dialect=torch.tensor([0, 1]), input_ids=torch.randint(0, 100, (2, 5)),
            attention_mask=torch.ones(2, 5), feats=torch.rand(2, 7))
    assert out.shape == (2,)
    assert ((out >= 1) & (out <= 5)).all()


def test_features_only_model():
    m = FusionScorer(None, 0, feat_dim=7, use_text=False)
    out = m(dialect=torch.tensor([0]), feats=torch.rand(1, 7))
    assert out.shape == (1,)


def test_consistency_loss_zero_when_equal_and_masked():
    a = torch.tensor([3.0, 4.0])
    assert consistency_loss(a, a, torch.ones(2)) == 0
    assert consistency_loss(a, a + 5, torch.zeros(2)) == 0


def test_freeze_all_but_top_without_layers_freezes_everything():
    enc = DummyEncoder()
    freeze_all_but_top(enc, 2)
    assert not any(p.requires_grad for p in enc.parameters())
