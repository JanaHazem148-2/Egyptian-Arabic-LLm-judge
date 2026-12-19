"""Role B hand-off contract: feature schema, no silent fake outputs, pool scoring, pairwise -> metrics."""
import json
import pandas as pd
import pytest
from scripts import make_toy_data
from src.eval.metrics import first_position_preference, position_flip_rate
from src.judge import features, run_judges, validate_features
from src.utils.io import load_config, read_jsonl, write_jsonl


@pytest.fixture(autouse=True)
def toy_judge_config(tmp_path, monkeypatch):
    """The toy eval config names a judge 'toyjudge' that has no file in configs/judges/."""
    d = tmp_path / "judges"; d.mkdir()
    (d / "toyjudge.yaml").write_text("name: toyjudge\nmodel_id: none\nbatch_size: 4\n")
    monkeypatch.setattr(run_judges, "JUDGE_DIR", d)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    out = tmp_path_factory.mktemp("toy")
    make_toy_data.main(["--out", str(out), "--seed", "0", "--n-prompts", "12"])
    cfg_path = str(out / "eval_toy.yaml")
    features.main(["--config", cfg_path])
    return out, cfg_path, load_config(cfg_path)


def test_features_meet_contract(toy):
    _, cfg_path, cfg = toy
    df = pd.read_csv(cfg["paths"]["features"])
    ids = [r["item_id"] for r in read_jsonl(cfg["paths"]["items"])]
    assert validate_features.validate(df, cfg["judges"], cfg["prompt_variants"], ids) == []


def test_validator_catches_problems(toy):
    _, _, cfg = toy
    df = pd.read_csv(cfg["paths"]["features"])
    j, v = cfg["judges"][0], cfg["prompt_variants"][0]
    assert validate_features.validate(df.drop(columns=[f"{j}_{v}_expected"]), cfg["judges"], cfg["prompt_variants"])
    bad = df.copy(); bad.loc[0, f"{j}_{v}_p3"] += 0.3
    assert any("sum to 1" in e for e in validate_features.validate(bad, cfg["judges"], cfg["prompt_variants"]))
    bad = df.copy(); bad.loc[0, f"{j}_p1"] = float("nan")
    assert any("NaN" in e for e in validate_features.validate(bad, cfg["judges"], cfg["prompt_variants"]))
    errs = validate_features.validate(df, cfg["judges"], cfg["prompt_variants"], item_ids=df["item_id"].iloc[1:])
    assert any("match no item" in e for e in errs)


def test_validator_flags_synthetic(toy):
    _, cfg_path, cfg = toy
    with pytest.raises(SystemExit):
        validate_features.main(["--config", cfg_path])           # item ids contain 'toy'
    validate_features.main(["--config", cfg_path, "--allow-synthetic"])


def test_run_judges_refuses_missing_dataset_and_fake_fallback(tmp_path):
    cfg = load_config("configs/eval.yaml")
    cfg["paths"].update(items=str(tmp_path / "no.jsonl"), labels=str(tmp_path / "no2.jsonl"),
                        split=str(tmp_path / "no3.json"))
    p = tmp_path / "eval.yaml"
    import yaml; p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(FileNotFoundError):
        run_judges.main(["--config", str(p)])


def test_run_judges_refuses_mock_without_flag(toy, monkeypatch):
    _, cfg_path, _ = toy
    monkeypatch.setattr(run_judges.scoring, "load_judge", lambda c: (_ for _ in ()).throw(RuntimeError("no gpu")))
    with pytest.raises(SystemExit) as e:
        run_judges.main(["--config", cfg_path, "--limit", "4"])
    assert "Refusing to write fake outputs" in str(e.value)


def test_pool_scoring_and_features_without_labels(toy, tmp_path, monkeypatch):
    _, cfg_path, cfg = toy
    items = read_jsonl(cfg["paths"]["items"])[:8]
    pool = tmp_path / "pool.jsonl"
    write_jsonl(pool, items)
    out = tmp_path / "pool_judges"
    run_judges.main(["--config", cfg_path, "--items", str(pool), "--out-dir", str(out), "--allow-mock"])
    assert (out / "FAKE_MOCK_OUTPUTS.txt").exists()   # load_judge cannot load model 'none'
    feats = tmp_path / "pool_features.csv"
    features.main(["--config", cfg_path, "--items", str(pool), "--judge-outputs", str(out), "--out", str(feats)])
    df = pd.read_csv(feats)
    assert len(df) == 8
    assert validate_features.validate(df, cfg["judges"], cfg["prompt_variants"], [i["item_id"] for i in items]) == []
    with pytest.raises(SystemExit):   # pool outputs must not mix with the labeled ones
        run_judges.main(["--config", cfg_path, "--items", str(pool)])


def test_pairwise_rows_feed_the_position_metrics(toy, tmp_path):
    _, _, cfg = toy
    import pandas as pd
    df = pd.DataFrame(read_jsonl(cfg["paths"]["items"])).head(12)
    out = tmp_path / "pair.jsonl"
    jcfg = {"name": "j", "batch_size": 4}
    run_judges.run_pairwise(jcfg, "en", df, out, probs_fn=run_judges.mock_probs)
    pairs = pd.DataFrame(read_jsonl(out))
    assert {"pair_key", "order", "first_item", "second_item", "p_first"} <= set(pairs.columns)
    assert 0.0 <= position_flip_rate(pairs) <= 1.0
    assert 0.0 <= first_position_preference(pairs) <= 1.0


def test_validator_rejects_mocked_judge_outputs(toy, tmp_path):
    _, cfg_path, cfg = toy
    jd = tmp_path / "jo"; jd.mkdir(); (jd / "FAKE_MOCK_OUTPUTS.txt").write_text("fake")
    with pytest.raises(SystemExit):
        validate_features.main(["--config", cfg_path, "--judge-outputs", str(jd)])


def test_pairwise_runs_once_not_once_per_variant():
    """The pairwise template is English-only, so one run per prompt variant produced two identical files."""
    src = open(run_judges.__file__, encoding="utf-8").read()
    assert src.count('run_pairwise(jcfg, "en"') == 1
    body = src[src.index("for judge in resolve_judges"):]
    assert body.index("if args.pairwise:") > body.index("for variant in cfg")
    assert '"en", df, out_dir / f"{judge}__pairwise_en.jsonl"' in src
