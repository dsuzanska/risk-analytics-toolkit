import pandas as pd
import pytest

from analytics_toolkit import run_analysis
from analytics_toolkit.config import DatasetConfig, infer_config
from analytics_toolkit.profiling import profile
from analytics_toolkit.report import render_markdown, write_report


def test_profile_has_one_row_per_column(df):
    assert list(profile(df)["column"]) == list(df.columns)


def test_full_pipeline_on_sample(df, cfg, tmp_path):
    res = run_analysis(cfg, df)
    assert res.model is not None
    assert 0.6 < res.model.auc < 1.0  # synthetic signal is learnable
    assert len(res.segments) == cfg.n_segments
    assert set(res.fairness["attribute"]) == {"region"}
    path = write_report(res, tmp_path)
    assert "Data quality" in path.read_text(encoding="utf-8")


def test_pipeline_without_target_skips_model():
    data = pd.DataFrame({"a": range(20), "b": [x * 2.0 for x in range(20)]})
    res = run_analysis(DatasetConfig(name="t", numeric=["a", "b"], n_segments=2), data)
    assert res.model is None
    assert "Baseline model" not in render_markdown(res)


def test_infer_config_splits_types():
    data = pd.DataFrame({"n": [1.0, 2.0], "c": ["x", "y"], "y": [0, 1]})
    cfg = infer_config(data, target="y")
    assert cfg.numeric == ["n"] and cfg.categorical == ["c"]


def test_unknown_config_key_is_rejected():
    with pytest.raises(ValueError, match="Unknown config keys"):
        DatasetConfig.from_dict({"name": "t", "tagret": "y"})
