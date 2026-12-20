from pathlib import Path

import pytest

from analytics_toolkit import load_config
from analytics_toolkit.data_io import load_table

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return load_config(ROOT / "configs" / "credit_risk.yaml")


@pytest.fixture(scope="session")
def df(cfg):
    return load_table(cfg.path)
