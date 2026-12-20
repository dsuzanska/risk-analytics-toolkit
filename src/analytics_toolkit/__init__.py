"""Data Quality & Risk Analytics Toolkit.

One pipeline, swappable datasets: every step reads its settings from a
YAML config (see ``configs/``), so the same code runs on credit, transaction,
HR or sales data.
"""

from .config import DatasetConfig, load_config
from .pipeline import AnalysisResult, run_analysis

__all__ = ["DatasetConfig", "load_config", "AnalysisResult", "run_analysis"]
__version__ = "0.1.0"
