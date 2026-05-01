"""Data ingestion package."""

from .loader import load_all, RawDataset

__all__ = ["load_all", "RawDataset"]