"""Build the review dataset from data/raw into data/processed.

Usage (from the repo root):
    pip install -e .
    python scripts/build_dataset.py
"""
import logging

from northfield.config import BuildConfig
from northfield.data.build import build

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(BuildConfig())
