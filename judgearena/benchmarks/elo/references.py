"""Read reference rating tables stored by earlier leaderboard releases."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from judgearena.artifacts import filenames


def read_reference_ratings(path: Path, manifest: Mapping[str, Any]) -> pd.DataFrame:
    """Load frozen scales, retaining group identities in older CSV releases."""
    if filenames.RATINGS in manifest["files"]:
        return pd.read_parquet(path / filenames.RATINGS)
    group_by = manifest.get("group_by")
    converters = {}
    if group_by:
        # CSV inference would turn a category such as "01" into the number 1.
        values = {str(value): value for value in manifest["groups"]}
        converters[group_by] = values.__getitem__
    return (
        pd.read_csv(path / filenames.RATINGS_CSV, converters=converters)
        if filenames.RATINGS_CSV in manifest["files"]
        else pd.DataFrame(columns=["method", "model", "rating"])
    )
