"""Statistics over sites."""

from typing import NamedTuple, TypeVar

import numpy as np
import pandas as pd

SeriesOrFrame = TypeVar("SeriesOrFrame", pd.Series, pd.DataFrame)


class Estimate(NamedTuple):
    mean: float
    low: float
    high: float


def log2_ratio(a: SeriesOrFrame, b: SeriesOrFrame) -> SeriesOrFrame:
    """log2((b + 1) / (a + 1)): 1 means doubled, -1 halved. The 1 admits zeros."""
    return (b + 1).apply(np.log2) - (a + 1).apply(np.log2)


def site_mean(
    values: pd.Series, weights: pd.Series | None = None, resamples: int = 2000
) -> Estimate:
    """Mean over sites, or sum(values) / sum(weights), with its 95 % interval.

    ``values`` has one entry per site. The bootstrap draws whole sites: the rows of
    one page depend on each other, so resampling rows would treat a page with 10,000
    calls as 10,000 observations and give an interval that is far too narrow.
    """
    x = values.to_numpy(float)
    w = np.ones_like(x) if weights is None else weights.to_numpy(float)
    if not w.sum():
        return Estimate(np.nan, np.nan, np.nan)
    rng = np.random.default_rng(0)
    draws = (rng.integers(0, len(x), len(x)) for _ in range(resamples))
    with np.errstate(invalid="ignore", divide="ignore"):
        means = [x[i].sum() / w[i].sum() for i in draws]
    low, high = np.nanquantile(means, [0.025, 0.975])
    return Estimate(float(x.sum() / w.sum()), float(low), float(high))


def column_means(sites: pd.DataFrame, name: str) -> pd.DataFrame:
    """site_mean() of each column, as columns ``name``, ``name low``, ``name high``."""
    means = {column: site_mean(sites[column]) for column in sites}
    return pd.DataFrame.from_dict(
        means, orient="index", columns=[name, f"{name} low", f"{name} high"]
    )
