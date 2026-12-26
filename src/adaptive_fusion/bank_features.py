"""Features of the base models for the Bank Marketing data.

Numbers are used as they are, and the models scale them on their own training rows. Every text
becomes one column with 0 and 1 per category. The categories are learned from chosen rows only, and
a category that is not there gives zeros in all columns of its text.
"""

from collections.abc import Callable, Sequence

import numpy as np

NOT_CONTACTED = 999  # the value of pdays that means "no number of days"

Columns = dict[str, np.ndarray]


def _same(name: str) -> Callable[[Columns], np.ndarray]:
    return lambda columns: columns[name]


# To change the features, edit these tables and the lists in the [bank.features] section.
NUMBERS: dict[str, Callable[[Columns], np.ndarray]] = {
    "age": _same("age"),
    "campaign": _same("campaign"),
    "previous": _same("previous"),
    # The number of days itself is not used. Some clients with previous > 0 have no number of days.
    "pdays_known": lambda columns: (columns["pdays"] != NOT_CONTACTED).astype(float),
    # They describe the period of the call and were probably not published yet on that day.
    "emp.var.rate": _same("emp.var.rate"),
    "cons.price.idx": _same("cons.price.idx"),
    "cons.conf.idx": _same("cons.conf.idx"),
    "euribor3m": _same("euribor3m"),
    "nr.employed": _same("nr.employed"),
}
TEXTS = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "day_of_week",
    "poutcome",
)

Categories = dict[str, tuple[str, ...]]


def learn_categories(columns: Columns, names: Sequence[str], rows: slice) -> Categories:
    """Return the categories of every text in the given rows, in alphabetical order.

    "unknown" is a category like any other.
    """
    unknown = [name for name in names if name not in NUMBERS and name not in TEXTS]
    if unknown:
        raise ValueError(f"unknown features: {', '.join(unknown)}")
    return {n: tuple(np.unique(columns[n][rows]).tolist()) for n in names if n in TEXTS}


def feature_columns(names: Sequence[str], categories: Categories) -> list[str]:
    """Return the names of all columns of X, for example "job=student"."""
    result = []
    for name in names:
        result += [f"{name}={c}" for c in categories[name]] if name in TEXTS else [name]
    return result


def build_features(columns: Columns, names: Sequence[str], categories: Categories) -> np.ndarray:
    """Return X with one row per call and the columns from feature_columns."""
    parts = []
    for name in names:
        if name in TEXTS:
            parts += [(columns[name] == category).astype(float) for category in categories[name]]
        else:
            parts.append(NUMBERS[name](columns))
    return np.column_stack(parts)
