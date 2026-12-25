"""Features of the base models for Elec2, and forecasts that only repeat the previous label.

The current price reveals the label, so a forecast for row i may use prices, demand and labels only
from rows before i. If labels are k batches late, everything is moved back by another 48 * k rows.

There are two versions of the features. "relative" compares the last prices and demand with their
mean over the last day, just as the label does. "levels" holds the prices and demand themselves.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from adaptive_fusion.elec2_data import DAY, batch_date
from adaptive_fusion.split import Periods


@dataclass(frozen=True, eq=False)
class Past:
    """Everything a feature may see. Row i belongs to the forecast for row i of the data.

    price and demand have shape (n, 48) and hold the last 48 known values, oldest first. Without a
    delay these are rows i-48 to i-1. Values from before the start of the data are nan.
    """

    price: np.ndarray
    demand: np.ndarray
    label: np.ndarray  # the last known label, as 0 or 1
    price_constant: float  # added to the standard deviation of the price
    hour: np.ndarray  # half-hour of the day, 0 to 47
    weekend: np.ndarray  # 1 on Saturday and Sunday


def _relative_price(past: Past, position: int) -> np.ndarray:
    """Return how many standard deviations one of the last 48 prices lies above their mean."""
    spread = past.price.std(axis=1) + past.price_constant
    return (past.price[:, position] - past.price.mean(axis=1)) / spread


def _relative_demand(past: Past, position: int) -> np.ndarray:
    # The range is compared with 0, because rounding may give equal values a tiny deviation.
    constant = np.flatnonzero(np.ptp(past.demand, axis=1) == 0)
    if len(constant):
        raise ValueError(
            f"demand did not change in the 48 values known for {len(constant)} rows, first row "
            f"{constant[0]}, so the relative demand cannot be calculated"
        )
    return (past.demand[:, position] - past.demand.mean(axis=1)) / past.demand.std(axis=1)


# To change the features, edit this table and the lists in the [elec2.features] section of the
# config.
FEATURES: dict[str, Callable[[Past], np.ndarray]] = {
    "price_relative_1": lambda past: _relative_price(past, -1),
    "price_relative_2": lambda past: _relative_price(past, -2),
    "price_relative_48": lambda past: _relative_price(past, 0),
    "demand_relative_1": lambda past: _relative_demand(past, -1),
    "demand_relative_48": lambda past: _relative_demand(past, 0),
    "previous_label": lambda past: past.label,
    "price_lag_1": lambda past: past.price[:, -1],
    "price_lag_2": lambda past: past.price[:, -2],
    "price_lag_48": lambda past: past.price[:, 0],
    # Exactly the threshold in the definition of the label, known before the row itself.
    "price_mean_48": lambda past: past.price.mean(axis=1),
    "price_std_48": lambda past: past.price.std(axis=1),
    "demand_lag_1": lambda past: past.demand[:, -1],
    "demand_lag_48": lambda past: past.demand[:, 0],
    "demand_mean_48": lambda past: past.demand.mean(axis=1),
    "time_sin": lambda past: np.sin(2 * np.pi * past.hour / DAY),
    "time_cos": lambda past: np.cos(2 * np.pi * past.hour / DAY),
    "weekend": lambda past: past.weekend,
}


def known_windows(values: np.ndarray, label_delay: int) -> np.ndarray:
    """Return for every row the last 48 values that are known when it is predicted.

    Row i holds the values from i - 48 - 48k to i - 1 - 48k, where k is label_delay.
    """
    padded = np.concatenate([np.full(DAY * (1 + label_delay), np.nan), values])
    return np.lib.stride_tricks.sliding_window_view(padded, DAY)[: len(values)]


def build_features(
    price: np.ndarray,
    demand: np.ndarray,
    y: np.ndarray,
    names: list[str],
    label_delay: int,
    price_constant: float,
) -> np.ndarray:
    """Return X with one column per name. Rows without a full history contain nan.

    y may be used only for the previous label. price_constant matters only for relative prices.
    """
    unknown = [name for name in names if name not in FEATURES]
    if unknown:
        raise ValueError(f"unknown features: {', '.join(unknown)}")
    rows = np.arange(len(price))
    batches = rows // DAY
    is_weekend = np.array([batch_date(b).weekday() >= 5 for b in range(batches[-1] + 1)])
    past = Past(
        price=known_windows(price, label_delay),
        demand=known_windows(demand, label_delay),
        label=known_windows(y, label_delay)[:, -1],
        price_constant=price_constant,
        hour=rows % DAY,
        weekend=is_weekend[batches].astype(float),
    )
    return np.column_stack([FEATURES[name](past) for name in names])


# --- Reference points ---


@dataclass(frozen=True, eq=False)
class PreviousLabel:
    """Forecasts for the rows after the training period that know only the previous label."""

    repeated: np.ndarray  # the previous label itself: 0 or 1
    probability: np.ndarray  # P(UP) given the previous label
    up_after_down: float  # the two numbers behind probability, from the training period
    up_after_up: float


def previous_label_forecasts(y: np.ndarray, periods: Periods) -> PreviousLabel:
    """Forecast with the last label known at every row: the one from row i - 1 - 48k.

    k is the delay of the labels.
    """
    lag = 1 + DAY * periods.label_delay
    previous = np.concatenate([np.full(lag, -1), y[:-lag]])  # -1: there is no earlier label
    seen, labels = previous[periods.training], y[periods.training]
    shares = np.array([labels[seen == value].mean() for value in (0, 1)])
    later = previous[periods.after_training]
    return PreviousLabel(later, shares[later], float(shares[0]), float(shares[1]))
