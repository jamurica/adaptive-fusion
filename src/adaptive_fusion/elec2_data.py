"""The Elec2 data set: download, integrity checks, calendar, periods and loader.

One row is one half-hour and one batch is one day. Rows and batches are numbered from 0 in the
original order of the file. The file is never sorted by its date column, because it is faulty.

Run: python -m adaptive_fusion.elec2_data
The file is downloaded once. If it already exists, only the checks are repeated.
"""

import csv
import hashlib
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import islice
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml

from adaptive_fusion.config import Elec2Settings, SplitSettings
from adaptive_fusion.split import Periods

DATA_PATH = Path("data/elec2.csv")
OPENML_ID = 151

DAY = 48  # half-hours in a day, which is also the batch size
N_BATCHES = 944
COLUMNS = (
    "date",
    "day",
    "period",
    "nswprice",
    "nswdemand",
    "vicprice",
    "vicdemand",
    "transfer",
    "class",
)

UP_SHARE = 0.425
UP_SHARE_TOLERANCE = 0.001

FIRST_DATE = date(1996, 5, 7)
LAST_DATE = date(1998, 12, 5)
REPEATED_BATCH = 363  # has the same date and almost the same values as the batch before it
SHOWN_ROWS = 10  # at most this many faulty rows are listed in a message

MANUAL_HELP = f"""Nie udało się pobrać zbioru Elec2 z OpenML (data_id={OPENML_ID}).
Jak pobrać plik ręcznie:
  1. Otwórz https://www.openml.org/d/{OPENML_ID} i pobierz dane w formacie CSV.
  2. Pierwszy wiersz musi zawierać nazwy: {",".join(COLUMNS)}
  3. Zapisz plik jako {DATA_PATH} i uruchom to polecenie jeszcze raz.
Nie używaj innej kopii zbioru, bo może się różnić."""


class IntegrityError(ValueError):
    """Raised when the file is not the data set we expect."""


# --- Calendar and periods ---


def batch_date(batch: int) -> date:
    """Return the calendar date of a batch, calculated from its number only."""
    return FIRST_DATE + timedelta(days=batch if batch < REPEATED_BATCH else batch - 1)


def elec2_periods(
    settings: Elec2Settings, split: SplitSettings, label_delay: int, n_batches: int
) -> Periods:
    """Return the periods of data with n_batches batches.

    The first 1 + label_delay batches have no full history of prices, so they are not used for
    training. Neither are the last label_delay ones, because their labels are not known at the start
    of the Stream. The boundaries are given directly: split_periods would round 0.4 * 944 = 377.6
    up.
    """
    return Periods(
        n_rows=n_batches * DAY,
        batch_size=DAY,
        validation_batch=round((1 - split.validation_share) * settings.tuning_batch),
        tuning_batch=settings.tuning_batch,
        test_batch=settings.test_batch,
        first_training_batch=1 + label_delay,
        label_delay=label_delay,
    )


# --- Reading ---


def read_table(path: Path, max_rows: int | None = None) -> dict[str, np.ndarray]:
    """Return the columns of the file. Without max_rows this includes the test period.

    Missing numbers become nan. The class stays a text: UP or DOWN.
    """
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        if tuple(header) != COLUMNS:
            raise IntegrityError(f"expected columns {', '.join(COLUMNS)}, got {', '.join(header)}")
        rows = list(islice(reader, max_rows))
    wrong = [i for i, row in enumerate(rows) if len(row) != len(COLUMNS)]
    if wrong:
        raise IntegrityError(f"wrong number of values in rows {wrong[:SHOWN_ROWS]}")
    table = {
        name: np.array([float(row[i]) if row[i] not in ("", "?") else np.nan for row in rows])
        for i, name in enumerate(COLUMNS[:-1])
    }
    return {**table, "class": np.array([row[-1] for row in rows])}


@dataclass(frozen=True, eq=False)
class Elec2Data:
    """The only columns that are used later. The other ones are described in docs/ELEC2.md."""

    price: np.ndarray
    demand: np.ndarray
    y: np.ndarray  # 1: UP, 0: DOWN


def to_data(table: dict[str, np.ndarray]) -> Elec2Data:
    return Elec2Data(table["nswprice"], table["nswdemand"], (table["class"] == "UP").astype(int))


def load_elec2(path: Path, settings: Elec2Settings, include_test: bool = False) -> Elec2Data:
    """Return the training and tuning periods. Rows of the test period are not even read.

    include_test=True is meant only for the final experiments, once.
    """
    n_rows = settings.test_batch * DAY
    table = read_table(path, None if include_test else n_rows)
    if len(table["class"]) < n_rows:
        raise IntegrityError(f"expected at least {n_rows} rows, got {len(table['class'])}")
    return to_data(table)


# --- Integrity checks ---


def previous_day_mean(values: np.ndarray) -> np.ndarray:
    """Return for every row from DAY on the mean of the DAY rows before it."""
    return np.lib.stride_tricks.sliding_window_view(values, DAY)[:-1].mean(axis=1)


def check_integrity(table: dict[str, np.ndarray], up_share: float = UP_SHARE) -> None:
    """Raise IntegrityError unless the table is the complete and unchanged Elec2 data set."""
    if tuple(table) != COLUMNS:
        raise IntegrityError(f"expected columns {', '.join(COLUMNS)}, got {', '.join(table)}")
    n_rows = len(table["class"])
    if n_rows != N_BATCHES * DAY:
        raise IntegrityError(f"expected {N_BATCHES * DAY} rows, got {n_rows}")
    for name in COLUMNS[:-1]:
        _check_rows(~np.isfinite(table[name]), f"missing values in column {name}")
    _check_rows(~np.isin(table["class"], ["UP", "DOWN"]), "class is neither UP nor DOWN")

    data = to_data(table)
    _check_label_rule(data)
    if abs(data.y.mean() - up_share) > UP_SHARE_TOLERANCE:
        raise IntegrityError(f"expected a share of UP of {up_share}, got {data.y.mean():.4f}")
    _check_calendar(table)


def _check_rows(faulty: np.ndarray, message: str) -> None:
    rows = np.flatnonzero(faulty)
    if len(rows):
        raise IntegrityError(f"{message}: {len(rows)} rows, first {rows[:SHOWN_ROWS].tolist()}")


def _check_label_rule(data: Elec2Data) -> None:
    """UP must mean: the price is higher than the mean of the previous 48 prices."""
    means = previous_day_mean(data.price)
    wrong = np.flatnonzero((data.price[DAY:] > means) != data.y[DAY:])
    if len(wrong):
        lines = [
            f"  row {i + DAY}: price {data.price[i + DAY]}, mean before it {means[i]:.6f}, "
            f"label {'UP' if data.y[i + DAY] else 'DOWN'}"
            for i in wrong[:SHOWN_ROWS]
        ]
        raise IntegrityError(
            f"the label does not follow from the prices in {len(wrong)} rows:\n" + "\n".join(lines)
        )


def _check_calendar(table: dict[str, np.ndarray]) -> None:
    """Compare the calendar based on row numbers with the columns date, day and period."""
    last = batch_date(N_BATCHES - 1)
    if last != LAST_DATE:
        raise IntegrityError(f"the last batch should be {LAST_DATE}, the calendar gives {last}")

    dates, days, periods = (table[name].reshape(-1, DAY) for name in ("date", "day", "period"))
    if np.any(days != days[:, :1]):
        raise IntegrityError("the day of the week changes inside a batch")
    if np.any(periods != periods[0]) or np.any(np.diff(periods[0]) <= 0):
        raise IntegrityError("the half-hours of a day are not in the same order in every batch")
    if np.any(dates != dates[:, :1]):
        raise IntegrityError("the date changes inside a batch")
    repeated = np.flatnonzero(dates[1:, 0] == dates[:-1, 0]) + 1
    if repeated.tolist() != [REPEATED_BATCH]:
        raise IntegrityError(
            f"only batch {REPEATED_BATCH} should repeat the date of the batch before it, "
            f"got batches {repeated[:SHOWN_ROWS].tolist()}"
        )

    # 1 is Monday. The column goes on counting through the repeated day, so from there on it is one
    # day ahead of the calendar.
    weekdays = np.array([batch_date(b).weekday() for b in range(N_BATCHES)])
    ahead = np.arange(N_BATCHES) >= REPEATED_BATCH
    wrong = np.flatnonzero(days[:, 0] != (weekdays + ahead) % 7 + 1)
    if len(wrong):
        raise IntegrityError(f"unexpected day of the week in batches {wrong[:SHOWN_ROWS].tolist()}")


# --- Download ---


def download(path: Path) -> str:
    """Save the data set from OpenML as a CSV file and return the licence given there."""
    # No cache: scikit-learn would keep it outside the project folder. This parser needs no pandas.
    bunch = fetch_openml(data_id=OPENML_ID, as_frame=False, parser="liac-arff", cache=False)
    columns = {}
    for i, name in enumerate(bunch.feature_names):
        values = bunch.data[:, i]
        # A column of categories arrives as positions in the list of its categories.
        names = bunch.categories.get(name)
        columns[name] = (
            [names[int(v)] for v in values] if names else [repr(float(v)) for v in values]
        )
    columns["class"] = list(bunch.target)
    if set(columns) != set(COLUMNS):
        raise IntegrityError(f"unexpected columns from OpenML: {', '.join(columns)}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(zip(*(columns[name] for name in COLUMNS), strict=True))
    return bunch.details.get("licence", "nie podano")


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(path: Path = DATA_PATH) -> None:
    """Download the file if it is missing, check it and print where it comes from."""
    if path.exists():
        print(f"Plik {path} już istnieje, nie pobieram go ponownie.")
    else:
        try:
            licence = download(path)
        except (OSError, ValueError) as error:
            sys.exit(f"{MANUAL_HELP}\n\nPowód: {error}")
        print(f"Zapisano {path}\nLicencja według OpenML: {licence}")
    print(f"SHA-256: {checksum(path)}")
    try:
        check_integrity(read_table(path))
    except IntegrityError as error:
        sys.exit(f"Kontrola danych NIE przeszła: {error}")
    print("Kontrola danych: wszystko się zgadza.")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
