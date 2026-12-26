"""The Bank Marketing data set: calendar, integrity checks, batches, periods and loader.

One row is one call, and the label is 1 if the client said yes. The file is ordered by date, but it
has only the month and the day of the week. The years and the days are rebuilt from the order of the
rows, so the file is never sorted.

Run: python -m adaptive_fusion.bank_data
The file is not downloaded. Nothing about the answers of the test period is calculated or printed.
"""

import csv
import hashlib
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from adaptive_fusion.base_model_check import CONFIG_PATH
from adaptive_fusion.config import BankSettings, load_bank_settings, load_config
from adaptive_fusion.nba_data import assign_batches
from adaptive_fusion.split import Periods

DATA_PATH = Path("data/bank/bank-additional-full.csv")
DOI = "10.24432/C5K306"

LABEL = "y"
TEXT_COLUMNS = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
)
COLUMNS = (
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    LABEL,
)
NUMBER_COLUMNS = tuple(name for name in COLUMNS if name not in (*TEXT_COLUMNS, LABEL))
# The length of a call is known only after it. Most months of the tuning period are not in the
# training period. Both are dropped here, so no feature can be built from them.
NEVER_FEATURES = ("duration", "month")

FIRST_YEAR = 2008
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri")
# Every month of the file, in its order. The other months are absent.
FILE_MONTHS = (
    *(f"2008-{month:02d}" for month in (5, 6, 7, 8, 10, 11, 12)),
    *(f"2009-{month:02d}" for month in range(3, 13)),
    *(f"2010-{month:02d}" for month in range(3, 12)),
)

# Parts of the data. The first two together are the training period.
FITTING, VALIDATION, TUNING, TEST = "fitting", "validation", "tuning", "test"
PARTS = (FITTING, VALIDATION, TUNING, TEST)
PART_NAMES = dict(
    zip(PARTS, ("uczenie, początek", "uczenie, walidacja", "strojenie", "test"), strict=True)
)
PART_ROWS = {FITTING: 23997, VALIDATION: 3693, TUNING: 10464, TEST: 3034}

SHOWN_ROWS = 10  # at most this many faulty rows are listed in a message


class IntegrityError(ValueError):
    """Raised when the file is not the data set we expect."""


Table = dict[str, np.ndarray]  # all columns of the file as texts


# --- Calendar ---


def months_with_years(names: Iterable[str]) -> Iterator[str]:
    """Turn the names of the months into texts such as "2009-03", row by row.

    A new year starts whenever the number of the month falls below that of the previous row.
    """
    year, previous = FIRST_YEAR, 0
    for row, name in enumerate(names):
        if name not in MONTHS:
            raise IntegrityError(f"unknown month {name!r} in row {row}")
        month = MONTHS.index(name) + 1
        if month < previous:
            year += 1
        previous = month
        yield f"{year}-{month:02d}"


def day_numbers(month: np.ndarray, weekday: np.ndarray) -> np.ndarray:
    """Return the number of the day of every row, from 0.

    A new day starts when the month or the day of the week differs from the previous row. Two calls
    exactly a week apart with nothing between them therefore look like one day.
    """
    changed = (month[1:] != month[:-1]) | (weekday[1:] != weekday[:-1])
    return np.concatenate([[0], np.cumsum(changed)])


def parts_of(month: np.ndarray, settings: BankSettings) -> np.ndarray:
    """Return the name from PARTS for every row. month holds texts such as "2009-03"."""
    borders = [settings.validation_month, settings.tuning_month, settings.test_month]
    return np.array(PARTS)[np.searchsorted(borders, month, side="right")]


# --- Reading ---


def read_table(path: Path, end_month: str | None = None) -> Table:
    """Return all columns as texts, in the order of the file.

    With end_month, for example "2009-10", reading stops at the first row of that month.
    """
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.reader(file, delimiter=";")
        _check_header(next(reader, []))
        rows = []
        position = COLUMNS.index("month")

        def names() -> Iterator[str]:
            for row in reader:
                if len(row) != len(COLUMNS):
                    raise IntegrityError(f"wrong number of values in row {len(rows)}")
                rows.append(row)
                yield row[position]

        for month in months_with_years(names()):
            if end_month is not None and month >= end_month:
                rows.pop()
                break
    if not rows:
        raise IntegrityError("the file has no rows")
    columns = zip(*rows, strict=True)
    return {name: np.array(values) for name, values in zip(COLUMNS, columns, strict=True)}


def _check_header(header: Iterable[str]) -> None:
    header = tuple(header)
    missing = [name for name in COLUMNS if name not in header]
    if missing:
        raise IntegrityError(f"missing columns: {', '.join(missing)}")
    if header != COLUMNS:
        raise IntegrityError(f"expected columns {', '.join(COLUMNS)}, got {', '.join(header)}")


@dataclass(frozen=True, eq=False)
class BankData:
    """Calls in the order of the file. All arrays have one value per call."""

    month: np.ndarray  # for example "2009-03"
    day: np.ndarray  # number of the rebuilt day
    part: np.ndarray  # one of PARTS
    batch: np.ndarray  # number of the batch, from 0 at the beginning of the file
    columns: dict[str, np.ndarray]  # everything from which features may be built
    y: np.ndarray

    def select(self, rows: slice) -> "BankData":
        """Return some of the calls. The days and batches keep their numbers."""
        arrays = {n: getattr(self, n)[rows] for n in ("month", "day", "part", "batch", "y")}
        columns = {name: values[rows] for name, values in self.columns.items()}
        return replace(self, columns=columns, **arrays)

    @property
    def batch_starts(self) -> tuple[int, ...]:
        """First row of every batch."""
        return tuple(np.unique(self.batch, return_index=True)[1].tolist())


def to_data(table: Table, settings: BankSettings, min_calls: int) -> BankData:
    """Rebuild the calendar and divide the calls into batches of whole days."""
    month = np.array(list(months_with_years(table["month"].tolist())))
    day, part = day_numbers(month, table["day_of_week"]), parts_of(month, settings)
    columns = {
        name: table[name].astype(float) if name in NUMBER_COLUMNS else table[name]
        for name in COLUMNS
        if name not in (*NEVER_FEATURES, LABEL)
    }
    # The rule is the same as for the NBA data, with parts of the data in place of seasons.
    batch = assign_batches(part, day, min_calls)
    return BankData(month, day, part, batch, columns, (table[LABEL] == "yes").astype(int))


def load_bank(
    path: Path, settings: BankSettings, min_calls: int, include_test: bool = False
) -> BankData:
    """Return the training and tuning periods. The rows of the test period are not returned.

    include_test=True is meant only for the final experiments, once.
    """
    table = read_table(path, None if include_test else settings.test_month)
    return to_data(table, settings, min_calls)


def bank_periods(
    data: BankData, settings: BankSettings, label_delay: int, min_calls: int
) -> Periods:
    """Return the periods of data that end with the tuning period."""
    if data.part[-1] != TUNING:
        raise ValueError(
            f"the data must end with the tuning period, before {settings.test_month}, "
            f"got {data.month[-1]}"
        )
    first = {part: int(data.batch[data.part == part][0]) for part in (VALIDATION, TUNING)}
    return Periods(
        n_rows=len(data.y),
        batch_size=min_calls,
        validation_batch=first[VALIDATION],
        tuning_batch=first[TUNING],
        test_batch=int(data.batch[-1]) + 1,
        label_delay=label_delay,
        batch_starts=data.batch_starts,
    )


# --- Integrity checks ---


def check_integrity(
    table: Table, settings: BankSettings, part_rows: dict[str, int] | None = None
) -> None:
    """Raise IntegrityError unless the table is the complete and unchanged data set.

    part_rows holds the expected number of rows of every part, by default those of the real file.
    """
    part_rows = PART_ROWS if part_rows is None else part_rows
    _check_header(table)
    n_rows = len(table[LABEL])
    if n_rows != sum(part_rows.values()):
        raise IntegrityError(f"expected {sum(part_rows.values())} rows, got {n_rows}")
    for name, values in table.items():
        _check_rows(np.char.strip(values) == "", f"empty cells in column {name}")
    _check_rows(~np.isin(table[LABEL], ["yes", "no"]), "the label is neither yes nor no")
    _check_rows(~np.isin(table["month"], MONTHS), "unknown name of a month")
    _check_rows(~np.isin(table["day_of_week"], WEEKDAYS), "unknown name of a day of the week")
    for name in NUMBER_COLUMNS:
        _check_rows(~_is_number(table[name]), f"no number in column {name}")

    month = np.array(list(months_with_years(table["month"].tolist())))
    starts = [0, *(np.flatnonzero(month[1:] != month[:-1]) + 1).tolist()]
    if tuple(month[starts].tolist()) != FILE_MONTHS:
        pairs = zip(starts, FILE_MONTHS, strict=False)
        wrong = next((row for row, name in pairs if month[row] != name), starts[-1])
        raise IntegrityError(f"the months are not in the expected order, first at row {wrong}")
    part = parts_of(month, settings)
    found = {name: int(np.sum(part == name)) for name in PARTS}
    if found != part_rows:
        raise IntegrityError(f"expected these numbers of rows: {part_rows}, got {found}")


def _is_number(values: np.ndarray) -> np.ndarray:
    def check(text: str) -> bool:
        try:
            return bool(np.isfinite(float(text)))
        except ValueError:
            return False

    return np.array([check(text) for text in values.tolist()])


def _check_rows(faulty: np.ndarray, message: str) -> None:
    rows = np.flatnonzero(faulty)
    if len(rows):
        raise IntegrityError(f"{message}: {len(rows)} rows, first {rows[:SHOWN_ROWS].tolist()}")


def identical_rows(table: Table) -> int:
    """Return how many rows repeat an earlier one. They stay in the data."""
    rows = list(zip(*table.values(), strict=True))
    return len(rows) - len(set(rows))


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- Report ---


def report(table: Table, settings: BankSettings, min_calls: int) -> str:
    """Describe the checked file in Polish. The answers are counted only before the test period."""
    data = to_data(table, settings, min_calls)
    lines = [f"Identyczne wiersze (zostają w danych): {identical_rows(table)}"]
    for part in PARTS:
        sizes = np.unique(data.batch[data.part == part], return_counts=True)[1]
        lines.append(
            f"  {PART_NAMES[part]:<20}{sizes.sum():>7} wierszy, {len(sizes)} paczek, "
            f"od {sizes.min()} do {sizes.max()} rozmów"
        )
    known = data.select(slice(0, int(np.sum(data.part != TEST))))
    lines.append("Udział odpowiedzi „tak” w miesiącach uczenia i strojenia:")
    for month in np.unique(known.month).tolist():
        y = known.y[known.month == month]
        lines.append(f"  {month}: {100 * y.mean():5.1f}% z {len(y)}".replace(".", ","))
    return "\n".join(lines)


def main(config_path: Path = CONFIG_PATH, path: Path = DATA_PATH) -> None:
    """Check the file and print what was found."""
    if not path.exists():
        sys.exit(f"Brakuje pliku {path}. Pobierz go ze strony https://doi.org/{DOI}")
    settings = load_bank_settings(config_path)
    print(f"SHA-256: {checksum(path)}")
    try:
        table = read_table(path)
        check_integrity(table, settings)
    except IntegrityError as error:
        sys.exit(f"Kontrola danych NIE przeszła: {error}")
    print("Kontrola danych: wszystko się zgadza.")
    print(report(table, settings, load_config(config_path).batch_size))


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
