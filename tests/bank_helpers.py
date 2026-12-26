"""An artificial table with the columns of the Bank Marketing file."""

import numpy as np

from adaptive_fusion.bank_data import (
    COLUMNS,
    FILE_MONTHS,
    MONTHS,
    PARTS,
    WEEKDAYS,
    months_with_years,
    parts_of,
)
from adaptive_fusion.config import BankSettings

MIN_CALLS = 12
CLIENT = ["age", "job", "contact", "day_of_week", "campaign", "previous", "poutcome", "pdays_known"]
BANK = BankSettings(
    validation_month="2008-10",
    tuning_month="2009-03",
    test_month="2009-10",
    features={"client": CLIENT, "economy": [*CLIENT, "emp.var.rate", "euribor3m"]},
    bootstrap_block=3,
    bootstrap_other_blocks=[2],
    bootstrap_samples=200,
    model_seeds=2,
)


def make_bank_table(days=12, seed=0):
    """Return all columns as texts. The label depends on the age, the job and the period.

    As in the real file, earlier contacts appear only after August 2008. The job "student" does not
    occur in the training period at all.
    """
    rng = np.random.default_rng(seed)
    columns = {name: [] for name in COLUMNS}
    for position, month in enumerate(FILE_MONTHS):
        jobs = ["admin.", "retired", "unknown"] + ["student"] * (month >= "2009-03")
        for day in range(days):
            for _ in range(int(rng.integers(3, 9))):
                contacted = month > "2008-08" and rng.random() < 0.3
                age, job = int(rng.integers(18, 90)), str(rng.choice(jobs))
                logit = (age - 60) / 10 + 2 * (job == "retired") + (month >= "2009-03")
                yes = rng.random() < 1 / (1 + np.exp(-logit))
                row = {name: "unknown" for name in COLUMNS} | {
                    "age": age,
                    "job": job,
                    "contact": str(rng.choice(["cellular", "telephone"])),
                    "month": MONTHS[int(month[5:]) - 1],
                    "day_of_week": WEEKDAYS[day % 5],
                    "duration": int(rng.integers(5, 900)) + 900 * yes,
                    "campaign": int(rng.integers(1, 5)),
                    "pdays": int(rng.integers(1, 20)) if contacted and yes else 999,
                    "previous": int(contacted),
                    "poutcome": str(rng.choice(["failure", "success"]))
                    if contacted
                    else "nonexistent",
                    "emp.var.rate": 1.1 - position / 10,
                    "cons.price.idx": 93.2,
                    "cons.conf.idx": -40,
                    "euribor3m": 4.9 - position / 8,
                    "nr.employed": 5191,
                    "y": "yes" if yes else "no",
                }
                for name, value in row.items():
                    columns[name].append(str(value))
    return {name: np.array(values) for name, values in columns.items()}


def part_rows(table, settings=BANK):
    part = parts_of(np.array(list(months_with_years(table["month"].tolist()))), settings)
    return {name: int(np.sum(part == name)) for name in PARTS}


def write_bank(table, path):
    lines = [";".join(table), *(";".join(row) for row in zip(*table.values(), strict=True))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def copy_table(table):
    """Return a copy in which longer texts can be written too."""
    return {name: values.astype("U20") for name, values in table.items()}
