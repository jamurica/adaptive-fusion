"""Division of time-ordered rows into the training, tuning and test periods."""

from dataclasses import dataclass

import numpy as np

from adaptive_fusion.config import SplitSettings


@dataclass(frozen=True)
class Periods:
    """Boundaries of the periods, counted in whole batches of the full data.

    Every property that returns a slice can be used directly to index rows. Without batch_starts all
    batches have batch_size rows, and only the last one may be shorter. With batch_starts they may
    have different sizes, and batch_size is only the smallest size that was asked for.

    When the labels are late, the labels of the last batches before the Stream are not known at its
    start. Nothing is learned from these batches: they belong to no period.
    """

    n_rows: int
    batch_size: int
    validation_batch: int  # first batch used to compare the settings of the base models
    tuning_batch: int  # first batch after the training period
    test_batch: int
    first_training_batch: int = 0  # later if the first batches have no complete features
    label_delay: int = 0  # this many last batches of the training period are left out
    batch_starts: tuple[int, ...] | None = None  # first row of every batch, if the sizes differ

    def __post_init__(self):
        if self.batch_starts is not None:
            steps = np.diff([*self.batch_starts, self.n_rows])
            if self.batch_starts[0] != 0 or np.any(steps < 1):
                raise ValueError(
                    f"batch_starts must begin with 0 and grow up to n_rows = {self.n_rows}, "
                    f"got {self.batch_starts}"
                )
        if self.label_delay < 0:
            raise ValueError(f"label_delay must not be negative, got {self.label_delay}")
        if self._end_of_training <= self.validation_batch:
            raise ValueError(
                f"no training batches are left for the validation: it starts at batch "
                f"{self.validation_batch}, but with label_delay {self.label_delay} only the labels "
                f"of batches before {self._end_of_training} are known"
            )

    @property
    def _end_of_training(self) -> int:
        """First batch whose labels are not known when the first batch of the Stream comes."""
        return self.tuning_batch - self.label_delay

    @property
    def n_batches(self) -> int:
        if self.batch_starts is not None:
            return len(self.batch_starts)
        return _count_batches(self.n_rows, self.batch_size)

    def _first_row(self, batch: int) -> int:
        """Return the first row of a batch, or n_rows for the batch right after the last one."""
        if self.batch_starts is None:
            return batch * self.batch_size
        return (*self.batch_starts, self.n_rows)[batch]

    def _rows(self, first_batch: int, end_batch: int | None = None) -> slice:
        end = self.n_rows if end_batch is None else self._first_row(end_batch)
        return slice(self._first_row(first_batch), end)

    @property
    def training(self) -> slice:
        return self._rows(self.first_training_batch, self._end_of_training)

    @property
    def fitting(self) -> slice:
        """First part of the training period: models with different settings are fitted here."""
        return self._rows(self.first_training_batch, self.validation_batch)

    @property
    def validation(self) -> slice:
        """Last part of the training period: the fitted models are compared here."""
        return self._rows(self.validation_batch, self._end_of_training)

    @property
    def tuning(self) -> slice:
        return self._rows(self.tuning_batch, self.test_batch)

    @property
    def test(self) -> slice:
        return self._rows(self.test_batch)

    @property
    def after_training(self) -> slice:
        """The tuning and test periods together: the rows of the Stream."""
        return self._rows(self.tuning_batch)

    @property
    def stream_batch_sizes(self) -> tuple[int, ...] | None:
        """Sizes of the batches of the Stream, or None if they are equal."""
        if self.batch_starts is None:
            return None
        starts = [*self.batch_starts[self.tuning_batch :], self.n_rows]
        return tuple(np.diff(starts).tolist())

    def stream_batch(self, batch: int) -> int:
        """Translate a batch number in the full data into a batch number in the Stream."""
        n_batches = self.n_batches
        if not self.tuning_batch <= batch < n_batches:
            raise ValueError(
                f"batch {batch} is not in the Stream, which holds batches "
                f"{self.tuning_batch}-{n_batches - 1} of the full data"
            )
        return batch - self.tuning_batch


def _count_batches(n_rows: int, batch_size: int) -> int:
    """Return the number of batches, including a shorter one at the end."""
    return -(-n_rows // batch_size)


def split_periods(
    n_rows: int, batch_size: int, settings: SplitSettings, label_delay: int = 0
) -> Periods:
    """Divide n_rows into periods that start at batch boundaries.

    A boundary that does not fall on a whole batch is moved to the nearest one. label_delay does not
    move the boundaries: it only leaves out the last batches of the training period.
    """
    if n_rows < 1 or batch_size < 1:
        raise ValueError(f"n_rows and batch_size must be at least 1, got {n_rows} and {batch_size}")
    n_batches = _count_batches(n_rows, batch_size)
    tuning_batch = round(settings.training_share * n_batches)
    test_batch = round((settings.training_share + settings.tuning_share) * n_batches)
    validation_batch = round((1 - settings.validation_share) * tuning_batch)

    lengths = {
        "fitting part of the training": validation_batch,
        "validation part of the training": tuning_batch - validation_batch,
        "tuning": test_batch - tuning_batch,
        "test": n_batches - test_batch,
    }
    for name, length in lengths.items():
        if length < 1:
            raise ValueError(f"the {name} period is empty: there are only {n_batches} batches")
    return Periods(
        n_rows, batch_size, validation_batch, tuning_batch, test_batch, label_delay=label_delay
    )
