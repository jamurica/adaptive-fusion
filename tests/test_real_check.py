"""Parts of real_check.py that matter when the batches have different sizes."""

import numpy as np
import pytest

from adaptive_fusion.real_check import block_bootstrap, draw_blocks


def test_blocks_are_neighbouring_batches_and_fill_the_whole_length():
    drawn = draw_blocks(8, 3, 100, seed=1)
    assert drawn.shape == (100, 8)
    for draw in drawn:
        for block in (draw[:3], draw[3:6], draw[6:]):
            np.testing.assert_array_equal(np.diff(block), 1)
    assert drawn.min() == 0 and drawn.max() == 7


def test_interval_divides_the_summed_loss_by_the_summed_rows():
    # One block as long as the data can be drawn in one way only: (1 * 10 + 4 * 30) / 40 = 3.25.
    values, sizes = np.array([1.0, 4.0]), np.array([10, 30])
    assert block_bootstrap(values, 2, 20, 1, sizes) == pytest.approx((3.25, 3.25))
    # With single batches the possible draws give 1, 4 and 3.25, or 2.5 in a plain mean.
    drawn = draw_blocks(2, 1, 500, seed=1)
    means = (values * sizes)[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)
    assert set(means.round(9)) == {1.0, 3.25, 4.0}


def test_equal_sizes_give_the_plain_mean():
    values = np.random.default_rng(0).normal(size=40)
    plain = block_bootstrap(values, 5, 300, 1)
    assert block_bootstrap(values, 5, 300, 1, np.full(40, 48)) == pytest.approx(plain)
