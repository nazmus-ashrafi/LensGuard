"""A limit just above zero must not be shown as zero beside "CI above 0"."""

import pytest

from lensguard.cli.main import _signed


@pytest.mark.parametrize(("value", "shown"), [
    (None, "—"), (0.0, "+0.00"), (0.6667, "+0.67"), (-0.48, "-0.48"), (0.005, "+0.01"),
    (0.0041, "+0.004"), (-0.0041, "-0.004"), (0.00032, "+0.0003"), (1e-17, "+0.00"),
])
def test_a_number_that_is_not_zero_is_not_shown_as_zero(value, shown):
    assert _signed(value) == shown
