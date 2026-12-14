import pytest

from game.scale import TableScale
from preprocessing.table_mapper import TableMapper


@pytest.fixture
def scale():
    """Default thresholds (ball radius 12 table px)."""
    return TableScale()


@pytest.fixture
def mapper():
    """No homography set: image and table coordinates are the same (rounded to int)."""
    return TableMapper()
