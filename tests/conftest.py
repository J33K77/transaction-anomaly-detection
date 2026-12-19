import numpy as np
import pandas as pd
import pytest

from preprocessing import FEATURES


@pytest.fixture
def frame():
    table = pd.DataFrame(np.random.default_rng(42).random((100, 30)), columns=FEATURES)
    table["Class"] = (table.index % 10 == 0).astype(int)
    return table
