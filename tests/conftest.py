import pytest
import torch


@pytest.fixture(autouse=True)
def _float64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


@pytest.fixture
def gen():
    g = torch.Generator()
    g.manual_seed(0)
    return g
