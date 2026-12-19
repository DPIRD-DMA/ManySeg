import importlib.util
import os

import pytest
import torch

# Cap intra-op threads per test process: pytest-xdist workers each default to one thread per
# core, which oversubscribes the (shared) machine badly.
torch.set_num_threads(int(os.environ.get("MANYSEG_TEST_THREADS", "4")))


def pytest_collection_modifyitems(config, items):
    """fastai is not in the dev install: its tests skip without it. CI's fastai job sets
    MANYSEG_REQUIRE_TRAINERS=1, so there a missing fastai fails instead of skipping."""
    if importlib.util.find_spec("fastai") or os.environ.get("MANYSEG_REQUIRE_TRAINERS"):
        return
    skip = pytest.mark.skip(reason="fastai is not installed")
    for item in items:
        if item.get_closest_marker("fastai"):
            item.add_marker(skip)
