import os

import pytest


def pytest_collection_modifyitems(items):
    if os.name != "nt":
        return
    for item in items:
        marker = item.get_closest_marker("posix")
        if marker is not None:
            item.add_marker(
                pytest.mark.skip(reason=marker.kwargs.get("reason", "requires POSIX"))
            )
