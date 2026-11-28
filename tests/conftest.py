import pytest

from telltale.io import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config("config/bike_sensors.yaml")
