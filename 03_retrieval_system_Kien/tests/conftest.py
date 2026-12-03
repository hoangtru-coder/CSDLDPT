from pathlib import Path

import pytest

from bird_cbir.adapters.mock import MockRepository


@pytest.fixture
def fixture_dir():
    return Path(__file__).parent / "fixtures" / "mock"


@pytest.fixture
def snapshot(fixture_dir):
    repository = MockRepository.from_directory(fixture_dir)
    assert isinstance(repository, MockRepository)
    return repository.open_snapshot("mock-v1")
