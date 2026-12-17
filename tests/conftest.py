"""Shared test fixtures. Every test runs offline."""

from pathlib import Path

import pytest

from nav_agent.scene import load_scene

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
SCHEMA = ROOT / "schema" / "result.schema.json"


@pytest.fixture
def scene_a():
    return load_scene(DATASETS / "case_a.json")


@pytest.fixture
def scene_b():
    return load_scene(DATASETS / "case_b.json")


@pytest.fixture
def scene_c():
    return load_scene(DATASETS / "case_c.json")
