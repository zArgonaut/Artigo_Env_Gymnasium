"""Category 3 is computed only in the harness (REQ-SVC-006)."""

from __future__ import annotations

from pathlib import Path

import pytest

import artigo_env

pytestmark = [pytest.mark.fast, pytest.mark.req("REQ-SVC-006")]

ROOT = Path(artigo_env.__file__).parent
FORBIDDEN = ("EpisodeRecord", "episode_record")


@pytest.mark.parametrize("package", ["services", "wrappers"])
def test_no_reference_to_the_episode_record(package):
    files = sorted((ROOT / package).rglob("*.py"))
    assert files
    offenders = [
        f"{path.relative_to(ROOT)}: {word}"
        for path in files
        for word in FORBIDDEN
        if word in path.read_text(encoding="utf-8")
    ]
    assert not offenders, offenders
