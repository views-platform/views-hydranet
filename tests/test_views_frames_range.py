"""The views-frames range must admit the release views-pipeline-core needs (#498).

views-pipeline-core >=3.4.0 requires views-frames >=3.0.0. A views-frames cap below 3 here made
this package uninstallable beside it, and every HydraNet run fell back to pipeline-core 3.3.5
without a word. views-frames 3.0.0 is also the first release whose reconciliation keeps a
country's mass when its grid is all zeros in a draw (views-frames#283).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _views_frames() -> Requirement:
    deps = tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]
    (spec,) = [d for d in deps if d.replace(" ", "").startswith("views-frames")]
    return Requirement(spec.replace(" (", "").replace(")", "") if "(" in spec else spec)


def test_the_range_admits_views_frames_3():
    assert _views_frames().specifier.contains("3.0.0")


def test_the_range_refuses_the_releases_with_the_reconciliation_defect():
    spec = _views_frames().specifier
    assert not spec.contains("1.11.0") and not spec.contains("2.9.0")
