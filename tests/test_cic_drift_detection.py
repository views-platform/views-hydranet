"""
CIC Section 6 drift detection (C-55).

Ensures CIC "Failure Modes and Loudness" sections stay in sync with
actual validators and error paths in source code.
"""

import re
from pathlib import Path

CIC_DIR = Path(__file__).parent.parent / "docs" / "CICs"


def _read_section6(cic_name: str) -> str:
    """Extract Section 6 text from a CIC markdown file."""
    path = CIC_DIR / f"{cic_name}.md"
    text = path.read_text()
    match = re.search(
        r"## 6\. Failure Modes.*?\n(.*?)(?=\n## \d|\Z)",
        text,
        re.DOTALL,
    )
    assert match, f"Section 6 not found in {path}"
    return match.group(1)


class TestGreenHydraNetConfigSection6:
    """HydraNetConfig CIC must document all field_validators."""

    def test_documents_body_validator(self):
        s6 = _read_section6("HydraNetConfig")
        assert "undeclared or missing body" in s6.lower(), (
            "CIC drift: HydraNetConfig Section 6 missing the body validator (ADR-081, #633; it "
            "replaced the loss_reg validator of C-05)"
        )

    def test_documents_loss_class_validator(self):
        s6 = _read_section6("HydraNetConfig")
        assert "loss_class" in s6.lower(), (
            "CIC drift: HydraNetConfig Section 6 missing loss_class validator (added in C-05)"
        )

    def test_documents_aggregate_method_validator(self):
        s6 = _read_section6("HydraNetConfig")
        assert "aggregate_method" in s6.lower(), (
            "CIC drift: HydraNetConfig Section 6 missing aggregate_method validator"
        )


class TestGreenIntegrityGuardianSection6:
    """IntegrityGuardian CIC must document current threshold and monitor_numpy."""

    def test_documents_prediction_ceiling_1000(self):
        s6 = _read_section6("IntegrityGuardian")
        assert "1,000" in s6 or "1000" in s6, (
            "CIC drift: IntegrityGuardian Section 6 still says 10,000 but code uses 1,000 (C-51)"
        )

    def test_documents_monitor_numpy(self):
        s6 = _read_section6("IntegrityGuardian")
        assert "numpy" in s6.lower() or "monitor_numpy" in s6, (
            "CIC drift: IntegrityGuardian Section 6 missing monitor_numpy method"
        )


class TestGreenModelArtifactFetcherSection6:
    """ModelArtifactFetcher CIC must document SHA-256, legacy, and state_dict behavior."""

    def test_documents_sha256_integrity(self):
        s6 = _read_section6("ModelArtifactFetcher")
        assert "sha256" in s6.lower() or "integrity" in s6.lower(), (
            "CIC drift: ModelArtifactFetcher Section 6 missing SHA-256 integrity check"
        )

    def test_documents_legacy_deprecation(self):
        s6 = _read_section6("ModelArtifactFetcher")
        assert "legacy" in s6.lower(), (
            "CIC drift: ModelArtifactFetcher Section 6 missing legacy full-object deprecation"
        )

    def test_documents_state_dict(self):
        s6 = _read_section6("ModelArtifactFetcher")
        assert "state_dict" in s6.lower() or "weights_only" in s6.lower(), (
            "CIC drift: ModelArtifactFetcher Section 6 missing state_dict/weights_only behavior"
        )


class TestGreenDataFetcherSection6:
    """DataFetcher CIC must document blueprint raise behavior."""

    def test_documents_blueprint_raise(self):
        s6 = _read_section6("DataFetcher")
        has_raise = "raise" in s6.lower() or "valueerror" in s6.lower()
        has_blueprint = "blueprint" in s6.lower()
        assert has_raise and has_blueprint, (
            "CIC drift: DataFetcher Section 6 missing blueprint-source-missing "
            "raise behavior (changed from skip in C-50)"
        )


class TestGreenDistributionFamilySection6:
    """DistributionFamily CIC §6 must document the family raise/failure paths (ADR-067)."""

    def test_documents_abstract_typeerror(self):
        s6 = _read_section6("DistributionFamily").lower()
        assert "typeerror" in s6 and "abstract" in s6, (
            "CIC drift: DistributionFamily §6 missing the abstract-instantiation TypeError"
        )

    def test_documents_activate_channel_count_raise(self):
        s6 = _read_section6("DistributionFamily").lower()
        assert "activate" in s6 and "valueerror" in s6 and "n_params" in s6, (
            "CIC drift: DistributionFamily §6 missing the activate channel-count ValueError "
            "(activate raises when raw.shape[-1] != n_params)"
        )

    def test_documents_the_one_draw_of_a_forecast_month(self):
        s6 = _read_section6("DistributionFamily").lower()
        assert "_draw_month" in s6 and "random stream" in s6, (
            "CIC drift: DistributionFamily §6 does not say where a forecast month is drawn "
            "(HydraNetInference._draw_month) and from which random stream"
        )

    def test_documents_generator_determinism(self):
        s6 = _read_section6("DistributionFamily").lower()
        assert "generator" in s6 and "determin" in s6, (
            "CIC drift: DistributionFamily §6 missing the sample() generator-determinism failure"
        )


class TestGreenDistributionRegistrySection6:
    """DistributionRegistry CIC §6 must document the registry lookup/import failure paths."""

    def test_documents_get_family_valueerror(self):
        s6 = _read_section6("DistributionRegistry").lower()
        assert "get_family" in s6 and "valueerror" in s6, (
            "CIC drift: DistributionRegistry §6 missing get_family(unknown) ValueError"
        )

    def test_documents_resolve_family_returns_none(self):
        s6 = _read_section6("DistributionRegistry").lower()
        assert "resolve_family" in s6 and "none" in s6, (
            "CIC drift: DistributionRegistry §6 missing resolve_family(unknown) -> None by design"
        )

    def test_documents_torch_free_import(self):
        s6 = _read_section6("DistributionRegistry").lower()
        assert "torch" in s6, (
            "CIC drift: DistributionRegistry §6 missing the torch-free import guarantee (CRP)"
        )
