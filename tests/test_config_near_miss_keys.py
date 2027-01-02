"""`extra="allow"` must tolerate other layers' keys but NOT swallow a typo of our own.

`HydraNetConfig` sets `extra = "allow"` deliberately, and it must stay: these configs
legitimately carry keys owned by other layers — views-pipeline-core's config sniffer reads
`skip_predictions_delivery` out of the same dict. So unknown keys cannot simply be rejected.

The cost of that tolerance is the bug this guard exists for: `freeze_recurent: "cell"` validates,
does nothing, and looks enabled. That is the **C-324 inert-knob signature**, on a setting
whose only purpose is to change a delivered forecast — found by a method-review seat, not
by the suite, the day after the clamp was admitted to production.
"""

from __future__ import annotations

import pytest

from views_hydranet.utils.config_initializer import HydraNetConfig


@pytest.fixture
def cfg(valid_config_dict):
    return dict(valid_config_dict)


def _with(cfg, **over):
    out = dict(cfg)
    out.update(over)
    return out


class TestTyposFailLoud:
    @pytest.mark.parametrize(
        "typo,intended",
        [
            ("freeze_recurent", "freeze_recurrent"),  # the one that motivated the guard
            ("random_flip", "random_flips"),
            ("dropout_rat", "dropout_rate"),
        ],
    )
    def test_a_one_edit_typo_is_rejected(self, cfg, typo, intended):
        with pytest.raises(ValueError, match="one edit away from a real field"):
            HydraNetConfig(**_with(cfg, **{typo: True}))

    def test_the_message_names_the_field_it_meant(self, cfg):
        """A guard that fires without saying what to type is a guard people route around."""
        with pytest.raises(ValueError, match="freeze_recurrent"):
            HydraNetConfig(**_with(cfg, freeze_recurent="cell"))


class TestOtherLayersKeysStillPass:
    """Anti-vacuity, and the reason `extra="forbid"` is not the fix."""

    @pytest.mark.parametrize(
        "key",
        [
            "skip_predictions_delivery",  # read by views-pipeline-core's config sniffer
            "h_init",  # set in 57 fleet configs
            "binary",
            "asinh",
        ],
    )
    def test_a_genuine_foreign_key_is_accepted(self, cfg, key):
        HydraNetConfig(**_with(cfg, **{key: True}))

    def test_all_eight_roster_extras_pass_together(self, cfg):
        """The set the 8 HydraNet roster configs carry. If this fails, the guard would break the
        fleet, which is a worse outcome than the typo it prevents. Their `bn_recalibrate` line is
        not in it: it is refused since ADR-084, and goes when a config moves to this version."""
        roster_extras = {
            "asinh": False,
            "binary": False,
            "h_init": 0.0,
            "identity": True,
            "log1p": True,
            "skip_predictions_delivery": False,
        }
        HydraNetConfig(**_with(cfg, **roster_extras))
