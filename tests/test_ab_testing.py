"""Statistical unit tests for SRM, CUPED variance reduction, power, and Holm-Bonferroni."""

from __future__ import annotations

import numpy as np

from risklab.ab_testing import check_srm, cuped_adjust, holm_bonferroni, required_sample_size_per_arm


def test_srm_passes_balanced_and_flags_broken_split() -> None:
    ok = check_srm(5020, 4980, expected_ratio=0.50, alpha=0.01)
    bad = check_srm(5400, 4600, expected_ratio=0.50, alpha=0.01)
    assert ok["passed"] is True
    assert bad["passed"] is False


def test_cuped_reduces_variance_proportionally_to_r_squared() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(100.0, 20.0, size=10000)
    # Construct Y with strong correlation to X (R^2 ~ 0.64)
    y = 2.0 * x + rng.normal(0.0, 30.0, size=10000)
    y_adj, theta, var_red = cuped_adjust(y, x)

    assert abs(theta - 2.0) < 0.05
    assert var_red > 0.55
    assert np.var(y_adj) < np.var(y)


def test_holm_bonferroni_controls_multiple_testing() -> None:
    res = holm_bonferroni({"m1": 0.004, "m2": 0.03, "m3": 0.40}, alpha=0.05)
    assert res["m1"]["significant_at_alpha"] is True
    assert res["m2"]["significant_at_alpha"] is False  # 0.03 * 2 = 0.06 >= 0.05
    assert res["m3"]["significant_at_alpha"] is False


def test_sample_size_shrinks_with_lower_std() -> None:
    n_high = required_sample_size_per_arm(baseline_std=500.0, mde=50.0)
    n_low = required_sample_size_per_arm(baseline_std=350.0, mde=50.0)
    assert n_low < n_high
