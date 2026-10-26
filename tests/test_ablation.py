import numpy as np

from ednet_risk.pipeline.phase4a_ablation import DIRECT, group_table


def test_direct_payment_feature_list_matches_the_feature_builder():
    from ednet_risk.features.behavior import PAYMENT_ACTIONS
    assert DIRECT == [f"n_{a}" for a in PAYMENT_ACTIONS] + ["n_payment_events"]


def test_group_table_splits_by_group_and_reports_gap():
    rng = np.random.default_rng(0)
    payer = rng.random(4000) < 0.3
    y = (rng.random(4000) < np.where(payer, 0.2, 0.55)).astype(int)
    s = np.where(payer, 0.15, 0.6) + 0.1 * y + rng.normal(0, 0.05, 4000)    # score tracks the group and the label
    g = group_table(y, s, 0.4, payer, is_prob=True)
    assert g["payers"]["n"] + g["non_payers"]["n"] == 4000
    assert g["non_payers"]["flagged_rate"] > 0.9 and g["payers"]["flagged_rate"] < 0.1
    assert abs(g["flagged_rate_gap_nonpayer_minus_payer"] - (g["non_payers"]["flagged_rate"] - g["payers"]["flagged_rate"])) < 1e-12
    assert g["payers"]["roc_auc_within_group"] > 0.8
