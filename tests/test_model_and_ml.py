import numpy as np
import pandas as pd
import pytest

from model import DEFAULT_MAX_GOALS, PoissonMatchPredictor, analyze_in_play_match
from residual_ml import FEATURE_COLS, extract_match_dates


def test_default_score_matrix_is_10x10_and_normalized():
    mat = PoissonMatchPredictor.build_blended_matrix(2.1, 1.4, rho=-0.08, nb_weight=0.20)
    assert mat.shape == (DEFAULT_MAX_GOALS, DEFAULT_MAX_GOALS)
    assert DEFAULT_MAX_GOALS >= 10
    assert float(mat.sum()) == pytest.approx(1.0, abs=1e-9)


def test_in_play_bayesian_smoothing_prevents_early_explosion():
    # 開賽第 8 分鐘出現 1 次重大機會，不應過度線性外推成剩餘 4+ 球
    early = analyze_in_play_match(
        minute=8, h_goals=0, a_goals=0, h_poss=55,
        h_shots=2, a_shots=0, h_sot=1, a_sot=0,
        h_corners=1, a_corners=0, h_attacks=8, a_attacks=4,
        h_dangerous=5, a_dangerous=2, h_big_chances=1, a_big_chances=0,
        pre_lam_h=1.4, pre_lam_a=1.1,
    )
    assert early["rem_total_goals"] < 3.0
    assert early["p_final_h"] + early["p_final_d"] + early["p_final_a"] == pytest.approx(1.0, abs=1e-6)


def test_in_play_red_card_shifts_probabilities():
    base = analyze_in_play_match(
        minute=50, h_goals=0, a_goals=0, h_poss=50,
        h_shots=5, a_shots=5, h_sot=2, a_sot=2,
        h_corners=3, a_corners=3, h_attacks=40, a_attacks=40,
        h_dangerous=20, a_dangerous=20, h_big_chances=1, a_big_chances=1,
        h_red_cards=0, a_red_cards=0,
    )
    away_red = analyze_in_play_match(
        minute=50, h_goals=0, a_goals=0, h_poss=50,
        h_shots=5, a_shots=5, h_sot=2, a_sot=2,
        h_corners=3, a_corners=3, h_attacks=40, a_attacks=40,
        h_dangerous=20, a_dangerous=20, h_big_chances=1, a_big_chances=1,
        h_red_cards=0, a_red_cards=1,
    )
    assert away_red["p_final_h"] > base["p_final_h"]
    assert away_red["rem_lam_h"] > base["rem_lam_h"]
    assert away_red["rem_lam_a"] < base["rem_lam_a"]


def test_residual_ml_date_extraction_handles_both_formats():
    df = pd.DataFrame({
        "match_id": [
            "ENG-Premier_League_18/10/2020_Sheffield_United_vs_Fulham",
            "15/08/2025_Liverpool_Bournemouth",
            "NOR-Eliteserien_22/11/2026_Aalesund_vs_Rosenborg",
        ],
    })
    dts = extract_match_dates(df)
    assert dts.notna().all()
    assert list(dts.dt.strftime("%Y-%m-%d")) == ["2020-10-18", "2025-08-15", "2026-11-22"]


def test_residual_ml_features_aligned_with_online_inference():
    # 確認已移除線上推論無法提供的 steam_slope_* 死特徵
    for col in FEATURE_COLS:
        assert not col.startswith("steam_")
