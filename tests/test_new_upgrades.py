import pandas as pd
import pytest

from scraper import parse_euro_csv_row
from sharp_odds import compute_sharp_to_soft_1x2, compute_sharp_to_soft_two_way
from sim_ledger import (
    _evaluate_corners_outcome,
    add_sim_bet,
    calc_clv_pct,
    compute_ledger_analytics,
    load_all_sim_bets,
    settle_bet_manual,
)
from team_utils import normalize_team, resolve_team_in_roster


def test_parse_euro_csv_row_prefers_real_hxg_and_betfair_exchange():
    row = pd.Series({
        "Date": "06/12/2026",
        "HomeTeam": "Tottenham",
        "AwayTeam": "Arsenal",
        "FTHG": 1, "FTAG": 1,
        "HTHG": 1, "HTAG": 0,
        "HxG": 1.51, "AxG": 0.92,
        "HS": 13, "AS": 10, "HST": 4, "AST": 4, "HC": 3, "AC": 3,
        "HR": 0, "AR": 1,
        "B365CH": 3.90, "B365CD": 3.40, "B365CA": 1.95,
        "BFECH": 4.30, "BFECD": 3.70, "BFECA": 1.98,
        "BFEH": 4.20, "BFED": 3.60, "BFEA": 2.04,
        "AHCh": 0.5, "BFECAHH": 2.00, "BFECAHA": 1.99,
        "BFEC>2.5": 1.90, "BFEC<2.5": 2.08,
    })
    match_t, stats_t, odds_d = parse_euro_csv_row(row, "ENG-Premier League", "2627")
    assert match_t[4] == "Tottenham Hotspur"
    assert match_t[5] == "Arsenal"
    # stats_t: (mid, h_xg, a_xg, hs, as_, hst, ast, hc, ac, hr, ar, hthg, htag)
    assert stats_t[1] == pytest.approx(1.51)
    assert stats_t[2] == pytest.approx(0.92)
    assert stats_t[9] == 0 and stats_t[10] == 1  # red cards
    assert stats_t[11] == 1 and stats_t[12] == 0  # half-time goals
    # 必須優先採用 Betfair Exchange 而非 Bet365
    assert odds_d["bookmaker"] == "BetfairEx"
    assert odds_d["home_odd"] == pytest.approx(4.30)
    assert odds_d["open_home_odd"] == pytest.approx(4.20)
    assert odds_d["home_ah_odd"] == pytest.approx(2.00)
    assert odds_d["over_odd"] == pytest.approx(1.90)


def test_2627_new_team_aliases_and_fuzzy_roster_resolution():
    assert normalize_team("Bolton Wanderers") == "Bolton"
    assert normalize_team("Hamburg SV") == "Hamburg"
    assert normalize_team("Tokyo Verdy 1969") == "Tokyo Verdy"
    assert normalize_team("Fortuna Sittard") == "Fortuna Sittard"
    assert normalize_team("For Sittard") == "Fortuna Sittard"
    assert normalize_team("Zwolle") == "PEC Zwolle"
    assert normalize_team("Sarpsborg FK") == "Sarpsborg 08"
    assert normalize_team("IK Start") == "Start"
    assert normalize_team("Kristiansund BK") == "Kristiansund"
    assert normalize_team("SK Brann") == "Brann"
    assert normalize_team("Viking FK") == "Viking"
    assert normalize_team("Hamarkameratene") == "HamKam"

    roster = ["Bolton", "Wrexham", "Coventry City"]
    assert resolve_team_in_roster("Bolton Wanderers", roster) == "Bolton"


def test_sharp_to_soft_detects_hkjc_mispricing():
    # Betfair 銳盤主勝 1.80 / 和 3.70 / 客 4.80（主勝去水公允機率約 54%）
    # 若 HKJC 變盤遲緩仍開主勝 2.05，應明確偵測出正期望值
    res = compute_sharp_to_soft_1x2(1.80, 3.70, 4.80, 2.05, 3.20, 3.50, model_probs=(0.55, 0.25, 0.20), model_confirm_weight=0.20)
    assert res["sharp_edges"]["主勝"] > 0.08
    assert res["blended_edges"]["主勝"] > 0.08
    assert sum(res["sharp_fair_probs"]) == pytest.approx(1.0, abs=1e-6)

    ou_res = compute_sharp_to_soft_two_way(1.85, 2.05, 2.00, 1.75, model_p1=0.54, model_confirm_weight=0.20)
    assert ou_res["sharp_edges"][0] > 0.03


def test_corner_settlement_and_clv_drawdown_analytics(tmp_path):
    assert _evaluate_corners_outcome("角球大 (9.5)", 9.5, 10) == "全贏 (Won)"
    assert _evaluate_corners_outcome("角球細 (9.5)", 9.5, 10) == "全輸 (Lost)"
    assert _evaluate_corners_outcome("角球細 (10)", 10.0, 10) == "走盤/退本 (Push)"
    assert calc_clv_pct(2.10, 1.95) == pytest.approx(((2.10 / 1.95) - 1.0) * 100.0, abs=0.02)

    db = tmp_path / "ledger_clv.db"
    add_sim_bet("10/12/2026", "ENG-Premier League", "Arsenal", "Chelsea", "主客和 (HAD)", "主勝 (Arsenal)", 0.0, 2.10, 500.0, model_prob=52.0, ev_pct=9.2, db_path=db, sync_github=False)
    add_sim_bet("10/12/2026", "ENG-Premier League", "Liverpool", "Everton", "角球大細 (Corners)", "角球大 (9.5)", 9.5, 1.90, 500.0, model_prob=55.0, ev_pct=4.5, db_path=db, sync_github=False)
    settle_bet_manual(1, "全輸 (Lost)", "1-2", closing_odds=1.95, db_path=db, sync_github=False)
    settle_bet_manual(2, "全贏 (Won)", "2-0 (角8-4, 總12)", closing_odds=1.80, db_path=db, sync_github=False)

    df = load_all_sim_bets(db_path=db)
    stats = compute_ledger_analytics(df, init_bankroll=10000.0)
    assert stats["settled_cnt"] == 2
    assert stats["max_dd_hkd"] == pytest.approx(500.0)
    assert stats["max_dd_pct"] == pytest.approx(5.0)
    assert stats["clv_cnt"] == 2
    assert stats["avg_clv_pct"] > 5.0
    assert stats["expected_pnl"] > 0
    assert list(stats["curve_df"].columns) == ["實際模擬資金 (HKD)", "模型預期資金 (HKD)"]


def test_hkt_timezone_conversion_handles_midnight_crossover():
    from config import format_hk_kickoff, iso_to_hk_datetime

    # ESPN UTC 20:00 -> 香港翌日 04:00 (UTC+8 跨日)
    hk_late = iso_to_hk_datetime("2026-12-12T20:00Z")
    assert hk_late.strftime("%d/%m/%Y") == "13/12/2026"
    assert hk_late.strftime("%Y-%m-%d %H:%M") == "2026-12-13 04:00"
    assert format_hk_kickoff("2026-12-13 04:00") == "13/12 04:00"
    assert format_hk_kickoff("2026-12-13 04:00", include_year=True) == "13/12/2026 04:00"

    # HKJC 原生 +08:00 時間維持香港時間不重覆加減
    hk_native = iso_to_hk_datetime("2026-12-12T23:00:00+08:00")
    assert hk_native.strftime("%Y-%m-%d %H:%M") == "2026-12-12 23:00"
