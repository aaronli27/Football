import pandas as pd
import pytest

from sim_ledger import (
    _evaluate_outcome_from_score,
    add_sim_bet,
    calc_hkjc_pnl,
    load_all_sim_bets,
    restore_sim_bets_dataframe,
    settle_bet_manual,
)


def test_had_and_hhad_settlement():
    assert _evaluate_outcome_from_score("主客和 (HAD)", "主勝 (Arsenal)", 0.0, 2, 1) == "全贏 (Won)"
    assert _evaluate_outcome_from_score("主客和 (HAD)", "和局 (Draw)", 0.0, 1, 1) == "全贏 (Won)"
    assert _evaluate_outcome_from_score("主客和 (HAD)", "客勝 (Chelsea)", 0.0, 1, 2) == "全贏 (Won)"

    # 讓球主客和：主隊 [-1]
    assert _evaluate_outcome_from_score("讓球主客和 (HHAD)", "讓球[-1] 主勝 (Arsenal)", -1.0, 2, 0) == "全贏 (Won)"
    assert _evaluate_outcome_from_score("讓球主客和 (HHAD)", "讓球[-1] 和", -1.0, 2, 1) == "全贏 (Won)"
    assert _evaluate_outcome_from_score("讓球主客和 (HHAD)", "讓球[-1] 客勝 (Chelsea)", -1.0, 1, 1) == "全贏 (Won)"


def test_asian_handicap_away_sign_bug_fixed():
    # 主讓半一（line = -0.75），選「客隊受讓 +0.75」
    # 1. 0-0 和局：客隊 +0.75 -> diff = 0 - 0 - (-0.75) = +0.75 -> 全贏
    assert _evaluate_outcome_from_score("亞洲讓球 (HDC)", "客隊 Chelsea (+0.75)", -0.75, 0, 0) == "全贏 (Won)"
    # 2. 主隊小勝 1-0：客隊 +0.75 -> diff = 0 - 1 - (-0.75) = -0.25 -> 輸半
    assert _evaluate_outcome_from_score("亞洲讓球 (HDC)", "客隊 Chelsea (+0.75)", -0.75, 1, 0) == "輸半 (Half Lost)"
    # 3. 主隊大勝 2-0：客隊 +0.75 -> diff = 0 - 2 - (-0.75) = -1.25 -> 全輸
    assert _evaluate_outcome_from_score("亞洲讓球 (HDC)", "客隊 Chelsea (+0.75)", -0.75, 2, 0) == "全輸 (Lost)"
    # 4. 主隊角度同場 1-0：主讓 -0.75 -> diff = 1 - 0 + (-0.75) = +0.25 -> 贏半
    assert _evaluate_outcome_from_score("亞洲讓球 (HDC)", "主隊 Arsenal (-0.75)", -0.75, 1, 0) == "贏半 (Half Won)"


def test_hilo_quarter_and_whole_line_settlement():
    assert _evaluate_outcome_from_score("入球大細 (HiLo)", "入球大 (2.75)", 2.75, 2, 1) == "贏半 (Half Won)"
    assert _evaluate_outcome_from_score("入球大細 (HiLo)", "入球細 (2.75)", 2.75, 2, 1) == "輸半 (Half Lost)"
    assert _evaluate_outcome_from_score("入球大細 (HiLo)", "入球大 (2)", 2.0, 1, 1) == "走盤/退本 (Push)"
    assert _evaluate_outcome_from_score("波膽 (CRS)", "2-1", 0.0, 2, 1) == "全贏 (Won)"


def test_pnl_calculation():
    assert calc_hkjc_pnl("全贏 (Won)", 500, 1.90) == 450.0
    assert calc_hkjc_pnl("贏半 (Half Won)", 500, 1.90) == 225.0
    assert calc_hkjc_pnl("走盤/退本 (Push)", 500, 1.90) == 0.0
    assert calc_hkjc_pnl("輸半 (Half Lost)", 500, 1.90) == -250.0
    assert calc_hkjc_pnl("全輸 (Lost)", 500, 1.90) == -500.0


def test_restore_preserves_settled_status_and_pnl(tmp_path):
    db1 = tmp_path / "ledger1.db"
    add_sim_bet(
        match_date="10/12/2026", league="ENG-Premier League",
        home_team="Arsenal", away_team="Chelsea",
        market_type="主客和 (HAD)", selection="主勝 (Arsenal)",
        line=0.0, odds=2.10, stake=500.0, db_path=db1, sync_github=False,
    )
    settle_bet_manual(1, "全贏 (Won)", "2-0", db_path=db1, sync_github=False)
    backup = load_all_sim_bets(db_path=db1)

    db2 = tmp_path / "ledger2.db"
    restored = restore_sim_bets_dataframe(backup, db_path=db2, sync_github=False)
    assert restored == 1
    df2 = load_all_sim_bets(db_path=db2)
    assert df2.iloc[0]["status"] == "全贏 (Won)"
    assert df2.iloc[0]["result_score"] == "2-0"
    assert float(df2.iloc[0]["pnl"]) == pytest.approx(550.0)
