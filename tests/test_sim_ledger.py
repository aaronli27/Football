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


def test_cloud_hydration_restores_bets_after_streamlit_restart(tmp_path, monkeypatch):
    """驗證 Streamlit 容器重啟後（本機 SQLite 為空）load_all_sim_bets 會自動從 GitHub 還原所有歷史注單。"""
    import sim_ledger

    fresh_db = tmp_path / "fresh_restart.db"
    monkeypatch.setattr(sim_ledger, "LEDGER_DB_PATH", fresh_db)
    monkeypatch.setattr(sim_ledger, "_CLOUD_HYDRATED", False)
    monkeypatch.setattr(sim_ledger, "_get_github_config", lambda: ("fake-token", "aaronli27/Football"))

    sample_csv = (
        "\ufeffbet_id,created_at,match_date,league,home_team,away_team,market_type,selection,"
        "line,odds,stake,model_prob,ev_pct,is_whitelist,status,result_score,pnl,notes,closing_odds,clv_pct\n"
        "1,2026-12-10 15:58,12/12/2026,JPN-J1 League,Cerezo Osaka,Machida Zelvia,角球大細 (Corners),角球細 (9.5),"
        "9.5,1.86,100.0,55.8,3.87,0,待開獎 (Pending),,0.0,自動雷達,0.0,0.0\n"
        "2,2026-12-10 16:20,12/12/2026,ITA-Serie A,Como 1907,Bologna,入球大細 (HiLo),入球細 (2.5),"
        "2.5,1.91,100.0,53.5,2.22,0,全贏 (Won),1-0,91.0,自動雷達,1.82,4.95\n"
    )
    monkeypatch.setattr(
        sim_ledger,
        "_github_get_file_with_status",
        lambda token, repo, path, branch: (200, sample_csv, "sha123") if branch == "sim-ledger-data" else (404, None, None),
    )

    df = sim_ledger.load_all_sim_bets()
    assert len(df) == 2
    assert set(df["bet_id"].tolist()) == {1, 2}
    assert sim_ledger.get_last_sync_status()["ok"] is True
    assert "還原 2 筆" in sim_ledger.get_last_sync_status()["message"]


def test_add_bet_after_restart_hydrates_first_and_never_overwrites_history(tmp_path, monkeypatch):
    """驗證重啟後直接於 Tab 1 落新注時，會先從 GitHub 還原舊注單再追加，不會覆蓋既有歷史記錄。"""
    import sim_ledger

    fresh_db = tmp_path / "fresh_add.db"
    monkeypatch.setattr(sim_ledger, "LEDGER_DB_PATH", fresh_db)
    monkeypatch.setattr(sim_ledger, "_CLOUD_HYDRATED", False)
    monkeypatch.setattr(sim_ledger, "_get_github_config", lambda: ("fake-token", "aaronli27/Football"))

    existing_csv = (
        "bet_id,created_at,match_date,league,home_team,away_team,market_type,selection,"
        "line,odds,stake,model_prob,ev_pct,is_whitelist,status,result_score,pnl,notes,closing_odds,clv_pct\n"
        "1,2026-12-10 15:58,12/12/2026,ENG-Premier League,Arsenal,Chelsea,主客和 (HAD),主勝 (Arsenal),"
        "0.0,2.05,200.0,52.0,6.6,1,待開獎 (Pending),,0.0,舊單,0.0,0.0\n"
    )
    pushed_payloads = []
    monkeypatch.setattr(
        sim_ledger,
        "_github_get_file_with_status",
        lambda token, repo, path, branch: (200, existing_csv, "sha1") if branch == "sim-ledger-data" else (404, None, None),
    )
    monkeypatch.setattr(
        sim_ledger,
        "_github_put_file",
        lambda token, repo, path, csv_text, msg: (pushed_payloads.append(csv_text) or True, 200),
    )

    sim_ledger.add_sim_bet(
        match_date="13/12/2026", league="ESP-La Liga",
        home_team="Real Madrid", away_team="Sevilla",
        market_type="主客和 (HAD)", selection="主勝 (Real Madrid)",
        line=0.0, odds=1.70, stake=150.0, sync_github=True,
    )

    df = sim_ledger.load_all_sim_bets()
    assert len(df) == 2
    assert set(df["home_team"].tolist()) == {"Arsenal", "Real Madrid"}
    assert len(pushed_payloads) == 1
    assert "Arsenal" in pushed_payloads[0] and "Real Madrid" in pushed_payloads[0]


def test_sync_ledger_from_github_replaces_local_with_cloud(tmp_path, monkeypatch):
    """驗證手動點擊「從雲端拉取帳本」會以雲端最新狀態（如自動結算結果）覆蓋本地快取。"""
    import sim_ledger

    fresh_db = tmp_path / "sync_replace.db"
    monkeypatch.setattr(sim_ledger, "LEDGER_DB_PATH", fresh_db)
    monkeypatch.setattr(sim_ledger, "_CLOUD_HYDRATED", True)
    monkeypatch.setattr(sim_ledger, "_get_github_config", lambda: ("fake-token", "aaronli27/Football"))

    sim_ledger.add_sim_bet(
        match_date="12/12/2026", league="ENG-Premier League",
        home_team="Arsenal", away_team="Chelsea",
        market_type="主客和 (HAD)", selection="主勝 (Arsenal)",
        line=0.0, odds=2.00, stake=100.0, sync_github=False,
    )

    settled_cloud_csv = (
        "bet_id,created_at,match_date,league,home_team,away_team,market_type,selection,"
        "line,odds,stake,model_prob,ev_pct,is_whitelist,status,result_score,pnl,notes,closing_odds,clv_pct\n"
        "1,2026-12-10 15:58,12/12/2026,ENG-Premier League,Arsenal,Chelsea,主客和 (HAD),主勝 (Arsenal),"
        "0.0,2.00,100.0,55.0,10.0,1,全贏 (Won),2-0,100.0,雲端結算,0.0,0.0\n"
    )
    monkeypatch.setattr(
        sim_ledger,
        "_github_get_file_with_status",
        lambda token, repo, path, branch: (200, settled_cloud_csv, "sha2"),
    )

    ok, msg = sim_ledger.sync_ledger_from_github()
    assert ok is True
    df = sim_ledger.load_all_sim_bets()
    assert len(df) == 1
    assert df.iloc[0]["status"] == "全贏 (Won)"
    assert float(df.iloc[0]["pnl"]) == pytest.approx(100.0)
