import sqlite3
from datetime import datetime, timedelta

from db import cleanup_legacy_and_corrupt_data, init_db, upsert_match_stats
from lineup_intel import get_auto_rest_days


def test_upsert_match_stats_preserves_npxg_and_ppda(tmp_path):
    db_file = tmp_path / "test_soccer.db"
    init_db(db_file)
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()

    cur.execute(
        "INSERT INTO matches (match_id, league, season, date, home_team, away_team, home_goals, away_goals, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ENG-Premier_League_01/11/2026_Arsenal_vs_Chelsea", "ENG-Premier League", "2627", "01/11/2026", "Arsenal", "Chelsea", 2, 1, "finished"),
    )
    cur.execute(
        "INSERT INTO match_stats (match_id, home_xg, away_xg, home_npxg, away_npxg, home_ppda, away_ppda) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("ENG-Premier_League_01/11/2026_Arsenal_vs_Chelsea", 1.8, 0.9, 1.04, 0.9, 8.2, 13.5),
    )

    # 模擬每日爬蟲重新寫入基礎射門與角球統計，不可洗掉 npxG 與 PPDA
    upsert_match_stats(cur, "ENG-Premier_League_01/11/2026_Arsenal_vs_Chelsea", 1.85, 0.95, 14, 7, 6, 3, 7, 2)
    conn.commit()

    row = cur.execute(
        "SELECT home_shots, home_npxg, home_ppda, away_ppda FROM match_stats WHERE match_id = ?",
        ("ENG-Premier_League_01/11/2026_Arsenal_vs_Chelsea",),
    ).fetchone()
    conn.close()

    assert row == (14, 1.04, 8.2, 13.5)


def test_cleanup_removes_legacy_duplicates_and_migrates_norway(tmp_path):
    db_file = tmp_path / "test_clean.db"
    init_db(db_file)
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()

    cur.executemany(
        "INSERT INTO matches (match_id, league, season, date, home_team, away_team, home_goals, away_goals, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("15/08/2025_Liverpool_Bournemouth", "ENG-Premier League", "2526", "15/08/2025", "Liverpool", "Bournemouth", 4, 2, "finished"),
            ("ENG-Premier_League_15/08/2025_Liverpool_vs_Bournemouth", "ENG-Premier League", "2526", "15/08/2025", "Liverpool", "Bournemouth", 4, 2, "finished"),
            ("07/11/2026_Nott'm Forest_Man City", "ENG-Premier League", "2026-2027", "07/11/2026", "Nott'm Forest", "Man City", 2, 1, "finished"),
            ("KOR-K_League_1_08/11/2026_Tromso_vs_Bodo/Glimt", "KOR-K League 1", "2026", "08/11/2026", "Tromso", "Bodo/Glimt", 1, 2, "finished"),
        ],
    )
    conn.commit()
    conn.close()

    stats = cleanup_legacy_and_corrupt_data(db_file)
    assert stats["removed_legacy_duplicates"] == 1
    assert stats["migrated_legacy_unique"] == 1
    assert stats["migrated_norway_from_kor"] == 1

    conn = sqlite3.connect(db_file)
    rows = conn.execute("SELECT match_id, league, season, home_team, away_team FROM matches ORDER BY match_id").fetchall()
    conn.close()
    assert rows == [
        ("ENG-Premier_League_07/11/2026_Nottingham_Forest_vs_Manchester_City", "ENG-Premier League", "2627", "Nottingham Forest", "Manchester City"),
        ("ENG-Premier_League_15/08/2025_Liverpool_vs_Bournemouth", "ENG-Premier League", "2526", "Liverpool", "Bournemouth"),
        ("NOR-Eliteserien_08/11/2026_Tromso_vs_Bodo/Glimt", "NOR-Eliteserien", "2026", "Tromso", "Bodo/Glimt"),
    ]


def test_auto_rest_days_works_cross_league_for_ucl(tmp_path):
    db_file = tmp_path / "test_rest.db"
    init_db(db_file)
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()

    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    sched_date = (today + timedelta(days=1)).strftime("%d/%m/%Y")
    arsenal_prev = (today - timedelta(days=2)).strftime("%d/%m/%Y")  # 3 天休息
    madrid_prev = (today - timedelta(days=4)).strftime("%d/%m/%Y")   # 5 天休息

    cur.executemany(
        "INSERT INTO matches (match_id, league, season, date, home_team, away_team, home_goals, away_goals, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("EPL_1", "ENG-Premier League", "2627", arsenal_prev, "Arsenal", "Chelsea", 2, 1, "finished"),
            ("LALIGA_1", "ESP-La Liga", "2627", madrid_prev, "Real Madrid", "Sevilla", 3, 0, "finished"),
            ("UCL_1", "UEFA-Champions-League", "2627", sched_date, "Arsenal", "Real Madrid", None, None, "scheduled"),
        ],
    )
    conn.commit()
    conn.close()

    h_rest, a_rest = get_auto_rest_days("UEFA-Champions-League", "Arsenal", "Real Madrid", db_path=db_file)
    assert h_rest == 3
    assert a_rest == 5
