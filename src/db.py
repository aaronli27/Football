import re
import sqlite3
from pathlib import Path

try:
    from config import DB_PATH
    from team_utils import normalize_team
except ImportError:
    from src.config import DB_PATH
    from src.team_utils import normalize_team

LEGACY_MATCH_ID_RE = re.compile(r"^\d{2}/\d{2}/\d{4}_")


def get_connection(db_path: Path = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path is not None else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: Path = None):
    conn = get_connection(db_path)
    cursor = conn.cursor()

    # 1. 賽程與賽果表
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS matches (
        match_id TEXT PRIMARY KEY,
        league TEXT NOT NULL,
        season TEXT NOT NULL,
        date TEXT NOT NULL,
        home_team TEXT NOT NULL,
        away_team TEXT NOT NULL,
        home_goals INTEGER,
        away_goals INTEGER,
        status TEXT DEFAULT 'scheduled',
        kickoff_hk TEXT
    )
    """)

    match_cols = {row[1] for row in cursor.execute("PRAGMA table_info(matches)").fetchall()}
    if "kickoff_hk" not in match_cols:
        cursor.execute("ALTER TABLE matches ADD COLUMN kickoff_hk TEXT")

    # 2. 進階數據表 (xG、射門、射正、角球、npxG、PPDA)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS match_stats (
        match_id TEXT PRIMARY KEY,
        home_xg REAL,
        away_xg REAL,
        home_shots INTEGER,
        away_shots INTEGER,
        home_sot INTEGER,
        away_sot INTEGER,
        home_corners INTEGER,
        away_corners INTEGER,
        home_npxg REAL,
        away_npxg REAL,
        home_ppda REAL,
        away_ppda REAL,
        FOREIGN KEY (match_id) REFERENCES matches(match_id)
    )
    """)

    # 自動補齊舊表可能缺少的欄位
    existing_cols = {row[1] for row in cursor.execute("PRAGMA table_info(match_stats)").fetchall()}
    for col, dtype in [
        ("home_corners", "INTEGER"),
        ("away_corners", "INTEGER"),
        ("home_npxg", "REAL"),
        ("away_npxg", "REAL"),
        ("home_ppda", "REAL"),
        ("away_ppda", "REAL"),
        ("home_red_cards", "INTEGER"),
        ("away_red_cards", "INTEGER"),
        ("ht_home_goals", "INTEGER"),
        ("ht_away_goals", "INTEGER"),
    ]:
        if col not in existing_cols:
            cursor.execute(f"ALTER TABLE match_stats ADD COLUMN {col} {dtype}")

    # 3. 賠率歷史表 (支援初盤與收盤賠率)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS odds_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id TEXT NOT NULL,
        bookmaker TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        home_odd REAL,
        draw_odd REAL,
        away_odd REAL,
        asian_line REAL,
        home_ah_odd REAL,
        away_ah_odd REAL,
        ou_line REAL,
        over_odd REAL,
        under_odd REAL,
        open_home_odd REAL,
        open_draw_odd REAL,
        open_away_odd REAL,
        UNIQUE(match_id, bookmaker),
        FOREIGN KEY (match_id) REFERENCES matches(match_id)
    )
    """)
    cursor.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_odds_match_bookie ON odds_history(match_id, bookmaker)"
    )

    odds_cols = {row[1] for row in cursor.execute("PRAGMA table_info(odds_history)").fetchall()}
    for col, dtype in [
        ("open_home_odd", "REAL"),
        ("open_draw_odd", "REAL"),
        ("open_away_odd", "REAL"),
    ]:
        if col not in odds_cols:
            cursor.execute(f"ALTER TABLE odds_history ADD COLUMN {col} {dtype}")

    # 4. 每日滾動球隊戰力表
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS team_ratings (
        date TEXT NOT NULL,
        team TEXT NOT NULL,
        attack_strength REAL,
        defense_strength REAL,
        elo REAL,
        PRIMARY KEY (date, team)
    )
    """)

    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn.close()


def upsert_match_stats(
    cur: sqlite3.Cursor,
    match_id: str,
    home_xg,
    away_xg,
    home_shots,
    away_shots,
    home_sot,
    away_sot,
    home_corners,
    away_corners,
    home_red_cards=None,
    away_red_cards=None,
    ht_home_goals=None,
    ht_away_goals=None,
):
    """
    安全更新基礎技術統計（含紅牌與半場比數），保留既有 home_npxg / away_npxg / home_ppda / away_ppda 欄位不被覆蓋清空。
    """
    cur.execute(
        """
        INSERT INTO match_stats (
            match_id, home_xg, away_xg, home_shots, away_shots,
            home_sot, away_sot, home_corners, away_corners,
            home_red_cards, away_red_cards, ht_home_goals, ht_away_goals
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(match_id) DO UPDATE SET
            home_xg = COALESCE(excluded.home_xg, match_stats.home_xg),
            away_xg = COALESCE(excluded.away_xg, match_stats.away_xg),
            home_shots = COALESCE(excluded.home_shots, match_stats.home_shots),
            away_shots = COALESCE(excluded.away_shots, match_stats.away_shots),
            home_sot = COALESCE(excluded.home_sot, match_stats.home_sot),
            away_sot = COALESCE(excluded.away_sot, match_stats.away_sot),
            home_corners = COALESCE(excluded.home_corners, match_stats.home_corners),
            away_corners = COALESCE(excluded.away_corners, match_stats.away_corners),
            home_red_cards = COALESCE(excluded.home_red_cards, match_stats.home_red_cards),
            away_red_cards = COALESCE(excluded.away_red_cards, match_stats.away_red_cards),
            ht_home_goals = COALESCE(excluded.ht_home_goals, match_stats.ht_home_goals),
            ht_away_goals = COALESCE(excluded.ht_away_goals, match_stats.ht_away_goals)
        """,
        (
            match_id, home_xg, away_xg, home_shots, away_shots,
            home_sot, away_sot, home_corners, away_corners,
            home_red_cards, away_red_cards, ht_home_goals, ht_away_goals,
        ),
    )


def cleanup_legacy_and_corrupt_data(db_path: Path = None) -> dict:
    """
    清理與無損遷移歷史遺留資料污染：
    1. 掃描舊格式 match_id（DD/MM/YYYY_RawHome_RawAway）：
       - 若標準化後的新格式 match_id 已存在（例如 2526 雙重寫入），直接刪除重複舊記錄。
       - 若尚未存在（例如尚未重新抓取的 2627 賽季記錄），則無損原地遷移為標準化隊名與新格式 match_id。
    2. 將誤寫入 'KOR-K League 1' 的挪威超 (Eliteserien) 賽事遷移正名為 'NOR-Eliteserien'。
    """
    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        SELECT match_id, league, season, date, home_team, away_team
        FROM matches
        WHERE match_id GLOB '[0-9][0-9]/[0-9][0-9]/[0-9][0-9][0-9][0-9]_*'
        """
    )
    legacy_rows = cur.fetchall()
    removed_dups = 0
    migrated_legacy = 0

    for old_mid, league, season, d_str, raw_h, raw_a in legacy_rows:
        norm_h = normalize_team(raw_h)
        norm_a = normalize_team(raw_a)
        new_mid = f"{league}_{d_str}_{norm_h}_vs_{norm_a}".replace(" ", "_")
        norm_season = "2627" if str(season) in ("2026-2027", "2026/2027") else str(season)

        cur.execute("SELECT 1 FROM matches WHERE match_id = ?", (new_mid,))
        exists = cur.fetchone() is not None
        if exists:
            cur.execute("DELETE FROM match_stats WHERE match_id = ?", (old_mid,))
            cur.execute("DELETE FROM odds_history WHERE match_id = ?", (old_mid,))
            cur.execute("DELETE FROM matches WHERE match_id = ?", (old_mid,))
            removed_dups += 1
        else:
            cur.execute(
                "UPDATE matches SET match_id = ?, season = ?, home_team = ?, away_team = ? WHERE match_id = ?",
                (new_mid, norm_season, norm_h, norm_a, old_mid),
            )
            cur.execute("UPDATE OR IGNORE match_stats SET match_id = ? WHERE match_id = ?", (new_mid, old_mid))
            cur.execute("DELETE FROM match_stats WHERE match_id = ?", (old_mid,))
            cur.execute("UPDATE OR IGNORE odds_history SET match_id = ? WHERE match_id = ?", (new_mid, old_mid))
            cur.execute("DELETE FROM odds_history WHERE match_id = ?", (old_mid,))
            migrated_legacy += 1

    # 2. 檢查 KOR-K League 1 內是否混入挪威超球隊
    norway_markers = ("Bodo/Glimt", "Rosenborg", "Molde", "Viking", "Brann", "Tromso", "Valerenga", "Lillestrom")
    placeholders = ",".join(["?"] * len(norway_markers))
    cur.execute(
        f"""
        SELECT COUNT(*) FROM matches
        WHERE league = 'KOR-K League 1'
          AND (home_team IN ({placeholders}) OR away_team IN ({placeholders}))
        """,
        norway_markers + norway_markers,
    )
    corrupt_kor_hits = cur.fetchone()[0]
    migrated_nor = 0

    if corrupt_kor_hits > 0:
        cur.execute("SELECT match_id FROM matches WHERE league = 'KOR-K League 1' AND status = 'finished'")
        kor_mids = [r[0] for r in cur.fetchall()]
        for old_mid in kor_mids:
            new_mid = old_mid.replace("KOR-K_League_1_", "NOR-Eliteserien_", 1)
            if new_mid == old_mid:
                cur.execute("UPDATE matches SET league = 'NOR-Eliteserien' WHERE match_id = ?", (old_mid,))
                migrated_nor += 1
                continue

            cur.execute("SELECT 1 FROM matches WHERE match_id = ?", (new_mid,))
            exists = cur.fetchone() is not None
            if exists:
                cur.execute("DELETE FROM match_stats WHERE match_id = ?", (old_mid,))
                cur.execute("DELETE FROM odds_history WHERE match_id = ?", (old_mid,))
                cur.execute("DELETE FROM matches WHERE match_id = ?", (old_mid,))
            else:
                cur.execute(
                    "UPDATE matches SET match_id = ?, league = 'NOR-Eliteserien' WHERE match_id = ?",
                    (new_mid, old_mid),
                )
                cur.execute("UPDATE OR IGNORE match_stats SET match_id = ? WHERE match_id = ?", (new_mid, old_mid))
                cur.execute("DELETE FROM match_stats WHERE match_id = ?", (old_mid,))
                cur.execute("UPDATE OR IGNORE odds_history SET match_id = ? WHERE match_id = ?", (new_mid, old_mid))
                cur.execute("DELETE FROM odds_history WHERE match_id = ?", (old_mid,))
            migrated_nor += 1

    # 3. 清理 odds_history 中同一 match_id 的重複書商紀錄（優先保留 BetfairEx / 最新 id）
    cur.execute(
        """
        DELETE FROM odds_history
        WHERE id NOT IN (
            SELECT id FROM (
                SELECT id, ROW_NUMBER() OVER (
                    PARTITION BY match_id
                    ORDER BY CASE WHEN bookmaker = 'BetfairEx' THEN 0 ELSE 1 END, id DESC
                ) AS rn
                FROM odds_history
            ) WHERE rn = 1
        )
        """
    )
    deduped_odds = cur.rowcount

    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn.close()
    return {
        "removed_legacy_duplicates": removed_dups,
        "migrated_legacy_unique": migrated_legacy,
        "migrated_norway_from_kor": migrated_nor,
        "deduped_odds_rows": deduped_odds,
    }


if __name__ == "__main__":
    init_db()
    stats = cleanup_legacy_and_corrupt_data()
    print(f"資料庫結構升級與清理完成：{DB_PATH.resolve()} | {stats}")
