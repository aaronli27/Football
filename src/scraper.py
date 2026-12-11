import argparse
import io
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import pandas as pd

try:
    from config import (
        DB_PATH,
        EURO_LEAGUES,
        EXTRA_LEAGUES,
        ESPN_LEAGUES,
        get_current_euro_season_code,
        get_euro_seasons,
        iso_to_hk_datetime,
        now_hk,
    )
    from db import init_db, upsert_match_stats, cleanup_legacy_and_corrupt_data
    from http_client import http_get
    from team_utils import normalize_team
except ImportError:
    from src.config import (
        DB_PATH,
        EURO_LEAGUES,
        EXTRA_LEAGUES,
        ESPN_LEAGUES,
        get_current_euro_season_code,
        get_euro_seasons,
        iso_to_hk_datetime,
        now_hk,
    )
    from src.db import init_db, upsert_match_stats, cleanup_legacy_and_corrupt_data
    from src.http_client import http_get
    from src.team_utils import normalize_team

SEASONS = get_euro_seasons(num_seasons=7)


def _upsert_odds_row(cur: sqlite3.Cursor, data_dict: dict):
    """動態對齊現有 odds_history 欄位並安全寫入，避免任何 NOT NULL 約束衝突。"""
    cur.execute("PRAGMA table_info(odds_history)")
    cols_info = cur.fetchall()
    full_row = dict(data_dict)
    full_row.setdefault("bookmaker", "BFE/Pinnacle")
    full_row.setdefault("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    valid_cols = []
    vals = []
    for _, col_name, col_type, notnull, dflt_val, pk in cols_info:
        if col_name in full_row and full_row[col_name] is not None:
            valid_cols.append(col_name)
            vals.append(full_row[col_name])
        elif notnull == 1 and pk == 0 and dflt_val is None:
            valid_cols.append(col_name)
            t_upper = str(col_type).upper()
            vals.append(0.0 if ("REAL" in t_upper or "INT" in t_upper) else "BFE/Pinnacle")

    cols_sql = ", ".join(valid_cols)
    placeholders = ", ".join(["?"] * len(valid_cols))
    if "match_id" in full_row:
        cur.execute("DELETE FROM odds_history WHERE match_id = ?", (full_row["match_id"],))
    cur.execute(f"INSERT OR REPLACE INTO odds_history ({cols_sql}) VALUES ({placeholders})", vals)


def _safe_float(val):
    try:
        v = float(val)
        return None if pd.isna(v) else v
    except Exception:
        return None


def _safe_int(val):
    try:
        v = float(val)
        return None if pd.isna(v) else int(v)
    except Exception:
        return None


def _normalize_date_ddmmyyyy(raw_date: str) -> str:
    d_str = str(raw_date).strip()
    parts = d_str.split("/")
    if len(parts) == 3 and len(parts[-1]) == 2:
        return f"{parts[0]}/{parts[1]}/20{parts[2]}"
    return d_str


def parse_euro_csv_row(row, league_name: str, season: str) -> tuple:
    """
    解析 football-data.co.uk 單場賽事列：
    - 優先採用 2627 新增的官方真實 HxG / AxG，否則退回射門／射正／角球估算。
    - 優先採用抽水最低的 Betfair Exchange (BFEC/BFE) 與 Pinnacle (PSC/PS) 銳盤，最後才退回 B365。
    - 同時解析紅牌數 (HR/AR) 與半場比數 (HTHG/HTAG)。
    """
    d_str = _normalize_date_ddmmyyyy(row["Date"])
    h_team = normalize_team(row["HomeTeam"])
    a_team = normalize_team(row["AwayTeam"])
    hg, ag = int(row["FTHG"]), int(row["FTAG"])
    mid = f"{league_name}_{d_str}_{h_team}_vs_{a_team}".replace(" ", "_")

    hs, as_ = _safe_int(row.get("HS")), _safe_int(row.get("AS"))
    hst, ast = _safe_int(row.get("HST")), _safe_int(row.get("AST"))
    hc, ac = _safe_int(row.get("HC")), _safe_int(row.get("AC"))
    hr, ar = _safe_int(row.get("HR")), _safe_int(row.get("AR"))
    hthg, htag = _safe_int(row.get("HTHG")), _safe_int(row.get("HTAG"))

    real_hxg = _safe_float(row.get("HxG"))
    real_axg = _safe_float(row.get("AxG"))
    if real_hxg is not None and real_axg is not None:
        h_xg, a_xg = round(real_hxg, 3), round(real_axg, 3)
    elif hs is not None and hst is not None and as_ is not None and ast is not None:
        h_xg = round(hst * 0.29 + max(0, hs - hst) * 0.035 + (hc or 0) * 0.015, 3)
        a_xg = round(ast * 0.29 + max(0, as_ - ast) * 0.035 + (ac or 0) * 0.015, 3)
    else:
        h_xg, a_xg = None, None

    # 銳盤優先：Betfair Exchange (<1% vig) -> Pinnacle (~2% vig) -> Bet365
    h_odd = _safe_float(row.get("BFECH")) or _safe_float(row.get("PSCH")) or _safe_float(row.get("B365CH")) or _safe_float(row.get("B365H"))
    d_odd = _safe_float(row.get("BFECD")) or _safe_float(row.get("PSCD")) or _safe_float(row.get("B365CD")) or _safe_float(row.get("B365D"))
    a_odd = _safe_float(row.get("BFECA")) or _safe_float(row.get("PSCA")) or _safe_float(row.get("B365CA")) or _safe_float(row.get("B365A"))

    open_h = _safe_float(row.get("BFEH")) or _safe_float(row.get("PSH")) or _safe_float(row.get("B365H"))
    open_d = _safe_float(row.get("BFED")) or _safe_float(row.get("PSD")) or _safe_float(row.get("B365D"))
    open_a = _safe_float(row.get("BFEA")) or _safe_float(row.get("PSA")) or _safe_float(row.get("B365A"))

    ah_line = _safe_float(row.get("AHCh"))
    if ah_line is None:
        ah_line = _safe_float(row.get("AHh"))
    h_ah = _safe_float(row.get("BFECAHH")) or _safe_float(row.get("PCAHH")) or _safe_float(row.get("B365CAHH")) or _safe_float(row.get("B365AHH"))
    a_ah = _safe_float(row.get("BFECAHA")) or _safe_float(row.get("PCAHA")) or _safe_float(row.get("B365CAHA")) or _safe_float(row.get("B365AHA"))

    over_o = _safe_float(row.get("BFEC>2.5")) or _safe_float(row.get("PC>2.5")) or _safe_float(row.get("B365C>2.5")) or _safe_float(row.get("B365>2.5"))
    under_o = _safe_float(row.get("BFEC<2.5")) or _safe_float(row.get("PC<2.5")) or _safe_float(row.get("B365C<2.5")) or _safe_float(row.get("B365<2.5"))

    bookie = "BetfairEx" if _safe_float(row.get("BFECH")) else ("Pinnacle/B365")
    match_tuple = (mid, league_name, season, d_str, h_team, a_team, hg, ag, "finished")
    stats_tuple = (mid, h_xg, a_xg, hs, as_, hst, ast, hc, ac, hr, ar, hthg, htag)
    odds_dict = None
    if h_odd and d_odd and a_odd:
        odds_dict = {
            "match_id": mid,
            "bookmaker": bookie,
            "home_odd": h_odd,
            "draw_odd": d_odd,
            "away_odd": a_odd,
            "open_home_odd": open_h,
            "open_draw_odd": open_d,
            "open_away_odd": open_a,
            "asian_line": ah_line,
            "home_ah_odd": h_ah,
            "away_ah_odd": a_ah,
            "ou_line": 2.5,
            "over_odd": over_o,
            "under_odd": under_o,
        }
    return match_tuple, stats_tuple, odds_dict


def _download_euro_csv(league_name: str, code: str, season: str):
    url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
    try:
        resp = http_get(url, timeout=20)
        if resp.status_code != 200 or not resp.text.strip():
            return league_name, season, None, None
        df = pd.read_csv(io.StringIO(resp.text))
        if not {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(df.columns):
            return league_name, season, None, None
        return league_name, season, df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]), None
    except Exception as e:
        return league_name, season, None, str(e)


def fetch_euro_historical(seasons: list[str] = None, full_history: bool = False):
    """
    併發抓取歐洲八大聯賽歷史賽果、真實 HxG、紅牌與 Betfair/Pinnacle 銳盤賠率。
    預設僅增量更新「當季」（耗時約 3–5 秒），傳入 full_history=True 則完整重建近 7 季。
    """
    if seasons is not None:
        target_seasons = seasons
    elif full_history:
        target_seasons = get_euro_seasons(num_seasons=7)
    else:
        target_seasons = [get_current_euro_season_code()]

    tasks = [(lg, code, s) for lg, code in EURO_LEAGUES.items() for s in target_seasons]
    downloaded = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_download_euro_csv, lg, code, s) for lg, code, s in tasks]
        for f in as_completed(futs):
            lg, s, df, err = f.result()
            if err:
                print(f"[警告] 抓取 {lg} ({s}) 失敗: {err}")
            elif df is not None:
                downloaded.append((lg, s, df))

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    total_inserted = 0
    real_xg_count = 0

    for league_name, season, df in downloaded:
        has_real_xg = "HxG" in df.columns and "AxG" in df.columns
        for _, row in df.iterrows():
            match_t, stats_t, odds_d = parse_euro_csv_row(row, league_name, season)
            cur.execute(
                "INSERT OR REPLACE INTO matches "
                "(match_id, league, season, date, home_team, away_team, home_goals, away_goals, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                match_t,
            )
            upsert_match_stats(cur, *stats_t)
            if has_real_xg and _safe_float(row.get("HxG")) is not None:
                real_xg_count += 1
            if odds_d:
                _upsert_odds_row(cur, odds_d)
            total_inserted += 1

    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn.close()
    print(f"[歐洲八大聯賽] 已同步賽季 {target_seasons} 共 {total_inserted} 場（含官方真實 HxG/AxG：{real_xg_count} 場）。")


def fetch_extra_historical(days_back: int = 90, full_history: bool = False):
    """抓取日職 J1 與挪威超等 football-data.co.uk/new/ 聯賽，預設增量抓近 90 天並嚴格校驗 Country。"""
    lookback = 2100 if full_history else days_back
    cutoff_dt = datetime.now() - pd.Timedelta(days=lookback)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    total_inserted = 0

    for league_name, meta in EXTRA_LEAGUES.items():
        code = meta["code"]
        expected_country = meta["expected_country"].lower()
        url = f"https://www.football-data.co.uk/new/{code}.csv"
        try:
            resp = http_get(url, timeout=25)
            if resp.status_code != 200 or not resp.text.strip():
                continue
            df = pd.read_csv(io.StringIO(resp.text))
            if not {"Date", "Home", "Away", "HG", "AG"}.issubset(df.columns):
                print(f"[警告] {league_name} ({code}.csv) 欄位異常，略過寫入。")
                continue

            if "Country" in df.columns:
                countries = {str(c).strip().lower() for c in df["Country"].dropna().unique()}
                if countries and expected_country not in countries:
                    print(f"[防護阻擋] {league_name} 預期國家為 '{expected_country}'，實際為 {countries}，已拒絕寫入！")
                    continue

            df = df.dropna(subset=["Date", "Home", "Away", "HG", "AG"])

            for _, row in df.iterrows():
                d_str = _normalize_date_ddmmyyyy(row["Date"])
                dt_obj = pd.to_datetime(d_str, format="%d/%m/%Y", errors="coerce")
                if pd.isna(dt_obj) or dt_obj < cutoff_dt:
                    continue

                h_team = normalize_team(row["Home"])
                a_team = normalize_team(row["Away"])
                hg, ag = int(row["HG"]), int(row["AG"])
                season_str = str(row.get("Season", dt_obj.year))
                mid = f"{league_name}_{d_str}_{h_team}_vs_{a_team}".replace(" ", "_")

                cur.execute(
                    "INSERT OR REPLACE INTO matches "
                    "(match_id, league, season, date, home_team, away_team, home_goals, away_goals, status) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (mid, league_name, season_str, d_str, h_team, a_team, hg, ag, "finished"),
                )

                h_odd = _safe_float(row.get("BFECH")) or _safe_float(row.get("PSCH")) or _safe_float(row.get("MaxCH")) or _safe_float(row.get("AvgCH"))
                d_odd = _safe_float(row.get("BFECD")) or _safe_float(row.get("PSCD")) or _safe_float(row.get("MaxCD")) or _safe_float(row.get("AvgCD"))
                a_odd = _safe_float(row.get("BFECA")) or _safe_float(row.get("PSCA")) or _safe_float(row.get("MaxCA")) or _safe_float(row.get("AvgCA"))
                open_h = _safe_float(row.get("BFEH")) or _safe_float(row.get("PSH")) or _safe_float(row.get("AvgH"))
                open_d = _safe_float(row.get("BFED")) or _safe_float(row.get("PSD")) or _safe_float(row.get("AvgD"))
                open_a = _safe_float(row.get("BFEA")) or _safe_float(row.get("PSA")) or _safe_float(row.get("AvgA"))

                if h_odd and d_odd and a_odd:
                    _upsert_odds_row(cur, {
                        "match_id": mid,
                        "bookmaker": "BFE/Pinnacle" if _safe_float(row.get("BFECH")) else "Pinnacle/Avg",
                        "home_odd": h_odd,
                        "draw_odd": d_odd,
                        "away_odd": a_odd,
                        "open_home_odd": open_h,
                        "open_draw_odd": open_d,
                        "open_away_odd": open_a,
                        "ou_line": 2.5,
                    })
                total_inserted += 1
        except Exception as e:
            print(f"[警告] 抓取 {league_name} 失敗: {e}")

    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn.close()
    print(f"[日職/挪威超] 已同步近 {lookback} 天共 {total_inserted} 場賽果與賠率。")


fetch_extra_asian_historical = fetch_extra_historical


def _fetch_espn_league_upcoming_day(league_name: str, code: str, dt_str: str, current_season: str) -> list:
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/scoreboard?dates={dt_str}"
    rows = []
    try:
        resp = http_get(url, timeout=15)
        if resp.status_code != 200:
            return rows
        for ev in resp.json().get("events", []):
            state = ev.get("status", {}).get("type", {}).get("state", "")
            if state != "pre":
                continue
            comps = ev.get("competitions", [{}])[0].get("competitors", [])
            if len(comps) < 2:
                continue
            raw_h = next((c["team"]["displayName"] for c in comps if c.get("homeAway") == "home"), "")
            raw_a = next((c["team"]["displayName"] for c in comps if c.get("homeAway") == "away"), "")
            h_team, a_team = normalize_team(raw_h), normalize_team(raw_a)
            raw_date = ev.get("date", "")
            hk_dt = iso_to_hk_datetime(raw_date)
            if hk_dt is not None:
                dt_fmt = hk_dt.strftime("%d/%m/%Y")
                kickoff_hk = hk_dt.strftime("%Y-%m-%d %H:%M")
            else:
                dt_fmt = datetime.strptime(raw_date[:10], "%Y-%m-%d").strftime("%d/%m/%Y")
                kickoff_hk = ""
            mid = f"SCHED_{league_name}_{dt_fmt}_{h_team}_vs_{a_team}".replace(" ", "_")
            rows.append((mid, league_name, current_season, dt_fmt, h_team, a_team, None, None, "scheduled", kickoff_hk))
    except Exception:
        pass
    return rows


def fetch_espn_upcoming(days_ahead: int = 7):
    """
    併發逐日從 ESPN Scoreboard API 抓取全部 10 大聯賽 + 歐聯未來 7 天待開賽賽程，
    統一轉換為香港時間 (UTC+8) 日期與精確開賽時間（包含香港凌晨 00:00~07:59 跨日賽事）。
    """
    init_db()
    current_season = get_current_euro_season_code()
    targets = [(lg, code) for lg, code in ESPN_LEAGUES.items() if lg != "KOR-K League 1"]
    today_hk = now_hk()
    # 從昨天 UTC 開始查起，確保香港凌晨 00:00~07:59 開波（對應前一天 UTC）的賽事不遺漏
    date_strs = [(today_hk + timedelta(days=d)).strftime("%Y%m%d") for d in range(-1, max(1, days_ahead) + 1)]

    dedup_rows = {}
    tasks = [(lg, code, d_str) for lg, code in targets for d_str in date_strs]
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_fetch_espn_league_upcoming_day, lg, code, d_str, current_season) for lg, code, d_str in tasks]
        for f in as_completed(futs):
            for row in f.result():
                dedup_rows[row[0]] = row

    new_rows = list(dedup_rows.values())
    if new_rows:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("DELETE FROM matches WHERE status = 'scheduled'")
        cur.executemany(
            "INSERT OR REPLACE INTO matches "
            "(match_id, league, season, date, home_team, away_team, home_goals, away_goals, status, kickoff_hk) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            new_rows,
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.close()
    print(f"[未來賽程] 已併發從 ESPN 同步未來 {days_ahead} 天共 {len(new_rows)} 場待開賽賽事（香港時間 HKT，賽季 {current_season}）。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="足球歷史賽果、銳盤賠率與未來賽程同步工具")
    parser.add_argument("--full", action="store_true", help="全量重抓近 7 季歷史資料（預設為快速增量更新當季）")
    parser.add_argument("--seasons", nargs="+", default=None, help="指定歐洲賽季代碼（例如 --seasons 2526 2627）")
    args = parser.parse_args()

    init_db()
    cleanup_stats = cleanup_legacy_and_corrupt_data()
    print(f"[資料庫衛生檢查] {cleanup_stats}")
    fetch_euro_historical(seasons=args.seasons, full_history=args.full)
    fetch_extra_historical(full_history=args.full)
    fetch_espn_upcoming()
