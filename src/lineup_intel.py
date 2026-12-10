import sqlite3
import time
from datetime import datetime
from pathlib import Path
import pandas as pd

_SCOREBOARD_CACHE: dict[str, tuple[float, dict]] = {}
_SCOREBOARD_TTL = 300.0


def _get_espn_scoreboard(code: str, timeout: int = 6) -> dict:
    now = time.time()
    cached = _SCOREBOARD_CACHE.get(code)
    if cached and (now - cached[0]) < _SCOREBOARD_TTL:
        return cached[1]
    sb_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/scoreboard"
    data = http_get(sb_url, timeout=timeout).json()
    _SCOREBOARD_CACHE[code] = (now, data)
    return data

try:
    from config import DB_PATH, ESPN_LEAGUES
    from http_client import http_get
    from team_utils import normalize_team
except ImportError:
    from src.config import DB_PATH, ESPN_LEAGUES
    from src.http_client import http_get
    from src.team_utils import normalize_team


def get_auto_rest_days(league: str, home_team: str, away_team: str, db_path: Path = None) -> tuple[int, int]:
    """
    從 SQLite 資料庫跨全聯賽自動計算兩隊距離上一場正式比賽的真實休息天數
    （涵蓋本土聯賽與歐聯交叉賽程，避免週中歐聯或週末聯賽被漏算）。
    """
    target_db = Path(db_path) if db_path is not None else DB_PATH
    if not target_db.exists():
        return 6, 6

    conn = sqlite3.connect(target_db)
    df = pd.read_sql_query(
        """
        SELECT league, date, home_team, away_team, status
        FROM matches
        WHERE home_team IN (?, ?) OR away_team IN (?, ?)
        """,
        conn,
        params=(home_team, away_team, home_team, away_team),
    )
    conn.close()

    if df.empty:
        return 6, 6

    df["dt"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=["dt"])
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

    # 優先找本聯賽的待開賽日期；若找不到則預設今天
    sched = df[
        (df["status"] == "scheduled")
        & (df["home_team"] == home_team)
        & (df["away_team"] == away_team)
        & (df["dt"] >= today)
    ]
    if league:
        lg_sched = sched[sched["league"] == league]
        if not lg_sched.empty:
            sched = lg_sched
    sched = sched.sort_values("dt")
    target_dt = sched.iloc[0]["dt"] if not sched.empty else today

    # 跨全聯賽查詢最近一場已完賽紀錄
    finished = df[(df["status"] == "finished") & (df["dt"] < target_dt)]

    def calc_team_rest(team: str) -> int:
        t_games = finished[(finished["home_team"] == team) | (finished["away_team"] == team)].sort_values("dt")
        if t_games.empty:
            return 6
        last_dt = t_games.iloc[-1]["dt"]
        days = int((target_dt - last_dt).days)
        return max(2, min(21, days))

    return calc_team_rest(home_team), calc_team_rest(away_team)


def _map_espn_formation(raw_form: str) -> str:
    """將 ESPN 陣型字串 (如 '4-3-3', '3-4-2-1') 對應至系統 FORMATION_PROFILES 鍵值。"""
    f = str(raw_form).strip()
    if f.startswith("4-3-3"):
        return "4-3-3 (高位逼搶/邊路推進)"
    if f.startswith("4-2-3-1") or f.startswith("4-1-4-1"):
        return "4-2-3-1 (均衡控球/雙後腰)"
    if f.startswith("3-5-2") or f.startswith("3-1-4-2"):
        return "3-5-2 (三中衛/中路密集)"
    if f.startswith("3-4-3") or f.startswith("3-4-2-1"):
        return "3-4-3 (翼衛壓上/高節奏對攻)"
    if f.startswith("5-3-2") or f.startswith("5-4-1") or f.startswith("4-5-1"):
        return "5-3-2 / 5-4-1 (低位死守/防反)"
    if f.startswith("4-4-2") or f.startswith("4-4-1-1"):
        return "4-4-2 (雙前鋒/平行中場)"
    return "標準 / 未知"


def fetch_match_lineup_and_injuries(league: str, home_team: str, away_team: str) -> dict:
    """
    透過 ESPN Scoreboard + Summary Endpoint 自動抓取：
    1. 兩隊當輪傷停名單 (Injuries / Suspensions) 並依位置計算進攻/防守折減係數
    2. 賽前 1 小時官方正選 11 人名單 (Starting XI) 與實際陣型
    3. 資料庫真實跨賽事休息天數
    """
    h_rest, a_rest = get_auto_rest_days(league, home_team, away_team)
    result = {
        "found_event": False,
        "home_rest_days": h_rest,
        "away_rest_days": a_rest,
        "home_formation": "標準 / 未知",
        "away_formation": "標準 / 未知",
        "lineup_confirmed": False,
        "home_xi": [],
        "away_xi": [],
        "home_injuries": [],
        "away_injuries": [],
        "h_att_mult": 1.0,
        "h_def_mult": 1.0,
        "a_att_mult": 1.0,
        "a_def_mult": 1.0,
        "summary_note": f"自動計算休息天數：主隊休 {h_rest} 天 vs 客隊休 {a_rest} 天（暫無 ESPN 傷停明細）",
    }

    code = ESPN_LEAGUES.get(league)
    if not code:
        return result

    try:
        sb_resp = _get_espn_scoreboard(code, timeout=6)
        event_id = None
        for ev in sb_resp.get("events", []):
            comps = ev.get("competitions", [{}])[0].get("competitors", [])
            if len(comps) < 2:
                continue
            raw_h = next((c["team"]["displayName"] for c in comps if c.get("homeAway") == "home"), "")
            raw_a = next((c["team"]["displayName"] for c in comps if c.get("homeAway") == "away"), "")
            if normalize_team(raw_h) == home_team and normalize_team(raw_a) == away_team:
                event_id = ev.get("id")
                break

        if not event_id:
            return result

        result["found_event"] = True
        sum_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/summary?event={event_id}"
        sum_data = http_get(sum_url, timeout=6).json()

        for roster_block in sum_data.get("rosters", []):
            side = roster_block.get("homeAway", "")
            raw_form = roster_block.get("formation", "")
            starters = [
                p.get("athlete", {}).get("displayName", "")
                for p in roster_block.get("roster", [])
                if p.get("starter") is True
            ]
            if side == "home":
                if raw_form:
                    result["home_formation"] = _map_espn_formation(raw_form)
                if len(starters) >= 11:
                    result["home_xi"] = starters[:11]
                    result["lineup_confirmed"] = True
            elif side == "away":
                if raw_form:
                    result["away_formation"] = _map_espn_formation(raw_form)
                if len(starters) >= 11:
                    result["away_xi"] = starters[:11]
                    result["lineup_confirmed"] = True

        def eval_injury_impact(inj_list: list):
            att_penalty = 0.0
            def_penalty = 0.0
            formatted = []
            for item in inj_list:
                athlete = item.get("athlete", {})
                name = athlete.get("displayName", "未知球員")
                pos = athlete.get("position", {}).get("abbreviation", "")
                status = item.get("status", "Out")
                is_out = any(k in str(status).lower() for k in ["out", "suspend", "injur"])
                weight = 1.0 if is_out else 0.45

                if pos in ["F", "FW", "ST", "CF", "LW", "RW"]:
                    att_penalty += 0.045 * weight
                elif pos in ["M", "MF", "CM", "CAM", "CDM", "LM", "RM"]:
                    att_penalty += 0.030 * weight
                    def_penalty += 0.020 * weight
                elif pos in ["D", "DF", "CB", "LB", "RB", "G", "GK"]:
                    def_penalty += 0.035 * weight
                else:
                    att_penalty += 0.020 * weight

                formatted.append(f"{name} ({pos or '主力'} - {status})")

            att_mult = round(max(0.85, 1.0 - att_penalty), 3)
            def_mult = round(min(1.12, 1.0 + def_penalty), 3)
            return att_mult, def_mult, formatted

        for inj_team in sum_data.get("injuries", []):
            t_name = normalize_team(inj_team.get("team", {}).get("displayName", ""))
            injs = inj_team.get("injuries", [])
            if t_name == home_team:
                ha, hd, h_fmt = eval_injury_impact(injs)
                result["h_att_mult"], result["h_def_mult"], result["home_injuries"] = ha, hd, h_fmt
            elif t_name == away_team:
                aa, ad, a_fmt = eval_injury_impact(injs)
                result["a_att_mult"], result["a_def_mult"], result["away_injuries"] = aa, ad, a_fmt

        h_drop = round((1.0 - result["h_att_mult"]) * 100, 1)
        a_drop = round((1.0 - result["a_att_mult"]) * 100, 1)
        xi_tag = "✅ 已鎖定賽前官方正選 11 人" if result["lineup_confirmed"] else "⏳ 尚未公布賽前正選（已套用最新傷停折減）"
        result["summary_note"] = (
            f"{xi_tag} ｜ 傷停進攻折減：主隊 **-{h_drop}%**（缺陣 {len(result['home_injuries'])} 人）vs "
            f"客隊 **-{a_drop}%**（缺陣 {len(result['away_injuries'])} 人）"
        )
        return result

    except Exception:
        return result
