try:
    from config import ESPN_LEAGUES
    from http_client import http_get
    from team_utils import normalize_team
except ImportError:
    from src.config import ESPN_LEAGUES
    from src.http_client import http_get
    from src.team_utils import normalize_team


def ml_to_decimal(ml):
    """將美式賠率 (Moneyline) 安全轉換為十進制賠率。"""
    if ml is None:
        return None
    try:
        val = float(ml)
    except Exception:
        return None
    if val == 0:
        return None
    return round(1.0 + (val / 100.0), 2) if val > 0 else round(1.0 + (100.0 / abs(val)), 2)


def fetch_espn_live_odds(league: str) -> dict:
    """
    從 ESPN 公開賽程介面抓取賽前主客和與大小球賠率，並轉為十進制賠率。
    回傳以 '標準化主隊 vs 標準化客隊' 為鍵值的字典。
    """
    code = ESPN_LEAGUES.get(league)
    if not code:
        return {}
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/scoreboard"
    try:
        resp = http_get(url, timeout=10)
        events = resp.json().get("events", []) if resp.status_code == 200 else []
    except Exception:
        return {}

    odds_map = {}
    for ev in events:
        comp = ev.get("competitions", [{}])[0]
        competitors = comp.get("competitors", [])
        if len(competitors) < 2:
            continue
        raw_h = next((c["team"]["displayName"] for c in competitors if c.get("homeAway") == "home"), "")
        raw_a = next((c["team"]["displayName"] for c in competitors if c.get("homeAway") == "away"), "")
        home, away = normalize_team(raw_h), normalize_team(raw_a)

        odds_list = comp.get("odds") or []
        if not odds_list or not isinstance(odds_list[0], dict):
            continue
        primary = odds_list[0]

        h_ml = (primary.get("homeTeamOdds") or {}).get("moneyLine")
        a_ml = (primary.get("awayTeamOdds") or {}).get("moneyLine")
        d_ml = (primary.get("drawOdds") or {}).get("moneyLine")
        ou_line = primary.get("overUnder")

        odds_map[f"{home} vs {away}"] = {
            "home_odd": ml_to_decimal(h_ml),
            "draw_odd": ml_to_decimal(d_ml),
            "away_odd": ml_to_decimal(a_ml),
            "goal_line": float(ou_line) if ou_line else 2.5,
        }
    return odds_map
