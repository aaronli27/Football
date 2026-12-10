import os

try:
    import streamlit as st
except Exception:
    st = None

try:
    from http_client import http_get
    from pricing import remove_vig_three_way, remove_vig_two_way
    from team_utils import normalize_team, team_similarity
except ImportError:
    from src.http_client import http_get
    from src.pricing import remove_vig_three_way, remove_vig_two_way
    from src.team_utils import normalize_team, team_similarity

# The Odds API 聯賽鍵值對照（免費方案每月 500 次查詢，足以覆蓋每日銳盤比價）
ODDS_API_SPORT_KEYS = {
    "ENG-Premier League": "soccer_epl",
    "ENG-Championship": "soccer_efl_champ",
    "ESP-La Liga": "soccer_spain_la_liga",
    "GER-Bundesliga": "soccer_germany_bundesliga",
    "ITA-Serie A": "soccer_italy_serie_a",
    "FRA-Ligue 1": "soccer_france_ligue_one",
    "NED-Eredivisie": "soccer_netherlands_eredivisie",
    "POR-Primeira Liga": "soccer_portugal_primeira_liga",
    "JPN-J1 League": "soccer_japan_j_league",
    "NOR-Eliteserien": "soccer_norway_eliteserien",
    "UEFA-Champions-League": "soccer_uefa_champs_league",
}

SHARP_BOOKMAKER_PRIORITY = ("pinnacle", "betfair_ex_eu", "betfair_ex_uk", "matchbook", "marathonbet")


def get_odds_api_key() -> str:
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if not key and st is not None:
        try:
            if "ODDS_API_KEY" in st.secrets:
                key = str(st.secrets["ODDS_API_KEY"]).strip()
        except Exception:
            pass
    return key


def fetch_sharp_live_odds(league: str) -> dict:
    """
    從 The Odds API 拉取 Pinnacle / Betfair Exchange 即時銳盤（1X2 + 大小球）。
    若未設定 ODDS_API_KEY 則靜默回傳空字典（不影響系統其他功能，前端仍提供手動輸入銳盤比價）。
    """
    api_key = get_odds_api_key()
    sport_key = ODDS_API_SPORT_KEYS.get(league)
    if not api_key or not sport_key:
        return {}

    url = (
        f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
        f"?apiKey={api_key}&regions=eu,uk&markets=h2h,totals&oddsFormat=decimal"
    )
    try:
        resp = http_get(url, timeout=15)
        if resp.status_code != 200:
            return {}
        events = resp.json()
    except Exception:
        return {}

    sharp_map = {}
    for ev in events:
        h_team = normalize_team(ev.get("home_team", ""))
        a_team = normalize_team(ev.get("away_team", ""))
        bms = {b.get("key"): b for b in (ev.get("bookmakers") or [])}
        chosen = None
        for bk in SHARP_BOOKMAKER_PRIORITY:
            if bk in bms:
                chosen = bms[bk]
                break
        if chosen is None and bms:
            chosen = next(iter(bms.values()))
        if not chosen:
            continue

        entry = {"bookmaker": chosen.get("title", chosen.get("key", "Sharp"))}
        for mkt in chosen.get("markets") or []:
            mkey = mkt.get("key")
            outcomes = mkt.get("outcomes") or []
            if mkey == "h2h":
                for o in outcomes:
                    oname = str(o.get("name", ""))
                    price = float(o.get("price") or 0)
                    if price <= 1.0:
                        continue
                    if oname.lower() == "draw":
                        entry["draw_odd"] = price
                    elif team_similarity(oname, h_team) >= team_similarity(oname, a_team):
                        entry["home_odd"] = price
                    else:
                        entry["away_odd"] = price
            elif mkey == "totals":
                for o in outcomes:
                    oname = str(o.get("name", "")).lower()
                    price = float(o.get("price") or 0)
                    pt = o.get("point")
                    if price > 1.0 and pt is not None:
                        entry["goal_line"] = float(pt)
                        if oname == "over":
                            entry["over_g_odd"] = price
                        elif oname == "under":
                            entry["under_g_odd"] = price

        if entry.get("home_odd") and entry.get("draw_odd") and entry.get("away_odd"):
            sharp_map[f"{h_team} vs {a_team}"] = entry
    return sharp_map


def compute_sharp_to_soft_1x2(
    sharp_h: float,
    sharp_d: float,
    sharp_a: float,
    hkjc_h: float,
    hkjc_d: float,
    hkjc_a: float,
    model_probs: tuple[float, float, float] = None,
    model_confirm_weight: float = 0.20,
) -> dict:
    """
    Sharp-to-Soft 核心引擎：
    1. 以 Power Method 將全球最銳莊家（Pinnacle / Betfair Exchange）去水，得到公允機率 p_sharp。
    2. 若提供自研模型機率 (p_h, p_d, p_a)，以低權重 (預設 20%) 融合作為第二道確認濾網。
    3. 直接對照 HKJC 足智彩賠率，找出馬會變盤遲緩或單邊高估時的真實正期望值 (+EV)。
    """
    sh_h, sh_d, sh_a = remove_vig_three_way(sharp_h, sharp_d, sharp_a, method="power")
    if model_probs is not None:
        w = max(0.0, min(0.5, float(model_confirm_weight)))
        comb_h = (1.0 - w) * sh_h + w * model_probs[0]
        comb_d = (1.0 - w) * sh_d + w * model_probs[1]
        comb_a = (1.0 - w) * sh_a + w * model_probs[2]
        tot = comb_h + comb_d + comb_a
        comb_h, comb_d, comb_a = comb_h / tot, comb_d / tot, comb_a / tot
    else:
        comb_h, comb_d, comb_a = sh_h, sh_d, sh_a

    return {
        "sharp_fair_probs": (sh_h, sh_d, sh_a),
        "blended_probs": (comb_h, comb_d, comb_a),
        "sharp_edges": {
            "主勝": sh_h * hkjc_h - 1.0,
            "和局": sh_d * hkjc_d - 1.0,
            "客勝": sh_a * hkjc_a - 1.0,
        },
        "blended_edges": {
            "主勝": comb_h * hkjc_h - 1.0,
            "和局": comb_d * hkjc_d - 1.0,
            "客勝": comb_a * hkjc_a - 1.0,
        },
    }


def compute_sharp_to_soft_two_way(
    sharp_o1: float,
    sharp_o2: float,
    hkjc_o1: float,
    hkjc_o2: float,
    model_p1: float = None,
    model_confirm_weight: float = 0.20,
) -> dict:
    """兩項盤（大小球 / 亞盤）Sharp-to-Soft 銳盤對照馬會計算。"""
    sp1, sp2 = remove_vig_two_way(sharp_o1, sharp_o2, method="power")
    if model_p1 is not None:
        w = max(0.0, min(0.5, float(model_confirm_weight)))
        cp1 = (1.0 - w) * sp1 + w * float(model_p1)
        cp2 = 1.0 - cp1
    else:
        cp1, cp2 = sp1, sp2

    return {
        "sharp_fair_probs": (sp1, sp2),
        "blended_probs": (cp1, cp2),
        "sharp_edges": (sp1 * hkjc_o1 - 1.0, sp2 * hkjc_o2 - 1.0),
        "blended_edges": (cp1 * hkjc_o1 - 1.0, cp2 * hkjc_o2 - 1.0),
    }
