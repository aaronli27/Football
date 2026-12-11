from datetime import timedelta
import time

try:
    from config import iso_to_hk_datetime, now_hk
    from http_client import http_post_json
    from team_utils import normalize_team, parse_handicap_line, team_similarity
except ImportError:
    from src.config import iso_to_hk_datetime, now_hk
    from src.http_client import http_post_json
    from src.team_utils import normalize_team, parse_handicap_line, team_similarity

HKJC_BASE_PAGE = "https://bet.hkjc.com/ch/football/allodds"
HKJC_POST_URL = "https://info.cld.hkjc.com/graphql/base/"

HKJC_HEADERS = {
    "Accept": "*/*",
    "Accept-Language": "zh-HK,zh;q=0.9,en;q=0.8",
    "Content-Type": "application/json",
    "Origin": "https://bet.hkjc.com",
    "Referer": "https://bet.hkjc.com/",
}

EXACT_MATCH_ODDS_QUERY = (
    "query matchList($startIndex:Int$endIndex:Int$startDate:String$endDate:String"
    "$matchIds:[String]$tournIds:[String]$fbOddsTypes:[FBOddsType]!$fbOddsTypesM:[FBOddsType]!"
    "$inplayOnly:Boolean$featuredMatchesOnly:Boolean$frontEndIds:[String]"
    "$earlySettlementOnly:Boolean$showAllMatch:Boolean){"
    "matches(startIndex:$startIndex endIndex:$endIndex startDate:$startDate endDate:$endDate "
    "matchIds:$matchIds tournIds:$tournIds fbOddsTypes:$fbOddsTypesM inplayOnly:$inplayOnly "
    "featuredMatchesOnly:$featuredMatchesOnly frontEndIds:$frontEndIds "
    "earlySettlementOnly:$earlySettlementOnly showAllMatch:$showAllMatch){"
    "id frontEndId matchDate kickOffTime status updateAt sequence esIndicatorEnabled "
    "homeTeam{id name_en name_ch}awayTeam{id name_en name_ch}"
    "tournament{id frontEndId nameProfileId isInteractiveServiceAvailable code name_en name_ch}"
    "isInteractiveServiceAvailable inplayDelay venue{code name_en name_ch}"
    "tvChannels{code name_en name_ch}liveEvents{id code}featureStartTime featureMatchSequence "
    "poolInfo{normalPools inplayPools sellingPools ntsInfo entInfo definedPools "
    "ngsInfo{str name_en name_ch instNo}agsInfo{str name_en name_ch}}"
    "runningResult{homeScore awayScore corner homeCorner awayCorner}"
    "runningResultExtra{homeScore awayScore corner homeCorner awayCorner}"
    "adminOperation{remark{typ}}"
    "foPools(fbOddsTypes:$fbOddsTypes){"
    "id status oddsType instNo inplay name_ch name_en updateAt expectedSuspendDateTime "
    "lines{lineId status condition main combinations{"
    "combId str status offerEarlySettlement currentOdds selections{selId str name_ch name_en}"
    "}}}}}"
)

# HKJC 前端官方白名單完整 47 彩池枚舉清單
WHITELISTED_ALL_ODDS_TYPES = [
    "HAD", "EHA", "SGA", "CHP", "TQL", "FHA", "HHA", "HDC", "EDC",
    "HIL", "EHL", "FHL", "CHL", "ECH", "FCH", "CRS", "ECS", "FCS",
    "FTS", "TTG", "ETG", "OOE", "FGS", "HFT", "MSP", "NTS", "ENT",
    "FHH", "FHC", "CHD", "ECD", "EHH", "AGS", "LGS", "NGS", "HLH",
    "HLA", "FLH", "FLA", "ELH", "ELA", "CHH", "CHA", "CFH", "CFA",
    "CEH", "CEA",
]

# 本系統實際使用的 5 大核心彩池（主客和、讓球主客和、亞洲讓球、入球大細、角球大細），大幅減少傳輸與查詢延遲
CORE_ODDS_TYPES = ["HAD", "HHA", "HDC", "EDC", "HIL", "CHL"]

ACTIVE_CODES_USED = []
_MEM_CACHE = {"ts": 0.0, "data": [], "days_ahead": 0}


def _parse_condition_line(cond: str) -> float:
    return parse_handicap_line(cond)


def _post_gql(
    odds_types: list,
    start_idx=1,
    end_idx=60,
    match_ids=None,
    start_date: str = None,
    end_date: str = None,
    timeout: int = 12,
) -> dict:
    variables = {
        "fbOddsTypes": odds_types,
        "fbOddsTypesM": odds_types,
        "featuredMatchesOnly": False,
        "startDate": start_date,
        "endDate": end_date,
        "tournIds": None,
        "matchIds": match_ids,
        "startIndex": start_idx,
        "endIndex": end_idx,
        "frontEndIds": None,
        "earlySettlementOnly": False,
        "showAllMatch": False,
        "inplayOnly": False,
    }
    payload = {
        "operationName": "matchList",
        "variables": variables,
        "query": EXACT_MATCH_ODDS_QUERY,
    }
    resp = http_post_json(HKJC_POST_URL, payload=payload, headers=HKJC_HEADERS, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")
    data = resp.json()
    if "errors" in data:
        raise RuntimeError(data["errors"][0].get("message", "GraphQL Error"))
    return data


def _parse_matches_payload(raw_matches: list) -> list:
    parsed_list = []
    for m in raw_matches:
        mid = m.get("frontEndId") or m.get("id")
        h_obj = m.get("homeTeam") or {}
        a_obj = m.get("awayTeam") or {}
        t_obj = m.get("tournament") or {}

        flat_odds = {}
        pools_detail = {}

        for pool in m.get("foPools") or []:
            p_status = str(pool.get("status", "")).upper()
            if p_status in ("CLOSED", "SUSPENDED", "VOID", "REFUND"):
                continue

            otype = str(pool.get("oddsType", "")).upper()
            lines = pool.get("lines") or []
            if not lines:
                continue

            main_line = next((ln for ln in lines if ln.get("main")), lines[0])
            cond_raw = main_line.get("condition", "")
            cond_val = _parse_condition_line(cond_raw)

            combos_map = {}
            for c in main_line.get("combinations") or []:
                c_status = str(c.get("status", "")).upper()
                if c_status in ("CLOSED", "SUSPENDED", "VOID"):
                    continue

                c_str = str(c.get("str") or "").upper().strip()
                if not c_str and c.get("selections"):
                    c_str = str(c["selections"][0].get("str") or "").upper().strip()

                try:
                    odd_val = float(c.get("currentOdds") or 0)
                except Exception:
                    odd_val = 0.0

                if odd_val > 1.0 and c_str:
                    combos_map[c_str] = odd_val

            if not combos_map:
                continue

            pools_detail[otype] = {"condition": cond_raw, "line": cond_val, "odds": combos_map}

            if otype == "HAD":
                for k in ("H", "1", "HOME"):
                    if k in combos_map:
                        flat_odds["home_odd"] = combos_map[k]
                for k in ("D", "X", "DRAW"):
                    if k in combos_map:
                        flat_odds["draw_odd"] = combos_map[k]
                for k in ("A", "2", "AWAY"):
                    if k in combos_map:
                        flat_odds["away_odd"] = combos_map[k]

            elif otype == "HHA":
                flat_odds["hhad_line"] = int(round(cond_val))
                for k in ("H", "1", "HOME"):
                    if k in combos_map:
                        flat_odds["hh_odd"] = combos_map[k]
                for k in ("D", "X", "DRAW"):
                    if k in combos_map:
                        flat_odds["hd_odd"] = combos_map[k]
                for k in ("A", "2", "AWAY"):
                    if k in combos_map:
                        flat_odds["ha_odd"] = combos_map[k]

            elif otype in ("HDC", "EDC") and "asian_line" not in flat_odds:
                flat_odds["asian_line"] = cond_val
                for k in ("H", "1", "HOME"):
                    if k in combos_map:
                        flat_odds["h_ah_odd"] = combos_map[k]
                for k in ("A", "2", "AWAY"):
                    if k in combos_map:
                        flat_odds["a_ah_odd"] = combos_map[k]

            elif otype == "HIL":
                flat_odds["goal_line"] = cond_val
                for k in ("H", "O", "HIGH", "OVER"):
                    if k in combos_map:
                        flat_odds["over_g_odd"] = combos_map[k]
                for k in ("L", "U", "LOW", "UNDER"):
                    if k in combos_map:
                        flat_odds["under_g_odd"] = combos_map[k]

            elif otype == "CHL":
                flat_odds["corner_line"] = cond_val
                for k in ("H", "O", "HIGH", "OVER"):
                    if k in combos_map:
                        flat_odds["over_c_odd"] = combos_map[k]
                for k in ("L", "U", "LOW", "UNDER"):
                    if k in combos_map:
                        flat_odds["under_c_odd"] = combos_map[k]

        home_en = h_obj.get("name_en", "")
        away_en = a_obj.get("name_en", "")
        raw_ko = m.get("kickOffTime") or ""
        hk_dt = iso_to_hk_datetime(raw_ko)
        kickoff_hk = hk_dt.strftime("%Y-%m-%d %H:%M") if hk_dt else ""
        match_date_hk = hk_dt.strftime("%d/%m/%Y") if hk_dt else ""
        parsed_list.append({
            "internal_id": str(m.get("id") or ""),
            "hkjc_id": mid,
            "match_date": m.get("matchDate"),
            "kickoff": raw_ko,
            "kickoff_hk": kickoff_hk,
            "match_date_hk": match_date_hk,
            "league_en": t_obj.get("name_en", ""),
            "league_ch": t_obj.get("name_ch", ""),
            "home_en": home_en,
            "away_en": away_en,
            "home_norm": normalize_team(home_en).lower() if home_en else "",
            "away_norm": normalize_team(away_en).lower() if away_en else "",
            "home_ch": h_obj.get("name_ch", ""),
            "away_ch": a_obj.get("name_ch", ""),
            "flat_odds": flat_odds,
            "pools": pools_detail,
        })
    return parsed_list


def fetch_hkjc_live_matches(max_matches: int = 240, days_ahead: int = 3, force_refresh: bool = False) -> list:
    """
    高速直連 HKJC GraphQL 接口：
    1. 單次查詢取得未來全量開售賽事清單（HAD 索引，約 0.7 秒），立即依 days_ahead 過濾日期。
    2. 僅請求本系統實際使用的 5 大核心彩池（HAD/HHA/HDC/EDC/HIL/CHL），1~2 次請求即取回完整賠率，
       相較舊版 47 彩池 12 次分頁快 15 倍以上（約 1.5~2.2 秒完成）。
    """
    global ACTIVE_CODES_USED
    now = time.time()
    if (
        not force_refresh
        and _MEM_CACHE["data"]
        and (now - _MEM_CACHE["ts"] < 300)
        and _MEM_CACHE.get("days_ahead", 0) >= (days_ahead or 0)
    ):
        return _MEM_CACHE["data"]

    # Step 1: 單次拉取全量開售賽事索引（HKJC 允許 HAD 搭配大範圍 startIndex/endIndex）
    had_res = _post_gql(["HAD"], start_idx=1, end_idx=max_matches, match_ids=None, timeout=8)
    base_matches = had_res.get("data", {}).get("matches") or []
    if not base_matches:
        return []

    # 先按目標天數過濾再查全彩池，避免拉取過遠期賽事造成無謂延遲
    target_matches = base_matches
    if days_ahead and days_ahead > 0:
        cutoff = (now_hk() + timedelta(days=days_ahead + 1)).strftime("%Y-%m-%d")
        filtered_base = [
            m for m in base_matches
            if not str(m.get("matchDate") or "")[:10] or str(m.get("matchDate") or "")[:10] <= cutoff
        ]
        if filtered_base:
            target_matches = filtered_base

    all_ids = [str(m["id"]) for m in target_matches if m.get("id")]
    raw_matches = []

    # Step 2: 一次（或大批量）拉取 5 大核心彩池，失敗時自動降級至小批次（含連續失敗熔斷防卡死），最終保底回傳 HAD
    if all_ids:
        try:
            if len(all_ids) <= 180:
                full_res = _post_gql(
                    CORE_ODDS_TYPES, start_idx=None, end_idx=None, match_ids=all_ids, timeout=10
                )
                raw_matches = full_res.get("data", {}).get("matches") or []
            else:
                for i in range(0, len(all_ids), 100):
                    res = _post_gql(
                        CORE_ODDS_TYPES, start_idx=None, end_idx=None, match_ids=all_ids[i : i + 100], timeout=10
                    )
                    raw_matches.extend(res.get("data", {}).get("matches") or [])
        except Exception:
            raw_matches = []
            consec_fails = 0
            for i in range(0, len(all_ids), 45):
                try:
                    res = _post_gql(
                        CORE_ODDS_TYPES, start_idx=None, end_idx=None, match_ids=all_ids[i : i + 45], timeout=8
                    )
                    raw_matches.extend(res.get("data", {}).get("matches") or [])
                    consec_fails = 0
                except Exception:
                    consec_fails += 1
                    if consec_fails >= 2:
                        break

    if not raw_matches:
        raw_matches = target_matches

    parsed_list = _parse_matches_payload(raw_matches)

    found_pools = set()
    for item in parsed_list:
        for p in ("HAD", "HHA", "HDC", "HIL", "CHL"):
            if p in item["pools"]:
                found_pools.add(p)
    ACTIVE_CODES_USED = [p for p in ("HAD", "HHA", "HDC", "HIL", "CHL") if p in found_pools]

    if parsed_list:
        _MEM_CACHE["ts"] = time.time()
        _MEM_CACHE["data"] = parsed_list
        _MEM_CACHE["days_ahead"] = days_ahead or 0
    return parsed_list


def find_hkjc_match_odds(home_team: str, away_team: str, hkjc_matches: list = None) -> dict:
    """根據主客隊名稱自動模糊匹配馬會即時賠率字典（優先 O(1) 標準化精確比對，未中再退回模糊相似度）。"""
    if hkjc_matches is None:
        hkjc_matches = fetch_hkjc_live_matches()
    if not hkjc_matches:
        return {}

    norm_h = normalize_team(home_team).lower()
    norm_a = normalize_team(away_team).lower()

    # Fast path: 精確標準化隊名命中（避免數千次 SequenceMatcher 運算）
    best_item = None
    for item in hkjc_matches:
        ih = item.get("home_norm")
        ia = item.get("away_norm")
        if ih is None:
            ih = normalize_team(item.get("home_en", "")).lower()
            ia = normalize_team(item.get("away_en", "")).lower()
        if ih == norm_h and ia == norm_a:
            best_item = item
            break

    if best_item is None:
        best_score = 0.0
        for item in hkjc_matches:
            sh = team_similarity(home_team, item.get("home_en", ""))
            if sh < 0.74:
                continue
            sa = team_similarity(away_team, item.get("away_en", ""))
            if sa < 0.74:
                continue
            score = 0.5 * (sh + sa)
            if score > best_score:
                best_score = score
                best_item = item

    if best_item:
        res = dict(best_item["flat_odds"])
        res["hkjc_id"] = best_item["hkjc_id"]
        res["hkjc_label"] = f"{best_item['home_ch']} vs {best_item['away_ch']} ({best_item['hkjc_id']})"
        if best_item.get("kickoff_hk"):
            res["kickoff_hk"] = best_item["kickoff_hk"]
        if best_item.get("match_date_hk"):
            res["match_date_hk"] = best_item["match_date_hk"]
        return res
    return {}
