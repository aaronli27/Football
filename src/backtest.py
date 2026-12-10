import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

try:
    from config import DATA_DIR, DB_PATH, FEATURES_PATH, LEAGUE_CALIBRATION
    from model import DEFAULT_MAX_GOALS, PoissonMatchPredictor
    from pricing import (
        evaluate_asian_handicap,
        evaluate_over_under,
        remove_vig_three_way,
        remove_vig_two_way,
        settle_quarter_line_return,
    )
except ImportError:
    from src.config import DATA_DIR, DB_PATH, FEATURES_PATH, LEAGUE_CALIBRATION
    from src.model import DEFAULT_MAX_GOALS, PoissonMatchPredictor
    from src.pricing import (
        evaluate_asian_handicap,
        evaluate_over_under,
        remove_vig_three_way,
        remove_vig_two_way,
        settle_quarter_line_return,
    )

LEARNED_WEIGHTS_PATH = DATA_DIR / "league_blend_weights.json"


def remove_vig_1x2(h_odd, d_odd, a_odd):
    return remove_vig_three_way(h_odd, d_odd, a_odd)


def compute_brier_and_logloss(probs_list: list, outcomes_list: list) -> tuple:
    probs = np.clip(np.array(probs_list), 1e-6, 1.0 - 1e-6)
    outcomes = np.array(outcomes_list)
    brier = float(np.mean(np.sum((probs - outcomes) ** 2, axis=1)))
    logloss = float(-np.mean(np.sum(outcomes * np.log(probs), axis=1)))
    return brier, logloss


def optimize_blend_weight_logloss(model_probs: np.ndarray, market_probs: np.ndarray, outcomes: np.ndarray) -> float:
    """透過最小化樣本外交叉熵 (LogLoss) 自動求得最適模型融合權重 w* ∈ [0.05, 0.45]。"""
    if len(outcomes) < 30:
        return 0.20

    def obj(w: float) -> float:
        p = np.clip((1.0 - w) * market_probs + w * model_probs, 1e-6, 1.0 - 1e-6)
        if p.ndim == 2:
            p = p / p.sum(axis=1, keepdims=True)
            return float(-np.mean(np.sum(outcomes * np.log(p), axis=1)))
        return float(-np.mean(outcomes * np.log(p) + (1.0 - outcomes) * np.log(1.0 - p)))

    res = minimize_scalar(obj, bounds=(0.05, 0.45), method="bounded")
    return round(float(res.x), 3)


def eval_ah_bet(
    matrix: np.ndarray,
    line: float,
    home_odd: float,
    away_odd: float,
    side: str,
    hg: int,
    ag: int,
    mod_w: float = 0.28,
) -> tuple:
    res = evaluate_asian_handicap(matrix, line, home_odd, away_odd, side=side, mod_w=mod_w)
    target_odd = home_odd if side == "home" else away_odd
    actual_diff = (hg - ag + line) if side == "home" else (ag - hg - line)
    profit = settle_quarter_line_return(actual_diff, target_odd)
    return float(res["ev"]), float(profit)


def eval_ou_bet_calibrated(
    matrix: np.ndarray,
    line: float,
    over_odd: float,
    under_odd: float,
    side: str,
    hg: int,
    ag: int,
    ou_mod_w: float = 0.28,
) -> tuple:
    res = evaluate_over_under(matrix, line, over_odd, under_odd, side=side, mod_w=ou_mod_w)
    target_odd = over_odd if side == "over" else under_odd
    actual_tot = hg + ag
    actual_diff = (actual_tot - line) if side == "over" else (line - actual_tot)
    profit = settle_quarter_line_return(actual_diff, target_odd)
    return float(res["ev"]), float(profit)


def run_pro_backtest(
    league: str = "ENG-Premier League",
    warmup_matches: int = 45,
    half_life_days: float = 45.0,
    lookback_days: int = 365,
    db_path: Path = None,
):
    """
    無前視偏差、時間衰減對齊線上 Dixon-Coles 的專業滾動回測引擎：
    - 嚴格僅使用開賽前歷史數據、45 天半衰期指數衰減、紅牌異常場降權 (0.65x)、休賽季 Elo 回歸均值。
    - 額外自動最佳化各聯賽的 1X2 與 O/U 最適融合權重 w*（最小化 LogLoss）。
    - 匯出三分類 (H/D/A) 與大小球 (O/U 2.5) 完整無洩漏賽前特徵供第二層殘差模型使用。
    """
    target_db = Path(db_path) if db_path is not None else DB_PATH
    cal_cfg = LEAGUE_CALIBRATION.get(
        league, {"mod_w_1x2": 0.25, "nb_w": 0.15, "away_damp": 0.98, "ou_mod_w": 0.28}
    )
    mod_w = cal_cfg["mod_w_1x2"]
    nb_w = cal_cfg["nb_w"]
    away_damp = cal_cfg["away_damp"]
    ou_mod_w = cal_cfg["ou_mod_w"]
    xi = np.log(2) / half_life_days

    conn = sqlite3.connect(target_db)
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(odds_history)")
    odds_cols = {r[1] for r in cur.fetchall()}
    open_d_sel = "o.open_draw_odd" if "open_draw_odd" in odds_cols else "NULL AS open_draw_odd"

    cur.execute("PRAGMA table_info(match_stats)")
    stat_cols = {r[1] for r in cur.fetchall()}
    h_xg_sel = "COALESCE(s.home_npxg, s.home_xg) AS home_xg" if "home_npxg" in stat_cols else "s.home_xg"
    a_xg_sel = "COALESCE(s.away_npxg, s.away_xg) AS away_xg" if "away_npxg" in stat_cols else "s.away_xg"
    rc_sel = (
        "s.home_red_cards, s.away_red_cards"
        if ("home_red_cards" in stat_cols and "away_red_cards" in stat_cols)
        else "NULL AS home_red_cards, NULL AS away_red_cards"
    )

    query = f"""
    WITH best_odds AS (
        SELECT *,
               ROW_NUMBER() OVER (
                   PARTITION BY match_id
                   ORDER BY CASE WHEN bookmaker = 'BetfairEx' THEN 0 ELSE 1 END, id DESC
               ) AS rn
        FROM odds_history
    )
    SELECT m.match_id, m.date, m.home_team, m.away_team, m.home_goals, m.away_goals,
           {h_xg_sel}, {a_xg_sel}, s.home_shots, s.away_shots, s.home_sot, s.away_sot, {rc_sel},
           o.home_odd, o.draw_odd, o.away_odd, o.open_home_odd, {open_d_sel}, o.open_away_odd,
           o.asian_line, o.home_ah_odd, o.away_ah_odd, o.ou_line, o.over_odd, o.under_odd
    FROM matches m
    LEFT JOIN match_stats s ON m.match_id = s.match_id
    INNER JOIN best_odds o ON m.match_id = o.match_id AND o.rn = 1
    WHERE m.league = ? AND m.status = 'finished'
    """
    df = pd.read_sql_query(query, conn, params=(league,))
    conn.close()

    if len(df) <= warmup_matches + 10:
        print(f"[跳過] {league} 已完賽樣本不足 ({len(df)} 場)")
        return pd.DataFrame(), [], {}

    df["dt"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)

    df["eff_home"] = np.where(df["home_xg"].notna(), 0.4 * df["home_goals"] + 0.6 * df["home_xg"], df["home_goals"])
    df["eff_away"] = np.where(df["away_xg"].notna(), 0.4 * df["away_goals"] + 0.6 * df["away_xg"], df["away_goals"])
    df["rc_mult"] = np.where(
        (df["home_red_cards"].fillna(0) > 0) | (df["away_red_cards"].fillna(0) > 0), 0.65, 1.0
    )

    elos = {t: 1500.0 for t in set(df["home_team"]).union(set(df["away_team"]))}
    last_played = {}
    team_ewma_sot = {}
    team_ewma_shots = {}

    raw_mod_1x2, model_probs_1x2, market_probs_1x2, actual_outcomes_1x2 = [], [], [], []
    ou_mod_list, ou_mkt_list, ou_actual_list = [], [], []
    bets_1x2, bets_ah, bets_ou = [], [], []
    feature_rows = []
    prior = 3.5

    dts_ns = df["dt"].values.astype("datetime64[D]").astype(np.int64)
    eff_h_arr = df["eff_home"].values.astype(float)
    eff_a_arr = df["eff_away"].values.astype(float)
    rc_mult_arr = df["rc_mult"].values.astype(float)
    home_arr = df["home_team"].values
    away_arr = df["away_team"].values
    match_ids = df["match_id"].values
    hg_arr = df["home_goals"].astype(int).values
    ag_arr = df["away_goals"].astype(int).values
    h_odd_arr = df["home_odd"].values.astype(float)
    d_odd_arr = df["draw_odd"].values.astype(float)
    a_odd_arr = df["away_odd"].values.astype(float)
    oh_arr = df["open_home_odd"].values.astype(float)
    od_arr = df["open_draw_odd"].values.astype(float)
    oa_arr = df["open_away_odd"].values.astype(float)
    ah_line_arr = df["asian_line"].values.astype(float)
    h_ah_arr = df["home_ah_odd"].values.astype(float)
    a_ah_arr = df["away_ah_odd"].values.astype(float)
    ou_line_arr = df["ou_line"].values.astype(float)
    over_arr = df["over_odd"].values.astype(float)
    under_arr = df["under_odd"].values.astype(float)
    hs_arr = df["home_shots"].values.astype(float)
    as_arr = df["away_shots"].values.astype(float)
    hst_arr = df["home_sot"].values.astype(float)
    ast_arr = df["away_sot"].values.astype(float)
    dt_str_arr = df["dt"].dt.strftime("%Y-%m-%d").values

    win_start = 0
    for idx in range(len(df)):
        h, a = home_arr[idx], away_arr[idx]
        cur_day = int(dts_ns[idx])
        hg, ag = int(hg_arr[idx]), int(ag_arr[idx])

        for team in (h, a):
            if team in last_played and (cur_day - last_played[team]) > 35:
                elos[team] = 0.75 * elos[team] + 0.25 * 1500.0

        h_rest = min(21, max(2, cur_day - last_played[h])) if h in last_played else 7
        a_rest = min(21, max(2, cur_day - last_played[a])) if a in last_played else 7
        rest_diff = h_rest - a_rest

        h_sot_r = team_ewma_sot.get(h, 0.0) / team_ewma_shots[h] if team_ewma_shots.get(h, 0.0) > 1.0 else 0.33
        a_sot_r = team_ewma_sot.get(a, 0.0) / team_ewma_shots[a] if team_ewma_shots.get(a, 0.0) > 1.0 else 0.33
        pre_sot_diff = round(h_sot_r - a_sot_r, 4)

        while win_start < idx and (cur_day - int(dts_ns[win_start])) > lookback_days:
            win_start += 1

        if idx >= warmup_matches:
            s_idx = win_start if (idx - win_start) >= 20 else max(0, idx - 80)
            days_ago = np.maximum(0, cur_day - dts_ns[s_idx:idx])
            w = np.exp(-xi * days_ago) * rc_mult_arr[s_idx:idx]
            w_sum = max(1e-6, float(w.sum()))

            eh_slice = eff_h_arr[s_idx:idx]
            ea_slice = eff_a_arr[s_idx:idx]
            avg_h = float(np.dot(eh_slice, w) / w_sum)
            avg_a = float(np.dot(ea_slice, w) / w_sum)

            h_mask = home_arr[s_idx:idx] == h
            a_mask = away_arr[s_idx:idx] == a
            hw = w[h_mask]
            aw = w[a_mask]
            hw_sum = float(hw.sum())
            aw_sum = float(aw.sum())

            elo_mult_h = 1.0 + (elos[h] - 1500.0) / 1400.0
            elo_mult_a = 1.0 + (elos[a] - 1500.0) / 1400.0

            h_att = (float(np.dot(eh_slice[h_mask], hw)) + prior * avg_h * elo_mult_h) / ((hw_sum + prior) * avg_h)
            a_def = (float(np.dot(eh_slice[a_mask], aw)) + prior * avg_h / elo_mult_a) / ((aw_sum + prior) * avg_h)
            a_att = (float(np.dot(ea_slice[a_mask], aw)) + prior * avg_a * elo_mult_a) / ((aw_sum + prior) * avg_a)
            h_def = (float(np.dot(ea_slice[h_mask], hw)) + prior * avg_a / elo_mult_h) / ((hw_sum + prior) * avg_a)

            rest_factor_h = 0.94 if h_rest <= 3 else 1.0
            rest_factor_a = 0.94 if a_rest <= 3 else 1.0

            lam_h = max(0.25, h_att * a_def * avg_h * rest_factor_h)
            lam_a = max(0.20, a_att * h_def * avg_a * rest_factor_a * away_damp)

            mat = PoissonMatchPredictor.build_blended_matrix(
                lam_h, lam_a, rho=-0.08, nb_weight=nb_w, max_goals=DEFAULT_MAX_GOALS
            )

            p_h_mod = float(np.sum(np.tril(mat, -1)))
            p_d_mod = float(np.trace(mat))
            p_a_mod = float(np.sum(np.triu(mat, 1)))
            p_o25_mod = PoissonMatchPredictor.calc_total_over_prob(mat, 2.5)

            oh_v, od_v, oa_v = oh_arr[idx], od_arr[idx], oa_arr[idx]
            ch_v, cd_v, ca_v = h_odd_arr[idx], d_odd_arr[idx], a_odd_arr[idx]
            has_full_open = (
                np.isfinite(oh_v) and np.isfinite(od_v) and np.isfinite(oa_v)
                and oh_v > 1.0 and od_v > 1.0 and oa_v > 1.0
            )
            if has_full_open:
                eval_h_odd, eval_d_odd, eval_a_odd = float(oh_v), float(od_v), float(oa_v)
            else:
                eval_h_odd, eval_d_odd, eval_a_odd = float(ch_v), float(cd_v), float(ca_v)

            mkt_h, mkt_d, mkt_a = remove_vig_three_way(eval_h_odd, eval_d_odd, eval_a_odd)
            p_h = (1.0 - mod_w) * mkt_h + mod_w * p_h_mod
            p_d = (1.0 - mod_w) * mkt_d + mod_w * p_d_mod
            p_a = (1.0 - mod_w) * mkt_a + mod_w * p_a_mod

            raw_mod_1x2.append([p_h_mod, p_d_mod, p_a_mod])
            model_probs_1x2.append([p_h, p_d, p_a])
            market_probs_1x2.append([mkt_h, mkt_d, mkt_a])
            y_h_bin = 1.0 if hg > ag else 0.0
            y_d_bin = 1.0 if hg == ag else 0.0
            y_a_bin = 1.0 if hg < ag else 0.0
            actual_outcomes_1x2.append([y_h_bin, y_d_bin, y_a_bin])

            o_raw, u_raw = over_arr[idx], under_arr[idx]
            has_ou = np.isfinite(o_raw) and np.isfinite(u_raw) and o_raw > 1.0 and u_raw > 1.0
            mkt_o25 = remove_vig_two_way(float(o_raw), float(u_raw))[0] if has_ou else 0.50
            if has_ou and (not np.isfinite(ou_line_arr[idx]) or np.isclose(ou_line_arr[idx], 2.5)):
                ou_mod_list.append(p_o25_mod)
                ou_mkt_list.append(mkt_o25)
                ou_actual_list.append(1.0 if (hg + ag) > 2.5 else 0.0)

            vig = (1.0 / eval_h_odd + 1.0 / eval_d_odd + 1.0 / eval_a_odd) - 1.0
            ah_l_raw, h_ah_raw, a_ah_raw = ah_line_arr[idx], h_ah_arr[idx], a_ah_arr[idx]
            ah_line_val = float(ah_l_raw) if np.isfinite(ah_l_raw) else 0.0
            h_ah_val = float(h_ah_raw) if np.isfinite(h_ah_raw) else 1.90
            a_ah_val = float(a_ah_raw) if np.isfinite(a_ah_raw) else 1.90
            ah_imp = -ah_line_val + (0.5 / max(1.01, h_ah_val) - 0.5 / max(1.01, a_ah_val))
            eu_imp = (1.0 / eval_h_odd) - (1.0 / eval_a_odd)

            feature_rows.append({
                "match_id": match_ids[idx],
                "match_date": dt_str_arr[idx],
                "league": league,
                "elo_diff": round(elos[h] - elos[a], 1),
                "xg_lam_diff": round(lam_h - lam_a, 3),
                "xg_lam_sum": round(lam_h + lam_a, 3),
                "sot_efficiency_diff": pre_sot_diff,
                "rest_days_diff": rest_diff,
                "market_overround": round(vig, 4),
                "ah_line": ah_line_val,
                "ah_eu_divergence": round(ah_imp - (eu_imp * 1.5), 4),
                "dc_prob_home": round(p_h_mod, 4),
                "dc_prob_draw": round(p_d_mod, 4),
                "dc_prob_away": round(p_a_mod, 4),
                "dc_prob_over25": round(p_o25_mod, 4),
                "mkt_prob_home": round(mkt_h, 4),
                "mkt_prob_draw": round(mkt_d, 4),
                "mkt_prob_away": round(mkt_a, 4),
                "mkt_prob_over25": round(mkt_o25, 4),
                "has_ou25_odds": 1 if has_ou else 0,
                "residual_home": y_h_bin - p_h_mod,
                "residual_draw": y_d_bin - p_d_mod,
                "residual_away": y_a_bin - p_a_mod,
                "residual_over25": (1.0 if (hg + ag) > 2.5 else 0.0) - p_o25_mod,
            })

            clv_h = (eval_h_odd / float(ch_v)) - 1.0 if has_full_open else 0.0
            clv_d = (eval_d_odd / float(cd_v)) - 1.0 if has_full_open else 0.0
            clv_a = (eval_a_odd / float(ca_v)) - 1.0 if has_full_open else 0.0

            candidates_1x2 = [
                ("主勝", p_h, eval_h_odd, clv_h, hg > ag),
                ("和局", p_d, eval_d_odd, clv_d, hg == ag),
                ("客勝", p_a, eval_a_odd, clv_a, hg < ag),
            ]
            best_1x2, best_ev_1x2 = None, 0.015
            for name, prob, bet_odd, clv_val, won in candidates_1x2:
                if not (1.55 <= bet_odd <= 3.20):
                    continue
                ev = prob * bet_odd - 1.0
                if 0.015 < ev <= 0.14 and ev > best_ev_1x2:
                    best_ev_1x2 = ev
                    best_1x2 = (name, bet_odd, ev, clv_val, won)

            if best_1x2:
                name, bet_odd, ev, clv_val, won = best_1x2
                bets_1x2.append({
                    "pick": name, "odd": bet_odd, "ev": ev, "clv": clv_val,
                    "won": won, "profit": (bet_odd - 1.0) if won else -1.0,
                })

            if np.isfinite(ah_l_raw) and np.isfinite(h_ah_raw) and np.isfinite(a_ah_raw):
                ah_l = float(ah_l_raw)
                h_ah_o, a_ah_o = float(h_ah_raw), float(a_ah_raw)
                if 1.65 <= h_ah_o <= 2.25 and 1.65 <= a_ah_o <= 2.25:
                    ev_h_ah, prof_h_ah = eval_ah_bet(mat, ah_l, h_ah_o, a_ah_o, "home", hg, ag, mod_w=mod_w)
                    ev_a_ah, prof_a_ah = eval_ah_bet(mat, ah_l, h_ah_o, a_ah_o, "away", hg, ag, mod_w=mod_w)
                    if 0.02 < ev_h_ah <= 0.15 and ev_h_ah >= ev_a_ah:
                        bets_ah.append({"pick": f"主({ah_l:+g})", "ev": ev_h_ah, "won": prof_h_ah > 0, "profit": prof_h_ah})
                    elif 0.02 < ev_a_ah <= 0.15 and ev_a_ah > ev_h_ah:
                        bets_ah.append({"pick": f"客({-ah_l:+g})", "ev": ev_a_ah, "won": prof_a_ah > 0, "profit": prof_a_ah})

            if has_ou:
                o_odd, u_odd = float(o_raw), float(u_raw)
                ou_l = float(ou_line_arr[idx]) if np.isfinite(ou_line_arr[idx]) else 2.5
                ou_vig = (1.0 / o_odd + 1.0 / u_odd) - 1.0
                min_ou_ev = 0.020 if not np.isclose(ou_l, 2.5) else 0.028

                if 1.70 <= o_odd <= 2.20 and 1.70 <= u_odd <= 2.20 and ou_vig <= 0.065:
                    ev_o, prof_o = eval_ou_bet_calibrated(mat, ou_l, o_odd, u_odd, "over", hg, ag, ou_mod_w=ou_mod_w)
                    ev_u, prof_u = eval_ou_bet_calibrated(mat, ou_l, o_odd, u_odd, "under", hg, ag, ou_mod_w=ou_mod_w)
                    if min_ou_ev < ev_o <= 0.12 and ev_o >= ev_u:
                        bets_ou.append({"pick": f"大{ou_l:g}", "ev": ev_o, "won": prof_o > 0, "profit": prof_o})
                    elif min_ou_ev < ev_u <= 0.12 and ev_u > ev_o:
                        bets_ou.append({"pick": f"細{ou_l:g}", "ev": ev_u, "won": prof_u > 0, "profit": prof_u})

        dr = (elos[h] + 65.0) - elos[a]
        exp_h = 1.0 / (1.0 + 10.0 ** (-dr / 400.0))
        act_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        g_diff = abs(hg - ag)
        g_mult = 1.0 if g_diff <= 1 else (1.5 if g_diff == 2 else (1.75 + (g_diff - 3) / 8.0))
        delta = 24.0 * g_mult * (act_h - exp_h)
        elos[h] += delta
        elos[a] -= delta
        last_played[h] = cur_day
        last_played[a] = cur_day

        decay = 0.88
        if np.isfinite(hs_arr[idx]) and np.isfinite(hst_arr[idx]):
            team_ewma_sot[h] = team_ewma_sot.get(h, 0.0) * decay + float(hst_arr[idx])
            team_ewma_shots[h] = team_ewma_shots.get(h, 0.0) * decay + float(hs_arr[idx])
        if np.isfinite(as_arr[idx]) and np.isfinite(ast_arr[idx]):
            team_ewma_sot[a] = team_ewma_sot.get(a, 0.0) * decay + float(ast_arr[idx])
            team_ewma_shots[a] = team_ewma_shots.get(a, 0.0) * decay + float(as_arr[idx])

    brier_mod, ll_mod = compute_brier_and_logloss(model_probs_1x2, actual_outcomes_1x2)
    brier_mkt, ll_mkt = compute_brier_and_logloss(market_probs_1x2, actual_outcomes_1x2)

    opt_w_1x2 = optimize_blend_weight_logloss(
        np.array(raw_mod_1x2), np.array(market_probs_1x2), np.array(actual_outcomes_1x2)
    )
    opt_w_ou = (
        optimize_blend_weight_logloss(np.array(ou_mod_list), np.array(ou_mkt_list), np.array(ou_actual_list))
        if len(ou_actual_list) >= 30
        else ou_mod_w
    )
    learned = {"mod_w_1x2": opt_w_1x2, "ou_mod_w": opt_w_ou}

    print(f"\n{'='*72}")
    print(f"【無前視偏差分聯賽回測報告】聯賽：{league} (最適學習權重 1X2={opt_w_1x2:.2f} | O/U={opt_w_ou:.2f})")
    print(f"1X2 校準度：融合模型 Brier = {brier_mod:.4f} (LogLoss={ll_mod:.4f}) vs 市場基準 Brier = {brier_mkt:.4f} (LogLoss={ll_mkt:.4f})")

    def summarize_market(m_name: str, bet_list: list, show_clv: bool = False):
        if not bet_list:
            print(f"  ▸ {m_name:<16}：嚴格風控過濾後未觸發注單")
            return {"league": league, "market": m_name, "bets": 0, "hit_rate": 0.0, "profit": 0.0, "roi": 0.0, "clv": 0.0}
        bdf = pd.DataFrame(bet_list)
        roi = (bdf["profit"].sum() / len(bdf)) * 100
        hr = bdf["won"].mean() * 100
        clv_str = f" | 真實 CLV: {bdf['clv'].mean()*100:+.2f}%" if show_clv else ""
        print(f"  ▸ {m_name:<16}：{len(bdf):>3} 注 | 勝率: {hr:>5.1f}% | 淨盈虧: {bdf['profit'].sum():>+6.2f} 單位 | ROI: {roi:>+6.2f}%{clv_str}")
        return {
            "league": league,
            "market": m_name,
            "bets": len(bdf),
            "hit_rate": round(hr, 1),
            "profit": round(bdf["profit"].sum(), 2),
            "roi": round(roi, 2),
            "clv": round(bdf["clv"].mean() * 100, 2) if show_clv else 0.0,
        }

    s_1x2 = summarize_market("主客和 (1X2)", bets_1x2, show_clv=True)
    s_ah = summarize_market("亞洲讓球 (AH)", bets_ah, show_clv=False)
    s_ou = summarize_market("校準大小球 (O/U)", bets_ou, show_clv=False)
    print(f"{'='*72}")

    return pd.DataFrame(feature_rows), [s_1x2, s_ah, s_ou], learned


if __name__ == "__main__":
    all_features = []
    all_summaries = []
    learned_weights = {}
    for lg in LEAGUE_CALIBRATION.keys():
        feat_df, sums, lw = run_pro_backtest(league=lg, warmup_matches=45)
        if not feat_df.empty:
            all_features.append(feat_df)
        all_summaries.extend(sums)
        if lw:
            learned_weights[lg] = lw

    if learned_weights:
        with open(LEARNED_WEIGHTS_PATH, "w", encoding="utf-8") as f:
            json.dump(learned_weights, f, indent=2, ensure_ascii=False)
        print(f"各聯賽 LogLoss 最適融合權重已保存至：{LEARNED_WEIGHTS_PATH}")

    if all_features:
        combined_features = pd.concat(all_features, ignore_index=True)
        combined_features.to_csv(FEATURES_PATH, index=False)

        print("\n" + "=" * 72)
        print("【10 大聯賽 × 三大玩法：無前視偏差校準後細分市場總覽】")
        sum_df = pd.DataFrame(all_summaries)
        sum_df = sum_df[sum_df["bets"] > 0].sort_values("roi", ascending=False).reset_index(drop=True)
        print(sum_df.to_string(index=False))
        print("=" * 72)
        print(f"五維量化特徵矩陣已更新至 {FEATURES_PATH}（共 {len(combined_features)} 筆無洩漏樣本）。")
