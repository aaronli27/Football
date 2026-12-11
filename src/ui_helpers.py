import numpy as np
import pandas as pd

try:
    from config import PROFITABLE_MARKETS, format_hk_kickoff
    from hkjc_api import find_hkjc_match_odds
    from model import PoissonMatchPredictor
    from pricing import remove_vig_three_way, remove_vig_two_way
    from residual_ml import (
        get_learned_blend_weights,
        predict_3way_residual_adjustment,
        predict_over25_residual_adjustment,
    )
    from sharp_odds import compute_sharp_to_soft_1x2, compute_sharp_to_soft_two_way
    from team_utils import resolve_team_in_roster
except ImportError:
    from src.config import PROFITABLE_MARKETS, format_hk_kickoff
    from src.hkjc_api import find_hkjc_match_odds
    from src.model import PoissonMatchPredictor
    from src.pricing import remove_vig_three_way, remove_vig_two_way
    from src.residual_ml import (
        get_learned_blend_weights,
        predict_3way_residual_adjustment,
        predict_over25_residual_adjustment,
    )
    from src.sharp_odds import compute_sharp_to_soft_1x2, compute_sharp_to_soft_two_way
    from src.team_utils import resolve_team_in_roster


def format_kelly_advice(
    ev: float,
    odd: float,
    bankroll: float,
    league: str = "",
    market_type: str = "",
    strict_range: bool = True,
) -> tuple[str, float]:
    """回傳 (風控建議文字, 建議金額 HKD)，方便前端彙總同場相關曝險。"""
    if ev <= 0.015:
        return "跳過 (無正期望值)", 0.0
    if ev > 0.15:
        return "⚠ 分歧過大 (先查傷停/陣容)", 0.0
    if strict_range and not (1.50 <= odd <= 3.30):
        return "⚠ 賠率超出風控區間", 0.0

    q_k = min(0.03, (ev / max(0.01, odd - 1.0)) * 0.25)
    if league and market_type and (league, market_type) not in PROFITABLE_MARKETS:
        amt = round(bankroll * q_k * 0.4, 0)
        return f"⚡ 觀察級 (上限 ${amt:.0f})", amt
    amt = round(bankroll * q_k, 0)
    return f"★ 主力推薦買入 ${amt:.0f} ({q_k*100:.1f}%)", amt


def build_full_market_ev_table(
    pred: dict,
    matrix: np.ndarray,
    w_mod: float,
    bankroll: float,
    home_rest: int,
    away_rest: int,
    h_odd: float,
    d_odd: float,
    a_odd: float,
    hhad_line: int,
    hh_odd: float,
    hd_odd: float,
    ha_odd: float,
    asian_line: float,
    h_ah_odd: float,
    a_ah_odd: float,
    goal_line: float,
    over_g_odd: float,
    under_g_odd: float,
    corner_line: float,
    over_c_odd: float,
    under_c_odd: float,
    league: str = "",
    home_label: str = "",
    away_label: str = "",
    ou_mod_w: float = 0.28,
    sharp_odds: dict = None,
) -> tuple[pd.DataFrame, tuple[float, float, float], int, float]:
    """
    統一計算 HAD / HHAD / HDC / HiLo / Corners 五大玩法的融合勝率、EV 與凱利建議。
    支援：
      - 三分類 1X2 LightGBM 殘差修正 + O/U 2.5 殘差修正
      - Sharp-to-Soft 銳盤（Pinnacle / Betfair Exchange）打馬會雙引擎對照
    回傳 (results_df, (dh, dd, da), n_triggered_bets, total_recommended_stake)。
    """
    mkt_h, mkt_d, mkt_a = remove_vig_three_way(h_odd, d_odd, a_odd)
    mkt_og, _ = remove_vig_two_way(over_g_odd, under_g_odd)
    vig = (1.0 / h_odd + 1.0 / d_odd + 1.0 / a_odd) - 1.0
    ah_implied_adv = -asian_line + (0.5 / h_ah_odd - 0.5 / a_ah_odd)
    eu_implied_adv = (1.0 / h_odd) - (1.0 / a_odd)

    feat_dict = {
        "elo_diff": pred["home_elo"] - pred["away_elo"],
        "xg_lam_diff": pred["lambda_home"] - pred["lambda_away"],
        "xg_lam_sum": pred["lambda_home"] + pred["lambda_away"],
        "sot_efficiency_diff": pred["sot_efficiency_diff"],
        "dc_prob_home": pred["prob_home"],
        "dc_prob_draw": pred["prob_draw"],
        "dc_prob_away": pred["prob_away"],
        "dc_prob_over25": pred["prob_over_25"],
        "mkt_prob_home": mkt_h,
        "mkt_prob_draw": mkt_d,
        "mkt_prob_away": mkt_a,
        "mkt_prob_over25": mkt_og,
        "ah_line": asian_line,
        "ah_eu_divergence": ah_implied_adv - (eu_implied_adv * 1.5),
        "market_overround": vig,
        "rest_days_diff": home_rest - away_rest,
    }
    dh, dd, da = predict_3way_residual_adjustment(feat_dict)
    d_ou25 = predict_over25_residual_adjustment(feat_dict) if np.isclose(goal_line, 2.5) else 0.0

    adj_mod_h = float(np.clip(pred["prob_home"] + dh, 0.02, 0.95))
    adj_mod_d = float(np.clip(pred["prob_draw"] + dd, 0.02, 0.95))
    adj_mod_a = float(np.clip(pred["prob_away"] + da, 0.02, 0.95))
    norm_sum = adj_mod_h + adj_mod_d + adj_mod_a
    adj_mod_h, adj_mod_d, adj_mod_a = adj_mod_h / norm_sum, adj_mod_d / norm_sum, adj_mod_a / norm_sum

    # 若提供銳盤 (Pinnacle/Betfair)，1X2 基準改以銳盤去水為主（80%）+ 自研殘差模型確認（20%）
    sharp_1x2 = None
    if sharp_odds and sharp_odds.get("home_odd") and sharp_odds.get("draw_odd") and sharp_odds.get("away_odd"):
        sharp_1x2 = compute_sharp_to_soft_1x2(
            sharp_odds["home_odd"], sharp_odds["draw_odd"], sharp_odds["away_odd"],
            h_odd, d_odd, a_odd,
            model_probs=(adj_mod_h, adj_mod_d, adj_mod_a),
            model_confirm_weight=min(0.25, w_mod),
        )

    results = []
    triggered = 0
    total_rec_stake = 0.0

    def _append_row(mkt_name: str, option_label: str, prob_text: str, odd_val: float, ev_val: float, strict_range: bool, extra_tag: str = ""):
        nonlocal triggered, total_rec_stake
        advice, amt = format_kelly_advice(ev_val, odd_val, bankroll, league, mkt_name, strict_range=strict_range)
        if amt > 0:
            triggered += 1
            total_rec_stake += amt
        if extra_tag:
            advice = f"{advice} | {extra_tag}"
        results.append({
            "玩法類別": mkt_name,
            "選項": option_label,
            "校準勝率": prob_text,
            "HKJC 賠率": f"{odd_val:.2f}",
            "期望值 (EV)": f"{ev_val*100:+.1f}%",
            "風控建議": advice,
        })

    h_tag = f" ({home_label})" if home_label else ""
    a_tag = f" ({away_label})" if away_label else ""

    # 1. 主客和 (HAD)
    if sharp_1x2 is not None:
        bp = sharp_1x2["blended_probs"]
        se = sharp_1x2["sharp_edges"]
        for (label, p_val, odd, s_key) in [
            (f"主客和 - 主勝{h_tag}", bp[0], h_odd, "主勝"),
            ("主客和 - 和局", bp[1], d_odd, "和局"),
            (f"主客和 - 客勝{a_tag}", bp[2], a_odd, "客勝"),
        ]:
            ev = p_val * odd - 1.0
            _append_row("主客和 (HAD)", label, f"{p_val*100:.1f}%", odd, ev, strict_range=True, extra_tag=f"銳盤EV {se[s_key]*100:+.1f}%")
    else:
        for label, p_mod, p_mkt, odd in [
            (f"主客和 - 主勝{h_tag}", adj_mod_h, mkt_h, h_odd),
            ("主客和 - 和局", adj_mod_d, mkt_d, d_odd),
            (f"主客和 - 客勝{a_tag}", adj_mod_a, mkt_a, a_odd),
        ]:
            cal_p = (1.0 - w_mod) * p_mkt + w_mod * p_mod
            _append_row("主客和 (HAD)", label, f"{cal_p*100:.1f}%", odd, cal_p * odd - 1.0, strict_range=True)

    # 2. 讓球主客和 (HHAD)
    hhad_probs = PoissonMatchPredictor.evaluate_hhad_probs(matrix, hhad_line)
    mkt_hh, mkt_hd, mkt_ha = remove_vig_three_way(hh_odd, hd_odd, ha_odd)
    for label, key, p_mkt, odd in [
        (f"讓球[{hhad_line:+d}] 主勝", "讓球主勝", mkt_hh, hh_odd),
        (f"讓球[{hhad_line:+d}] 和", "讓球和", mkt_hd, hd_odd),
        (f"讓球[{hhad_line:+d}] 客勝", "讓球客勝", mkt_ha, ha_odd),
    ]:
        cal_p = (1.0 - w_mod) * p_mkt + w_mod * hhad_probs[key]
        _append_row("讓球主客和 (HHAD)", label, f"{cal_p*100:.1f}%", odd, cal_p * odd - 1.0, strict_range=True)

    # 3. 亞洲讓球 (HDC - 市場融合校準 + 完整四分之一盤)
    h_ah_res = PoissonMatchPredictor.evaluate_asian_handicap_ev(
        matrix, asian_line, h_ah_odd, "home", opp_odd=a_ah_odd, mod_w=w_mod
    )
    a_ah_res = PoissonMatchPredictor.evaluate_asian_handicap_ev(
        matrix, asian_line, a_ah_odd, "away", opp_odd=h_ah_odd, mod_w=w_mod
    )
    for label, res_obj, odd in [
        (f"亞洲讓球 主 ({asian_line:+g})", h_ah_res, h_ah_odd),
        (f"亞洲讓球 客 ({-asian_line:+g})", a_ah_res, a_ah_odd),
    ]:
        win_desc = f"有效 {res_obj['eff_win_prob']*100:.1f}%"
        if res_obj["p_push"] > 0.005:
            win_desc += f" (走盤 {res_obj['p_push']*100:.0f}%)"
        elif res_obj["p_win_half"] > 0.005:
            win_desc += f" (半贏 {res_obj['p_win_half']*100:.0f}%)"
        _append_row("亞洲讓球 (HDC)", label, win_desc, odd, res_obj["ev"], strict_range=False)

    # 4. 入球大細 (HiLo - 含 2.5 殘差修正 & 銳盤對照)
    sharp_ou = None
    if (
        sharp_odds
        and sharp_odds.get("over_g_odd")
        and sharp_odds.get("under_g_odd")
        and np.isclose(float(sharp_odds.get("goal_line", 2.5)), goal_line)
    ):
        adj_o25 = float(np.clip(pred["prob_over_25"] + d_ou25, 0.05, 0.95))
        sharp_ou = compute_sharp_to_soft_two_way(
            sharp_odds["over_g_odd"], sharp_odds["under_g_odd"],
            over_g_odd, under_g_odd,
            model_p1=adj_o25, model_confirm_weight=min(0.25, ou_mod_w),
        )

    if sharp_ou is not None and not np.isclose(goal_line % 1.0, 0.0) and not np.isclose((goal_line * 4) % 2, 1):
        bp_ou = sharp_ou["blended_probs"]
        se_ou = sharp_ou["sharp_edges"]
        _append_row("入球大細 (HiLo)", f"入球大 ({goal_line:g})", f"{bp_ou[0]*100:.1f}%", over_g_odd, bp_ou[0] * over_g_odd - 1.0, strict_range=False, extra_tag=f"銳盤EV {se_ou[0]*100:+.1f}%")
        _append_row("入球大細 (HiLo)", f"入球細 ({goal_line:g})", f"{bp_ou[1]*100:.1f}%", under_g_odd, bp_ou[1] * under_g_odd - 1.0, strict_range=False, extra_tag=f"銳盤EV {se_ou[1]*100:+.1f}%")
    else:
        over_res = PoissonMatchPredictor.evaluate_ou_ev(matrix, goal_line, over_g_odd, under_g_odd, "over", mod_w=ou_mod_w)
        under_res = PoissonMatchPredictor.evaluate_ou_ev(matrix, goal_line, over_g_odd, under_g_odd, "under", mod_w=ou_mod_w)
        if abs(d_ou25) > 0.001 and np.isclose(goal_line, 2.5):
            cal_o = float(np.clip(over_res["eff_win_prob"] + ou_mod_w * d_ou25, 0.05, 0.95))
            over_res = {**over_res, "eff_win_prob": cal_o, "ev": cal_o * over_g_odd - 1.0}
            under_res = {**under_res, "eff_win_prob": 1.0 - cal_o, "ev": (1.0 - cal_o) * under_g_odd - 1.0}
        for label, res_obj, odd in [
            (f"入球大 ({goal_line:g})", over_res, over_g_odd),
            (f"入球細 ({goal_line:g})", under_res, under_g_odd),
        ]:
            desc = f"{res_obj['eff_win_prob']*100:.1f}%"
            if res_obj["p_push"] > 0.005:
                desc += f" (走盤 {res_obj['p_push']*100:.0f}%)"
            _append_row("入球大細 (HiLo)", label, desc, odd, res_obj["ev"], strict_range=False)

    # 5. 角球大細 (Corners)
    p_over_c_mod = PoissonMatchPredictor.calc_corner_over_prob(pred["exp_total_corners"], corner_line)
    mkt_oc, _ = remove_vig_two_way(over_c_odd, under_c_odd)
    cal_oc = (1.0 - ou_mod_w) * mkt_oc + ou_mod_w * p_over_c_mod
    for label, p_val, odd in [
        (f"角球大 ({corner_line:g})", cal_oc, over_c_odd),
        (f"角球細 ({corner_line:g})", 1.0 - cal_oc, under_c_odd),
    ]:
        _append_row("角球大細 (Corners)", label, f"{p_val*100:.1f}%", odd, p_val * odd - 1.0, strict_range=False)

    return pd.DataFrame(results), (dh, dd, da), triggered, total_rec_stake


def scan_daily_hkjc_value_radar(
    upcoming_df: pd.DataFrame,
    ucl_model,
    hkjc_pool: list,
    bankroll: float = 10000.0,
    min_ev: float = 0.015,
    sharp_by_league: dict = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    每日 HKJC +EV 自動雷達：
    自動將待開賽賽程（模糊解析隊名確保 100% 覆蓋）× HKJC 即時賠率池 × 模型／銳盤引擎結合，
    回傳 (完整賽程預覽 DataFrame, 排序後的 +EV 機會清單 list[dict])。
    """
    schedule_rows = []
    radar_opportunities = []
    sharp_by_league = sharp_by_league or {}

    for _, r in upcoming_df.iterrows():
        lg, raw_h, raw_a, d_str = str(r["league"]), str(r["home_team"]), str(r["away_team"]), str(r["date"])
        raw_ko_hk = str(r.get("kickoff_hk", "") or "").strip() if hasattr(r, "get") else ""
        try:
            if lg == "UEFA-Champions-League":
                h = resolve_team_in_roster(raw_h, ucl_model.team_to_league.keys())
                a = resolve_team_in_roster(raw_a, ucl_model.team_to_league.keys())
                if not h or not a:
                    continue
                res = ucl_model.predict_ucl_match(h, a)
                w_mod, ou_w = 0.25, 0.25
            else:
                if lg not in ucl_model.league_models:
                    continue
                lg_mod = ucl_model.league_models[lg]
                roster = lg_mod.list_teams()
                h = resolve_team_in_roster(raw_h, roster)
                a = resolve_team_in_roster(raw_a, roster)
                if not h or not a:
                    continue
                res = lg_mod.predict_match(h, a)
                w_mod, ou_w = get_learned_blend_weights(lg)
        except Exception:
            continue

        hkjc = find_hkjc_match_odds(h, a, hkjc_pool) if hkjc_pool else {}
        sharp_map = sharp_by_league.get(lg, {})
        sharp_odds = sharp_map.get(f"{h} vs {a}")

        eff_ko_hk = str((hkjc.get("kickoff_hk") if hkjc else "") or raw_ko_hk).strip()
        eff_date_hk = str((hkjc.get("match_date_hk") if hkjc else "") or d_str).strip()
        ko_display = format_hk_kickoff(eff_ko_hk, fallback_date=eff_date_hk)

        schedule_rows.append({
            "開賽時間 (HKT)": ko_display,
            "聯賽/盃賽": lg,
            "主隊": h,
            "客隊": a,
            "HKJC 開售": "✅" if hkjc else "-",
            "預期入球 (npxG)": f"{res['lambda_home']} - {res['lambda_away']}",
            "預期角球": f"{res['exp_total_corners']} ({res['exp_home_corners']}-{res['exp_away_corners']})",
            "主/和/客 公平賠率": f"{res['fair_odds']['主勝 (1)']} / {res['fair_odds']['和局 (X)']} / {res['fair_odds']['客勝 (2)']}",
            "大 2.5 %": f"{res['prob_over_25']*100:.1f}%",
            "首選波膽": res["top_scores"][0][0],
        })

        if not hkjc:
            continue

        mat = res["matrix"]
        # 1. HAD
        if hkjc.get("home_odd") and hkjc.get("draw_odd") and hkjc.get("away_odd"):
            ho, do, ao = hkjc["home_odd"], hkjc["draw_odd"], hkjc["away_odd"]
            if sharp_odds and sharp_odds.get("home_odd"):
                s_res = compute_sharp_to_soft_1x2(
                    sharp_odds["home_odd"], sharp_odds["draw_odd"], sharp_odds["away_odd"],
                    ho, do, ao, model_probs=(res["prob_home"], res["prob_draw"], res["prob_away"]),
                    model_confirm_weight=min(0.20, w_mod),
                )
                probs = s_res["blended_probs"]
                src_tag = f"銳盤({sharp_odds.get('bookmaker', 'Sharp')})+模型"
            else:
                mh, md, ma = remove_vig_three_way(ho, do, ao)
                probs = (
                    (1 - w_mod) * mh + w_mod * res["prob_home"],
                    (1 - w_mod) * md + w_mod * res["prob_draw"],
                    (1 - w_mod) * ma + w_mod * res["prob_away"],
                )
                src_tag = "模型融合"

            for sel_txt, p_val, odd_v in [
                (f"主勝 ({h})", probs[0], ho),
                ("和局 (Draw)", probs[1], do),
                (f"客勝 ({a})", probs[2], ao),
            ]:
                ev = p_val * odd_v - 1.0
                if min_ev < ev <= 0.15 and 1.50 <= odd_v <= 3.30:
                    adv, amt = format_kelly_advice(ev, odd_v, bankroll, lg, "主客和 (HAD)")
                    radar_opportunities.append({
                        "match_date": eff_date_hk, "kickoff_hk": eff_ko_hk, "kickoff_display": ko_display,
                        "league": lg, "home_team": h, "away_team": a,
                        "market_type": "主客和 (HAD)", "selection": sel_txt, "line": 0.0,
                        "odds": odd_v, "prob_pct": round(p_val * 100, 1), "ev_pct": round(ev * 100, 2),
                        "stake": max(100.0, amt), "advice": adv, "source": src_tag,
                        "is_whitelist": (lg, "主客和 (HAD)") in PROFITABLE_MARKETS,
                    })

        # 2. HDC
        if "asian_line" in hkjc and hkjc.get("h_ah_odd") and hkjc.get("a_ah_odd"):
            al, ha_o, aa_o = float(hkjc["asian_line"]), float(hkjc["h_ah_odd"]), float(hkjc["a_ah_odd"])
            for side, sel_txt, odd_v, opp_v in [
                ("home", f"主隊 {h} ({al:+g})", ha_o, aa_o),
                ("away", f"客隊 {a} ({-al:+g})", aa_o, ha_o),
            ]:
                r_ah = PoissonMatchPredictor.evaluate_asian_handicap_ev(mat, al, odd_v, side, opp_odd=opp_v, mod_w=w_mod)
                ev = r_ah["ev"]
                if min_ev < ev <= 0.15:
                    adv, amt = format_kelly_advice(ev, odd_v, bankroll, lg, "亞洲讓球 (HDC)", strict_range=False)
                    radar_opportunities.append({
                        "match_date": eff_date_hk, "kickoff_hk": eff_ko_hk, "kickoff_display": ko_display,
                        "league": lg, "home_team": h, "away_team": a,
                        "market_type": "亞洲讓球 (HDC)", "selection": sel_txt, "line": al,
                        "odds": odd_v, "prob_pct": round(r_ah["eff_win_prob"] * 100, 1), "ev_pct": round(ev * 100, 2),
                        "stake": max(200.0, amt), "advice": adv, "source": "模型融合",
                        "is_whitelist": (lg, "亞洲讓球 (HDC)") in PROFITABLE_MARKETS,
                    })

        # 3. HiLo
        if "goal_line" in hkjc and hkjc.get("over_g_odd") and hkjc.get("under_g_odd"):
            gl, oo, uo = float(hkjc["goal_line"]), float(hkjc["over_g_odd"]), float(hkjc["under_g_odd"])
            for side, sel_txt, odd_v in [
                ("over", f"入球大 ({gl:g})", oo),
                ("under", f"入球細 ({gl:g})", uo),
            ]:
                r_ou = PoissonMatchPredictor.evaluate_ou_ev(mat, gl, oo, uo, side, mod_w=ou_w)
                ev = r_ou["ev"]
                if min_ev < ev <= 0.15:
                    adv, amt = format_kelly_advice(ev, odd_v, bankroll, lg, "入球大細 (HiLo)", strict_range=False)
                    radar_opportunities.append({
                        "match_date": eff_date_hk, "kickoff_hk": eff_ko_hk, "kickoff_display": ko_display,
                        "league": lg, "home_team": h, "away_team": a,
                        "market_type": "入球大細 (HiLo)", "selection": sel_txt, "line": gl,
                        "odds": odd_v, "prob_pct": round(r_ou["eff_win_prob"] * 100, 1), "ev_pct": round(ev * 100, 2),
                        "stake": max(100.0, amt), "advice": adv, "source": "模型融合",
                        "is_whitelist": (lg, "入球大細 (HiLo)") in PROFITABLE_MARKETS,
                    })

        # 4. Corners
        if "corner_line" in hkjc and hkjc.get("over_c_odd") and hkjc.get("under_c_odd"):
            cl, oc, uc = float(hkjc["corner_line"]), float(hkjc["over_c_odd"]), float(hkjc["under_c_odd"])
            pc_mod = PoissonMatchPredictor.calc_corner_over_prob(res["exp_total_corners"], cl)
            moc, _ = remove_vig_two_way(oc, uc)
            cal_c = (1.0 - ou_w) * moc + ou_w * pc_mod
            for sel_txt, p_val, odd_v in [(f"角球大 ({cl:g})", cal_c, oc), (f"角球細 ({cl:g})", 1.0 - cal_c, uc)]:
                ev = p_val * odd_v - 1.0
                if min_ev < ev <= 0.15:
                    adv, amt = format_kelly_advice(ev, odd_v, bankroll, lg, "角球大細 (Corners)", strict_range=False)
                    radar_opportunities.append({
                        "match_date": eff_date_hk, "kickoff_hk": eff_ko_hk, "kickoff_display": ko_display,
                        "league": lg, "home_team": h, "away_team": a,
                        "market_type": "角球大細 (Corners)", "selection": sel_txt, "line": cl,
                        "odds": odd_v, "prob_pct": round(p_val * 100, 1), "ev_pct": round(ev * 100, 2),
                        "stake": max(100.0, amt), "advice": adv, "source": "模型融合",
                        "is_whitelist": (lg, "角球大細 (Corners)") in PROFITABLE_MARKETS,
                    })

    radar_opportunities.sort(key=lambda x: (x["is_whitelist"], x["ev_pct"]), reverse=True)
    return pd.DataFrame(schedule_rows), radar_opportunities
