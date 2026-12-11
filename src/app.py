import importlib
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import streamlit as st

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# Streamlit Cloud 熱重載時不會自動重載已存在於 sys.modules 的舊版子模組；偵測到缺少新函式時主動重載
if "config" in sys.modules and not hasattr(sys.modules["config"], "now_hk"):
    importlib.reload(sys.modules["config"])
if "sim_ledger" in sys.modules and not hasattr(sys.modules["sim_ledger"], "sync_ledger_from_github"):
    importlib.reload(sys.modules["sim_ledger"])
if "hkjc_api" in sys.modules and not hasattr(sys.modules["hkjc_api"], "CORE_ODDS_TYPES"):
    importlib.reload(sys.modules["hkjc_api"])
if "ui_helpers" in sys.modules and not hasattr(sys.modules["ui_helpers"], "format_hk_kickoff"):
    importlib.reload(sys.modules["ui_helpers"])

from config import DB_PATH, LEAGUE_MOD_WEIGHTS, PROFITABLE_MARKETS, format_hk_kickoff, now_hk
from hkjc_api import fetch_hkjc_live_matches, find_hkjc_match_odds
from hkjc_ocr import parse_hkjc_screenshot
from lineup_intel import fetch_match_lineup_and_injuries
from model import FORMATION_PROFILES, PoissonMatchPredictor, analyze_in_play_match
from odds_fetcher import fetch_espn_live_odds
from residual_ml import get_learned_blend_weights
from sharp_odds import fetch_sharp_live_odds, get_odds_api_key
from sim_ledger import (
    MARKET_TYPES,
    STATUS_OPTIONS,
    add_sim_bet,
    auto_settle_pending_bets,
    compute_ledger_analytics,
    delete_sim_bet,
    get_last_sync_status,
    import_sim_bets_csv,
    init_sim_db,
    load_all_sim_bets,
    restore_sim_bets_dataframe,
    settle_bet_manual,
    sync_ledger_from_github,
)
from team_utils import resolve_team_in_roster
from ucl_and_daily import CrossLeagueUCLPredictor
from ui_helpers import build_full_market_ev_table, format_kelly_advice, scan_daily_hkjc_value_radar


st.set_page_config(page_title="HKJC 足球量化戰情室", page_icon="⚽", layout="wide", initial_sidebar_state="collapsed")


@st.cache_resource(max_entries=1)
def load_ucl_model() -> CrossLeagueUCLPredictor:
    """全域共用所有聯賽的 Dixon-Coles 模型，避免重複擬合。"""
    return CrossLeagueUCLPredictor()


def get_domestic_model(league: str) -> PoissonMatchPredictor:
    ucl_mod = load_ucl_model()
    if league in ucl_mod.league_models:
        return ucl_mod.league_models[league]
    return PoissonMatchPredictor(league=league, goal_weight=0.4, half_life_days=45.0)


@st.cache_data(ttl=300, max_entries=2)
def get_cached_hkjc_live_pool():
    try:
        return fetch_hkjc_live_matches(max_matches=240, days_ahead=4)
    except Exception:
        return []


@st.cache_data(ttl=600, max_entries=30)
def get_cached_live_odds(league: str):
    return fetch_espn_live_odds(league)


@st.cache_data(ttl=300, max_entries=30)
def get_cached_sharp_odds(league: str):
    return fetch_sharp_live_odds(league)


@st.cache_data(ttl=300, max_entries=100)
def get_cached_lineup_intel(league: str, home_team: str, away_team: str):
    return fetch_match_lineup_and_injuries(league, home_team, away_team)


@st.cache_data(ttl=120, max_entries=4)
def load_scheduled_matches(league_filter: str = "") -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(matches)").fetchall()}
    ko_expr = "COALESCE(kickoff_hk, '') AS kickoff_hk" if "kickoff_hk" in cols else "'' AS kickoff_hk"
    if league_filter:
        df = pd.read_sql_query(
            f"SELECT date, league, home_team, away_team, {ko_expr} FROM matches WHERE league = ? AND status = 'scheduled'",
            conn,
            params=(league_filter,),
        )
    else:
        df = pd.read_sql_query(
            f"SELECT date, league, home_team, away_team, {ko_expr} FROM matches WHERE status = 'scheduled'",
            conn,
        )
    conn.close()
    if not df.empty:
        ko_dt = pd.to_datetime(df["kickoff_hk"], format="%Y-%m-%d %H:%M", errors="coerce")
        fallback_dt = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
        df["dt"] = ko_dt.fillna(fallback_dt)
        df = df.dropna(subset=["dt"]).sort_values(["dt", "league"]).reset_index(drop=True)
    return df


def get_persistent_sim_bets() -> pd.DataFrame:
    """跨互動維持模擬帳本，若容器重建導致本地 DB 清空則以單交易完整還原。"""
    db_df = load_all_sim_bets()
    if not db_df.empty:
        st.session_state["sim_bets_backup"] = db_df.copy()
        st.session_state["sim_intentionally_empty"] = False
        return db_df

    if (
        not st.session_state.get("sim_intentionally_empty", False)
        and "sim_bets_backup" in st.session_state
        and not st.session_state["sim_bets_backup"].empty
    ):
        restore_sim_bets_dataframe(st.session_state["sim_bets_backup"], sync_github=True)
        return load_all_sim_bets()
    return db_df


@st.cache_data(ttl=120, max_entries=2)
def get_db_freshness_summary() -> tuple[str, int]:
    """回傳 (最新完賽日期字串, 待開賽場數) 供手機端確認 GitHub Actions 每日自動更新狀態。"""
    if not DB_PATH.exists():
        return "無資料", 0
    conn = sqlite3.connect(DB_PATH)
    df_f = pd.read_sql_query("SELECT date FROM matches WHERE status = 'finished'", conn)
    sched_cnt = conn.execute("SELECT COUNT(*) FROM matches WHERE status = 'scheduled'").fetchone()[0]
    conn.close()
    if df_f.empty:
        return "無資料", int(sched_cnt)
    dts = pd.to_datetime(df_f["date"], format="%d/%m/%Y", errors="coerce").dropna()
    latest = dts.max().strftime("%Y-%m-%d") if not dts.empty else "未知"
    return latest, int(sched_cnt)


st.title("⚽ HKJC 足球量化與 +EV 全玩法戰情室")
st.caption("10 大聯賽 + 歐聯 ｜ 真實 HxG & Betfair 銳盤 ｜ 3-Way LightGBM ｜ Sharp-to-Soft 打馬會")

with st.sidebar:
    st.header("📡 即時賠率連線狀態")
    if st.button("🔄 強制刷新 HKJC 即時賠率池 (未來 3+ 天)", width="stretch"):
        get_cached_hkjc_live_pool.clear()
        fetch_hkjc_live_matches(max_matches=240, days_ahead=4, force_refresh=True)
        st.rerun()
    _sb_pool = get_cached_hkjc_live_pool()
    _latest_dt, _sched_cnt = get_db_freshness_summary()
    st.metric("已同步 HKJC 開售賽事", f"{len(_sb_pool)} 場")
    st.caption(f"🕒 香港時間：**{now_hk():%Y-%m-%d %H:%M} HKT**")
    st.caption(f"🗄️ 資料庫最新完賽：**{_latest_dt}** ｜ 待開賽 **{_sched_cnt}** 場（每日自動更新）")

    if get_odds_api_key():
        st.success("🎯 已啟用 The Odds API（Pinnacle / Betfair 銳盤自動連線）")
    else:
        st.caption("💡 提示：於 Secrets 設定 `ODDS_API_KEY` 可自動載入 Pinnacle/Betfair 即時銳盤（Tab 2/3 亦支援手動輸入）。")

    st.divider()
    st.header("☁️ 帳本雲端備份狀態")
    init_sim_db()
    _sync_st = get_last_sync_status()
    if _sync_st["configured"]:
        if _sync_st["ok"]:
            st.success(_sync_st["message"])
        else:
            st.error(_sync_st["message"])
    else:
        st.caption(_sync_st["message"])


# ==============================================================================
# Tab 1 Fragment: 每日 HKJC +EV 自動雷達 & 未來賽程總覽
# ==============================================================================
@st.fragment
def render_tab_schedule():
    st.subheader("🎯 今日 HKJC 全玩法 +EV 自動雷達（手機端一鍵選場）")
    c_d, c_br, c_ev = st.columns([1.2, 1.2, 1.2])
    days = c_d.slider("掃描未來天數", 1, 7, 4, key="sched_days")
    radar_bankroll = c_br.number_input("雷達建議注碼本金 (HKD)", min_value=500, value=10000, step=500, key="radar_br")
    min_ev_pct = c_ev.slider("最低 EV 門檻 (%)", 1.0, 8.0, 2.0, step=0.5, key="radar_min_ev")

    df = load_scheduled_matches()
    if df.empty:
        st.warning("資料庫目前沒有待開賽賽程，請先執行 `python src/scraper.py`。")
        return

    today = now_hk().replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    end_date = today + timedelta(days=days, hours=23, minutes=59)
    upcoming = df[(df["dt"] >= today) & (df["dt"] <= end_date)]
    if upcoming.empty:
        st.info("所選天數內暫無賽程，以下顯示最近期的 15 場待開賽賽事：")
        upcoming = df[df["dt"] >= today].head(15)

    ucl_model = load_ucl_model()
    hkjc_pool = get_cached_hkjc_live_pool()

    sharp_by_lg = {}
    if get_odds_api_key():
        for lg in upcoming["league"].unique():
            sharp_by_lg[lg] = get_cached_sharp_odds(lg)

    sched_df, radar_ops = scan_daily_hkjc_value_radar(
        upcoming_df=upcoming,
        ucl_model=ucl_model,
        hkjc_pool=hkjc_pool,
        bankroll=radar_bankroll,
        min_ev=min_ev_pct / 100.0,
        sharp_by_league=sharp_by_lg,
    )

    if radar_ops:
        st.success(f"🔥 雷達掃描完成：從 {len(sched_df)} 場待開賽賽事中發現 **{len(radar_ops)}** 個正期望值 (+EV) 機會！")
        radar_table = pd.DataFrame([
            {
                "賽道": "🌟白名單" if op["is_whitelist"] else "👀觀察",
                "開賽時間 (HKT)": op.get("kickoff_display") or op["match_date"],
                "聯賽": op["league"],
                "對陣": f"{op['home_team']} vs {op['away_team']}",
                "玩法": op["market_type"],
                "選項": op["selection"],
                "HKJC賠率": f"{op['odds']:.2f}",
                "校準勝率": f"{op['prob_pct']:.1f}%",
                "期望值": f"{op['ev_pct']:+.2f}%",
                "建議": op["advice"],
                "來源": op["source"],
            }
            for op in radar_ops
        ])
        st.dataframe(radar_table, width="stretch", hide_index=True)

        # 手機端快速一鍵加入模擬帳本
        with st.container(border=True):
            q1, q2 = st.columns([2.6, 1.0], vertical_alignment="bottom")
            op_labels = [
                f"[{op.get('kickoff_display') or op['match_date']} HKT] {op['home_team']} vs {op['away_team']} | {op['selection']} @ {op['odds']:.2f} (EV {op['ev_pct']:+.1f}%)"
                for op in radar_ops
            ]
            chosen_idx = q1.selectbox("⚡ 一鍵將雷達推薦寫入模擬買波帳本", range(len(op_labels)), format_func=lambda i: op_labels[i], key="radar_quick_pick")
            if q2.button("✅ 一鍵模擬落注", type="primary", width="stretch", key="radar_quick_bet_btn"):
                op = radar_ops[chosen_idx]
                add_sim_bet(
                    match_date=op["match_date"], league=op["league"],
                    home_team=op["home_team"], away_team=op["away_team"],
                    market_type=op["market_type"], selection=op["selection"],
                    line=op["line"], odds=op["odds"], stake=op["stake"],
                    model_prob=op["prob_pct"], ev_pct=op["ev_pct"],
                    is_whitelist=op["is_whitelist"], notes=f"自動雷達 ({op['source']})",
                )
                st.session_state["sim_intentionally_empty"] = False
                st.session_state["sim_bets_backup"] = load_all_sim_bets()
                st.success(f"🎉 已記錄：{op['home_team']} vs {op['away_team']}｜{op['selection']} @ {op['odds']:.2f} (${op['stake']:.0f})")
    else:
        st.info("目前同步到的 HKJC 開售賽事中暫無高於門檻的 +EV 機會（可調低 EV 門檻或至側邊欄刷新 HKJC 賠率池）。")

    st.divider()
    st.markdown(f"### 📅 完整未來賽程初盤基準（共 {len(sched_df)} 場，已啟用模糊隊名解析）")
    if not sched_df.empty:
        st.dataframe(sched_df, width="stretch", hide_index=True)


# ==============================================================================
# Tab 2 Fragment: 10 大聯賽 HKJC 全玩法 +EV 計算器
# ==============================================================================
@st.fragment
def render_tab_domestic():
    st.subheader("10 大聯賽對陣與 HKJC 全玩法 +EV 計算器（3-Way LightGBM ＋ Sharp-to-Soft）")
    available_leagues = list(LEAGUE_MOD_WEIGHTS.keys())
    hkjc_pool = get_cached_hkjc_live_pool()
    ucl_mod = load_ucl_model()

    # 未來 3 天（可自調 3/5/7 天）一鍵賽程下拉選單（香港時間 HKT），選取後自動切換聯賽、主客隊並載入 HKJC 即時賠率
    sched_df = load_scheduled_matches()
    today = now_hk().replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    fp1, fp2 = st.columns([2.6, 1.0])
    dom_days = fp2.selectbox("賽程天數範圍", [3, 5, 7], index=0, format_func=lambda d: f"未來 {d} 天", key="dom_sched_days")

    quick_items = []
    if not sched_df.empty:
        end_dt = today + timedelta(days=dom_days, hours=23, minutes=59)
        dom_upcoming = sched_df[
            (sched_df["dt"] >= today)
            & (sched_df["dt"] <= end_dt)
            & (sched_df["league"].isin(available_leagues))
        ]
        for _, r in dom_upcoming.iterrows():
            lg = str(r["league"])
            roster = ucl_mod.league_models[lg].list_teams() if lg in ucl_mod.league_models else []
            rh = resolve_team_in_roster(str(r["home_team"]), roster)
            ra = resolve_team_in_roster(str(r["away_team"]), roster)
            if not rh or not ra:
                continue
            hk_hit = find_hkjc_match_odds(rh, ra, hkjc_pool) if hkjc_pool else {}
            eff_ko = (hk_hit.get("kickoff_hk") if hk_hit else "") or str(r.get("kickoff_hk", "") or "")
            ko_txt = format_hk_kickoff(eff_ko, fallback_date=str(r["date"]))
            tag = "🟢 HKJC已開售" if hk_hit else "⚪ 未開售"
            label = f"{ko_txt} HKT | [{lg}] {rh} vs {ra} ({tag})"
            quick_items.append({"label": label, "league": lg, "home": rh, "away": ra, "kickoff_txt": ko_txt})

    pick_labels = ["✍️ 手動自選聯賽與對陣"] + [it["label"] for it in quick_items]
    sel_quick = fp1.selectbox(
        f"📅 一鍵選擇未來 {dom_days} 天賽事（香港時間 HKT・自動帶入對陣與 HKJC 賠率）",
        pick_labels,
        key="dom_quick_fixture",
    )

    picked_ko_txt = ""
    if sel_quick != "✍️ 手動自選聯賽與對陣":
        picked = quick_items[pick_labels.index(sel_quick) - 1]
        def_lg = picked["league"]
        def_h_team = picked["home"]
        def_a_team = picked["away"]
        picked_ko_txt = picked["kickoff_txt"]
        pick_tag = f"{def_lg}_{def_h_team}_{def_a_team}"
    else:
        def_lg = available_leagues[0]
        def_h_team = None
        def_a_team = None
        pick_tag = "manual"

    col1, col2, col3, col4 = st.columns([2, 2, 2, 1.5])
    with col1:
        league = st.selectbox("選擇聯賽", available_leagues, index=available_leagues.index(def_lg), key=f"dom_league_{pick_tag}")
        model = get_domestic_model(league)
        teams = model.list_teams()
    with col2:
        h_idx = teams.index(def_h_team) if (def_h_team in teams) else 0
        home_team = st.selectbox("主隊", teams, index=h_idx, key=f"dom_home_{league}_{pick_tag}")
    with col3:
        a_idx = teams.index(def_a_team) if (def_a_team in teams) else (1 if len(teams) > 1 else 0)
        away_team = st.selectbox("客隊", teams, index=a_idx, key=f"dom_away_{league}_{pick_tag}")
    with col4:
        bankroll = st.number_input("總本金 (HKD)", min_value=100, value=10000, step=500, key="dom_bankroll")

    intel = get_cached_lineup_intel(league, home_team, away_team)
    match_sig = f"{league}_{home_team}_{away_team}"

    t1, t2, t3, t4 = st.columns([1.2, 1.2, 2, 2])
    form_list = list(FORMATION_PROFILES.keys())
    with t1:
        home_rest = st.number_input("主隊休息天數", min_value=2, max_value=21, value=int(intel["home_rest_days"]), step=1, key=f"dom_hr_{match_sig}")
    with t2:
        away_rest = st.number_input("客隊休息天數", min_value=2, max_value=21, value=int(intel["away_rest_days"]), step=1, key=f"dom_ar_{match_sig}")
    with t3:
        def_hf_idx = form_list.index(intel["home_formation"]) if intel["home_formation"] in form_list else 0
        home_form = st.selectbox("主隊陣型", form_list, index=def_hf_idx, key=f"dom_hf_{match_sig}")
    with t4:
        def_af_idx = form_list.index(intel["away_formation"]) if intel["away_formation"] in form_list else 0
        away_form = st.selectbox("客隊陣型", form_list, index=def_af_idx, key=f"dom_af_{match_sig}")

    if intel["home_injuries"] or intel["away_injuries"] or intel["lineup_confirmed"]:
        with st.expander(f"🏥 傷停名單與官方正選 11 人（{intel['summary_note']}）", expanded=False):
            ic1, ic2 = st.columns(2)
            with ic1:
                st.markdown(f"**🏠 {home_team}**（攻 `{intel['h_att_mult']:.2f}` / 防 `{intel['h_def_mult']:.2f}`）")
                st.write("、".join(intel["home_injuries"]) if intel["home_injuries"] else "暫無主要傷停紀錄")
                if intel["home_xi"]:
                    st.caption(f"正選：{', '.join(intel['home_xi'])}")
            with ic2:
                st.markdown(f"**✈️ {away_team}**（攻 `{intel['a_att_mult']:.2f}` / 防 `{intel['a_def_mult']:.2f}`）")
                st.write("、".join(intel["away_injuries"]) if intel["away_injuries"] else "暫無主要傷停紀錄")
                if intel["away_xi"]:
                    st.caption(f"正選：{', '.join(intel['away_xi'])}")

    pred = model.predict_match(
        home_team, away_team,
        home_rest_days=home_rest, away_rest_days=away_rest,
        home_formation=home_form, away_formation=away_form,
        injury_adj=intel,
    )
    matrix = pred["matrix"]
    w_mod, ou_mod_w = get_learned_blend_weights(league)

    press_info = f" ｜ {pred['press_note']}" if pred.get("press_note") else ""
    st.info(
        f"**引擎架構**：{pred['dist_mode']}（LogLoss 最適權重 1X2 **{int(w_mod*100)}%** / O/U **{int(ou_mod_w*100)}%**，Power 去水） ｜ **動態 Elo**：`{home_team}` **{int(pred['home_elo'])}** vs **{int(pred['away_elo'])}** `{away_team}`  \n"
        f"**傷停與陣容**：{intel['summary_note']}  \n"
        f"**體能與逼搶**：{pred['rest_note']}{press_info}  \n**陣型解析**：{pred['tactical_note']}"
    )

    live_odds_dict = get_cached_live_odds(league)
    auto_data = dict(live_odds_dict.get(f"{home_team} vs {away_team}", {}))
    hkjc_match = find_hkjc_match_odds(home_team, away_team, hkjc_pool)
    if hkjc_match:
        synced_pools = [
            name for key, name in [
                ("home_odd", "主客和"), ("hh_odd", "讓球主客和"),
                ("h_ah_odd", "亞洲讓球"), ("over_g_odd", "入球大細"), ("over_c_odd", "角球大細"),
            ] if hkjc_match.get(key)
        ]
        ko_badge = ""
        eff_ko_dom = hkjc_match.get("kickoff_hk") or ""
        if eff_ko_dom:
            ko_badge = f" ｜ ⏰ 開賽：**{format_hk_kickoff(eff_ko_dom, include_year=True)} HKT**"
        elif picked_ko_txt:
            ko_badge = f" ｜ ⏰ 開賽：**{picked_ko_txt} HKT**"
        st.success(f"🟢 已自動同步 HKJC 足智彩即時賠率：**{hkjc_match.get('hkjc_label')}**{ko_badge}（已載入：{' / '.join(synced_pools)}）")
        auto_data = {**auto_data, **hkjc_match}
    elif sel_quick != "✍️ 手動自選聯賽與對陣":
        ko_note = f"（⏰ 開賽：{picked_ko_txt} HKT）" if picked_ko_txt else ""
        st.info(f"ℹ️ 馬會尚未開售此場次{ko_note}，下方已先載入 ESPN 參考賠率／預設值，亦可上傳截圖或手動微調。")

    # Sharp-to-Soft 銳盤（自動由 The Odds API 拉取或手動輸入 Pinnacle/Betfair 賠率）
    sharp_map = get_cached_sharp_odds(league) if get_odds_api_key() else {}
    sharp_auto = sharp_map.get(f"{home_team} vs {away_team}", {})
    use_sharp = False
    sharp_payload = None
    with st.expander("🎯 Sharp-to-Soft 銳盤打馬會模式（輸入 Pinnacle / Betfair Exchange 賠率比價）", expanded=bool(sharp_auto)):
        use_sharp = st.toggle("啟用銳盤去水基準（以 Pinnacle/Betfair 為 80% 錨點對照 HKJC）", value=bool(sharp_auto), key=f"dom_use_sharp_{match_sig}")
        if use_sharp:
            sp1, sp2, sp3, sp4, sp5 = st.columns(5)
            sh_h = sp1.number_input("銳盤 主勝", min_value=1.01, value=float(sharp_auto.get("home_odd") or 2.00), step=0.02, key=f"dom_shh_{match_sig}")
            sh_d = sp2.number_input("銳盤 和局", min_value=1.01, value=float(sharp_auto.get("draw_odd") or 3.50), step=0.02, key=f"dom_shd_{match_sig}")
            sh_a = sp3.number_input("銳盤 客勝", min_value=1.01, value=float(sharp_auto.get("away_odd") or 3.60), step=0.02, key=f"dom_sha_{match_sig}")
            sh_o = sp4.number_input("銳盤 大球 (選填)", min_value=0.0, value=float(sharp_auto.get("over_g_odd") or 0.0), step=0.02, key=f"dom_sho_{match_sig}")
            sh_u = sp5.number_input("銳盤 細球 (選填)", min_value=0.0, value=float(sharp_auto.get("under_g_odd") or 0.0), step=0.02, key=f"dom_shu_{match_sig}")
            sharp_payload = {"home_odd": sh_h, "draw_odd": sh_d, "away_odd": sh_a, "goal_line": float(sharp_auto.get("goal_line", 2.5))}
            if sh_o > 1.0 and sh_u > 1.0:
                sharp_payload["over_g_odd"] = sh_o
                sharp_payload["under_g_odd"] = sh_u

    ocr_col1, ocr_col2 = st.columns([1.3, 1.7])
    with ocr_col1:
        uploaded_img = st.file_uploader("📸 上傳 HKJC 足智彩賠率截圖（自動辨識）", type=["png", "jpg", "jpeg", "webp"], key="dom_ocr_upload")
    ocr_data = {}
    ocr_sig = "none"
    if uploaded_img is not None:
        ocr_sig = f"{uploaded_img.name}_{uploaded_img.size}"
        with st.spinner("正在識別足智彩截圖賠率..."):
            ocr_data = parse_hkjc_screenshot(uploaded_img)
        with ocr_col2:
            if "error" in ocr_data:
                st.error(ocr_data["error"])
            else:
                recognized_keys = [k for k in ocr_data.keys() if k != "raw_preview"]
                st.success(f"✅ 截圖識別成功！已自動填入 **{len(recognized_keys)}** 項參數")

    raw_paste = st.text_input(
        "⚡ 或手動一鍵貼上 HKJC 賠率（主勝 和局 客勝 入球大 入球細，例 `1.85 3.40 3.80 1.80 1.95`）",
        placeholder="1.85 3.40 3.80 1.80 1.95",
        key=f"dom_paste_{match_sig}",
    )
    parsed = [float(x) for x in raw_paste.replace(",", " ").split() if x.replace(".", "", 1).isdigit()]
    hkjc_sig = str(hkjc_match.get("hkjc_id", "none")) if hkjc_match else "none"
    w_sig = f"{match_sig}_{hkjc_sig}_{ocr_sig}_{len(parsed)}_{raw_paste.strip()}"

    def_h = parsed[0] if len(parsed) > 0 else ocr_data.get("home_odd", auto_data.get("home_odd") or 2.10)
    def_d = parsed[1] if len(parsed) > 1 else ocr_data.get("draw_odd", auto_data.get("draw_odd") or 3.40)
    def_a = parsed[2] if len(parsed) > 2 else ocr_data.get("away_odd", auto_data.get("away_odd") or 3.20)
    def_o = parsed[3] if len(parsed) > 3 else ocr_data.get("over_g_odd", auto_data.get("over_g_odd") or 1.85)
    def_u = parsed[4] if len(parsed) > 4 else ocr_data.get("under_g_odd", auto_data.get("under_g_odd") or 1.90)

    def_hhad_line = int(ocr_data.get("hhad_line", auto_data.get("hhad_line", -1)))
    def_hh = ocr_data.get("hh_odd", auto_data.get("hh_odd") or 3.80)
    def_hd = ocr_data.get("hd_odd", auto_data.get("hd_odd") or 3.60)
    def_ha = ocr_data.get("ha_odd", auto_data.get("ha_odd") or 1.68)

    ah_options = [-2.5, -2.25, -2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5]
    ocr_ah_l = float(ocr_data.get("asian_line", auto_data.get("asian_line", -0.25)))
    if ocr_ah_l not in ah_options:
        ah_options = sorted(ah_options + [ocr_ah_l])
    def_h_ah = ocr_data.get("h_ah_odd", auto_data.get("h_ah_odd") or 1.88)
    def_a_ah = ocr_data.get("a_ah_odd", auto_data.get("a_ah_odd") or 1.96)

    g_options = [1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5]
    ocr_gl = float(ocr_data.get("goal_line", auto_data.get("goal_line", 2.5)))
    if ocr_gl not in g_options:
        g_options = sorted(g_options + [ocr_gl])

    c_options = [7.5, 8.5, 9.5, 10.5, 11.5, 12.5]
    ocr_cl = float(ocr_data.get("corner_line", auto_data.get("corner_line", 9.5)))
    if ocr_cl not in c_options:
        c_options = sorted(c_options + [ocr_cl])
    def_oc = ocr_data.get("over_c_odd", auto_data.get("over_c_odd") or 1.85)
    def_uc = ocr_data.get("under_c_odd", auto_data.get("under_c_odd") or 1.85)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("預期運動戰入球 (npxG)", f"{pred['lambda_home']} vs {pred['lambda_away']}", delta=f"基礎 {pred['base_lambda_home']} vs {pred['base_lambda_away']}")
    m2.metric("預期總角球", f"{pred['exp_total_corners']} 球 ({pred['exp_home_corners']}-{pred['exp_away_corners']})")
    m3.metric("首選波膽", f"{pred['top_scores'][0][0]} ({pred['top_scores'][0][1]*100:.1f}%)")
    m4.metric("次選波膽", f"{pred['top_scores'][1][0]} ({pred['top_scores'][1][1]*100:.1f}%)")

    st.divider()

    st.markdown("### 1. 主客和 (HAD) & 讓球主客和 (HHAD)")
    c1, c2, c3, c4, c5, c6, c7 = st.columns([1, 1, 1, 1.2, 1, 1, 1])
    h_odd = c1.number_input("主勝 (1)", min_value=1.01, value=float(def_h), step=0.05, key=f"dom_h_{w_sig}")
    d_odd = c2.number_input("和局 (X)", min_value=1.01, value=float(def_d), step=0.05, key=f"dom_d_{w_sig}")
    a_odd = c3.number_input("客勝 (2)", min_value=1.01, value=float(def_a), step=0.05, key=f"dom_a_{w_sig}")
    hhad_options = [-3, -2, -1, 1, 2, 3]
    if def_hhad_line not in hhad_options:
        hhad_options = sorted(hhad_options + [def_hhad_line])
    hhad_line = c4.selectbox("讓球主客和", hhad_options, index=hhad_options.index(def_hhad_line), format_func=lambda x: f"主 [{x:+d}]", key=f"dom_hhl_{w_sig}")
    hh_odd = c5.number_input("讓球主勝", min_value=1.01, value=float(def_hh), step=0.05, key=f"dom_hh_{w_sig}")
    hd_odd = c6.number_input("讓球和", min_value=1.01, value=float(def_hd), step=0.05, key=f"dom_hd_{w_sig}")
    ha_odd = c7.number_input("讓球客勝", min_value=1.01, value=float(def_ha), step=0.05, key=f"dom_ha_{w_sig}")

    st.markdown("### 2. 亞洲讓球盤 (HDC) & 3. 大小球 / 角球")
    ah1, ah2, ah3 = st.columns(3)
    asian_line = ah1.selectbox("主隊讓球盤口 (負=主讓)", ah_options, index=ah_options.index(ocr_ah_l), key=f"dom_ahl_{w_sig}")
    h_ah_odd = ah2.number_input("讓球主隊賠率", min_value=1.01, value=float(def_h_ah), step=0.02, key=f"dom_hah_{w_sig}")
    a_ah_odd = ah3.number_input("讓球客隊賠率", min_value=1.01, value=float(def_a_ah), step=0.02, key=f"dom_aah_{w_sig}")

    g1, g2, g3, cor1, cor2, cor3 = st.columns(6)
    goal_line = g1.selectbox("入球線", g_options, index=g_options.index(ocr_gl), key=f"dom_gl_{w_sig}")
    over_g_odd = g2.number_input(f"入球大 ({goal_line:g})", min_value=1.01, value=float(def_o), step=0.05, key=f"dom_og_{w_sig}")
    under_g_odd = g3.number_input(f"入球細 ({goal_line:g})", min_value=1.01, value=float(def_u), step=0.05, key=f"dom_ug_{w_sig}")
    corner_line = cor1.selectbox("角球線", c_options, index=c_options.index(ocr_cl), key=f"dom_cl_{w_sig}")
    over_c_odd = cor2.number_input(f"角球大 ({corner_line:g})", min_value=1.01, value=float(def_oc), step=0.05, key=f"dom_oc_{w_sig}")
    under_c_odd = cor3.number_input(f"角球細 ({corner_line:g})", min_value=1.01, value=float(def_uc), step=0.05, key=f"dom_uc_{w_sig}")

    ev_df, (dh, dd, da), n_trig, tot_rec = build_full_market_ev_table(
        pred=pred, matrix=matrix, w_mod=w_mod, bankroll=bankroll,
        home_rest=home_rest, away_rest=away_rest,
        h_odd=h_odd, d_odd=d_odd, a_odd=a_odd,
        hhad_line=hhad_line, hh_odd=hh_odd, hd_odd=hd_odd, ha_odd=ha_odd,
        asian_line=asian_line, h_ah_odd=h_ah_odd, a_ah_odd=a_ah_odd,
        goal_line=goal_line, over_g_odd=over_g_odd, under_g_odd=under_g_odd,
        corner_line=corner_line, over_c_odd=over_c_odd, under_c_odd=under_c_odd,
        league=league, ou_mod_w=ou_mod_w, sharp_odds=sharp_payload if use_sharp else None,
    )

    if max(abs(dh), abs(dd), abs(da)) >= 0.005:
        st.caption(f"🤖 **3-Way LightGBM 殘差修正**：主勝 **{dh*100:+.1f}%** ｜ 和局 **{dd*100:+.1f}%** ｜ 客勝 **{da*100:+.1f}%**")

    if n_trig >= 2:
        cap_amt = round(bankroll * 0.04, 0)
        st.warning(f"⚠️ **同場相關曝險提示**：本場觸發 **{n_trig}** 項正期望值（合計 ${tot_rec:.0f}），建議單場總注碼控制在總本金 4%（**${cap_amt:.0f}**）以內。")

    st.divider()
    st.markdown("### 📊 全玩法期望值 (EV) 與凱利注碼總表")
    st.dataframe(ev_df, width="stretch", hide_index=True)

    with st.expander("🔍 全盤口參考基準表（1.5 ~ 4.5 球線 & 8.5 ~ 12.5 角球線）"):
        ref_col1, ref_col2 = st.columns(2)
        with ref_col1:
            g_ref = [
                {
                    "入球盤口": f"{gl} 球",
                    "大球勝率": f"{PoissonMatchPredictor.calc_total_over_prob(matrix, gl)*100:.1f}%",
                    "大球公平賠率": f"{(1/max(0.01, PoissonMatchPredictor.calc_total_over_prob(matrix, gl))):.2f}",
                    "細球公平賠率": f"{(1/max(0.01, 1 - PoissonMatchPredictor.calc_total_over_prob(matrix, gl))):.2f}",
                }
                for gl in [1.5, 2.5, 3.5, 4.5]
            ]
            st.table(pd.DataFrame(g_ref))
        with ref_col2:
            c_ref = [
                {
                    "角球盤口": f"{cl} 球",
                    "大角勝率": f"{PoissonMatchPredictor.calc_corner_over_prob(pred['exp_total_corners'], cl)*100:.1f}%",
                    "大角公平賠率": f"{(1/max(0.01, PoissonMatchPredictor.calc_corner_over_prob(pred['exp_total_corners'], cl))):.2f}",
                    "細角公平賠率": f"{(1/max(0.01, 1 - PoissonMatchPredictor.calc_corner_over_prob(pred['exp_total_corners'], cl))):.2f}",
                }
                for cl in [8.5, 9.5, 10.5, 11.5, 12.5]
            ]
            st.table(pd.DataFrame(c_ref))

    with st.expander("📐 6×6 波膽矩陣 (底層 10×10 精算) & 聯賽戰力榜"):
        mat_col, rank_col = st.columns([1.2, 1])
        with mat_col:
            mat_df = pd.DataFrame(
                (matrix[:6, :6] * 100).round(1),
                index=[f"主 {i} 球" for i in range(6)],
                columns=[f"客 {j} 球" for j in range(6)],
            )
            st.dataframe(mat_df, width="stretch")
        with rank_col:
            st.dataframe(model.get_team_ratings(), width="stretch", hide_index=True, height=280)


# ==============================================================================
# Tab 3 Fragment: 歐聯 (UCL) 與跨國聯賽深度戰情室
# ==============================================================================
@st.fragment
def render_tab_ucl():
    st.subheader("🏆 歐聯 (UCL) 與跨國聯賽深度戰情室")
    ucl = load_ucl_model()
    all_teams = sorted(ucl.team_to_league.keys())
    if len(all_teams) < 2:
        st.warning("目前資料庫內可用球隊不足，請先執行 `python src/scraper.py`。")
        return

    ucl_sched = load_scheduled_matches("UEFA-Champions-League")
    def_u_h = "Real Madrid" if "Real Madrid" in all_teams else all_teams[0]
    def_u_a = "Liverpool" if "Liverpool" in all_teams else all_teams[1]

    if not ucl_sched.empty:
        ucl_options = ["手動自選對陣"] + [
            f"{format_hk_kickoff(r.get('kickoff_hk', ''), fallback_date=str(r['date']))} HKT | {r['home_team']} vs {r['away_team']}"
            for _, r in ucl_sched.iterrows()
        ]
        sel_ucl_fix = st.selectbox("📅 一鍵載入未來歐聯賽程（香港時間 HKT）", ucl_options, key="ucl_sched_sel")
        if sel_ucl_fix != "手動自選對陣":
            cand_h, cand_a = sel_ucl_fix.split(" | ")[1].split(" vs ")
            if cand_h in all_teams:
                def_u_h = cand_h
            if cand_a in all_teams:
                def_u_a = cand_a

    uc1, uc2, uc3 = st.columns([2, 2, 1.3])
    u_home = uc1.selectbox("主隊 / 名義主隊", all_teams, index=all_teams.index(def_u_h), key=f"ucl_home_{def_u_h}")
    u_away = uc2.selectbox("客隊 / 名義客隊", all_teams, index=all_teams.index(def_u_a), key=f"ucl_away_{def_u_a}")
    u_bankroll = uc3.number_input("歐聯本金 (HKD)", min_value=100, value=10000, step=500, key="ucl_bankroll")

    u_intel = get_cached_lineup_intel("UEFA-Champions-League", u_home, u_away)
    u_sig = f"UCL_{u_home}_{u_away}"

    sc1, sc2, sc3, sc4 = st.columns([1.6, 1.4, 1.1, 1.1])
    venue_mode = sc1.selectbox("場地設定", ["標準主客場 (有歐戰主場優勢)", "中立場 / 決賽 (消除主場優勢)"], key="ucl_venue")
    tie_mode = sc2.selectbox("賽制模式", ["單場 / 聯賽階段", "淘汰賽次回合 (計算晉級機率)"], key="ucl_tie_mode")
    leg1_h = sc3.number_input("首回合：本場主隊入球", min_value=0, max_value=15, value=0, step=1, disabled=(tie_mode == "單場 / 聯賽階段"), key="ucl_leg1_h")
    leg1_a = sc4.number_input("首回合：本場客隊入球", min_value=0, max_value=15, value=0, step=1, disabled=(tie_mode == "單場 / 聯賽階段"), key="ucl_leg1_a")

    ut1, ut2, ut3, ut4 = st.columns([1.2, 1.2, 2, 2])
    form_list_u = list(FORMATION_PROFILES.keys())
    with ut1:
        u_h_rest = st.number_input("主隊休息天數", min_value=2, max_value=21, value=int(u_intel["home_rest_days"]), step=1, key=f"ucl_hr_{u_sig}")
    with ut2:
        u_a_rest = st.number_input("客隊休息天數", min_value=2, max_value=21, value=int(u_intel["away_rest_days"]), step=1, key=f"ucl_ar_{u_sig}")
    with ut3:
        uhf_idx = form_list_u.index(u_intel["home_formation"]) if u_intel["home_formation"] in form_list_u else 0
        u_h_form = st.selectbox("主隊陣型", form_list_u, index=uhf_idx, key=f"ucl_hf_{u_sig}")
    with ut4:
        uaf_idx = form_list_u.index(u_intel["away_formation"]) if u_intel["away_formation"] in form_list_u else 0
        u_a_form = st.selectbox("客隊陣型", form_list_u, index=uaf_idx, key=f"ucl_af_{u_sig}")

    u_pred = ucl.predict_ucl_match(
        u_home, u_away,
        neutral_venue=("中立場" in venue_mode),
        home_rest_days=u_h_rest, away_rest_days=u_a_rest,
        home_formation=u_h_form, away_formation=u_a_form,
        injury_adj=u_intel,
    )
    u_mat = u_pred["matrix"]

    st.info(
        f"**跨聯賽對照**：`{u_home}`（{u_pred['home_league']}｜Elo **{int(u_pred['home_elo'])}**） vs "
        f"`{u_away}`（{u_pred['away_league']}｜Elo **{int(u_pred['away_elo'])}**）  \n"
        f"**傷停狀態**：{u_intel['summary_note']} ｜ {u_pred['press_note']}"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("預期運動戰入球", f"{u_pred['lambda_home']} vs {u_pred['lambda_away']}", delta=f"基礎 {u_pred['base_lambda_home']} vs {u_pred['base_lambda_away']}")
    m2.metric("預期總角球", f"{u_pred['exp_total_corners']} 球 ({u_pred['exp_home_corners']}-{u_pred['exp_away_corners']})")
    m3.metric("首選波膽", f"{u_pred['top_scores'][0][0]} ({u_pred['top_scores'][0][1]*100:.1f}%)")
    m4.metric("次選波膽", f"{u_pred['top_scores'][1][0]} ({u_pred['top_scores'][1][1]*100:.1f}%)")

    if tie_mode == "淘汰賽次回合 (計算晉級機率)":
        p_qual_h, p_qual_a = 0.0, 0.0
        for i in range(u_mat.shape[0]):
            for j in range(u_mat.shape[0]):
                agg_h, agg_a = leg1_h + i, leg1_a + j
                if agg_h > agg_a:
                    p_qual_h += u_mat[i, j]
                elif agg_a > agg_h:
                    p_qual_a += u_mat[i, j]
                else:
                    et_h_edge = 0.50 if "中立場" in venue_mode else 0.53
                    p_qual_h += u_mat[i, j] * et_h_edge
                    p_qual_a += u_mat[i, j] * (1.0 - et_h_edge)
        qc1, qc2, qc3, qc4 = st.columns(4)
        qc1.metric(f"{u_home} 晉級機率", f"{p_qual_h*100:.1f}%", f"公平 {1/max(0.01, p_qual_h):.2f}")
        qc2.metric(f"{u_away} 晉級機率", f"{p_qual_a*100:.1f}%", f"公平 {1/max(0.01, p_qual_a):.2f}")
        hkjc_qh = qc3.number_input(f"HKJC {u_home} 晉級賠率", min_value=1.01, value=1.85, step=0.05, key=f"ucl_qh_{u_sig}")
        hkjc_qa = qc4.number_input(f"HKJC {u_away} 晉級賠率", min_value=1.01, value=1.90, step=0.05, key=f"ucl_qa_{u_sig}")
        ev_qh, ev_qa = p_qual_h * hkjc_qh - 1.0, p_qual_a * hkjc_qa - 1.0
        adv_qh, _ = format_kelly_advice(ev_qh, hkjc_qh, u_bankroll, strict_range=False)
        adv_qa, _ = format_kelly_advice(ev_qa, hkjc_qa, u_bankroll, strict_range=False)
        st.caption(f"晉級盤：**{u_home}** EV {ev_qh*100:+.1f}%（{adv_qh}） ｜ **{u_away}** EV {ev_qa*100:+.1f}%（{adv_qa}）")

    st.divider()

    u_live_odds = get_cached_live_odds("UEFA-Champions-League")
    u_auto = dict(u_live_odds.get(f"{u_home} vs {u_away}", {}))
    u_hkjc_match = find_hkjc_match_odds(u_home, u_away, get_cached_hkjc_live_pool())
    if u_hkjc_match:
        u_ko = format_hk_kickoff(u_hkjc_match.get("kickoff_hk", ""), include_year=True)
        u_ko_badge = f" ｜ ⏰ 開賽：**{u_ko} HKT**" if u_ko else ""
        st.success(f"🟢 已同步 HKJC 歐聯即時賠率：**{u_hkjc_match.get('hkjc_label')}**{u_ko_badge}")
        u_auto = {**u_auto, **u_hkjc_match}

    u_sharp_map = get_cached_sharp_odds("UEFA-Champions-League") if get_odds_api_key() else {}
    u_sharp_auto = u_sharp_map.get(f"{u_home} vs {u_away}", {})
    u_use_sharp = False
    u_sharp_payload = None
    with st.expander("🎯 歐聯 Sharp-to-Soft 銳盤對照（Pinnacle / Betfair）", expanded=bool(u_sharp_auto)):
        u_use_sharp = st.toggle("啟用銳盤去水基準", value=bool(u_sharp_auto), key=f"ucl_use_sharp_{u_sig}")
        if u_use_sharp:
            usp1, usp2, usp3 = st.columns(3)
            u_sharp_payload = {
                "home_odd": usp1.number_input("銳盤 主勝", min_value=1.01, value=float(u_sharp_auto.get("home_odd") or 2.00), step=0.02, key=f"ucl_shh_{u_sig}"),
                "draw_odd": usp2.number_input("銳盤 和局", min_value=1.01, value=float(u_sharp_auto.get("draw_odd") or 3.55), step=0.02, key=f"ucl_shd_{u_sig}"),
                "away_odd": usp3.number_input("銳盤 客勝", min_value=1.01, value=float(u_sharp_auto.get("away_odd") or 3.60), step=0.02, key=f"ucl_sha_{u_sig}"),
            }

    u_img = st.file_uploader("📸 上傳歐聯 HKJC 截圖", type=["png", "jpg", "jpeg", "webp"], key="ucl_ocr_img")
    u_ocr = {}
    u_ocr_sig = "none"
    if u_img is not None:
        u_ocr_sig = f"{u_img.name}_{u_img.size}"
        u_ocr = parse_hkjc_screenshot(u_img)
        if "error" in u_ocr:
            st.error(u_ocr["error"])
        else:
            st.success("✅ 歐聯截圖識別成功！")

    uw_sig = f"{u_sig}_{u_ocr_sig}"
    uc_o1, uc_o2, uc_o3, uc_o4, uc_o5, uc_o6, uc_o7 = st.columns([1, 1, 1, 1.2, 1, 1, 1])
    uh_odd = uc_o1.number_input("主勝 (1)", min_value=1.01, value=float(u_ocr.get("home_odd", u_auto.get("home_odd") or 2.05)), step=0.05, key=f"ucl_h_{uw_sig}")
    ud_odd = uc_o2.number_input("和局 (X)", min_value=1.01, value=float(u_ocr.get("draw_odd", u_auto.get("draw_odd") or 3.50)), step=0.05, key=f"ucl_d_{uw_sig}")
    ua_odd = uc_o3.number_input("客勝 (2)", min_value=1.01, value=float(u_ocr.get("away_odd", u_auto.get("away_odd") or 3.30)), step=0.05, key=f"ucl_a_{uw_sig}")
    uhhad_opts = [-3, -2, -1, 1, 2, 3]
    def_uhhad_l = int(u_ocr.get("hhad_line", u_auto.get("hhad_line", -1)))
    if def_uhhad_l not in uhhad_opts:
        uhhad_opts = sorted(uhhad_opts + [def_uhhad_l])
    uhhad_l = uc_o4.selectbox("讓球主客和", uhhad_opts, index=uhhad_opts.index(def_uhhad_l), format_func=lambda x: f"主 [{x:+d}]", key=f"ucl_hhl_{uw_sig}")
    uhh_odd = uc_o5.number_input("讓球主勝", min_value=1.01, value=float(u_ocr.get("hh_odd", u_auto.get("hh_odd") or 3.80)), step=0.05, key=f"ucl_hh_{uw_sig}")
    uhd_odd = uc_o6.number_input("讓球和", min_value=1.01, value=float(u_ocr.get("hd_odd", u_auto.get("hd_odd") or 3.60)), step=0.05, key=f"ucl_hd_{uw_sig}")
    uha_odd = uc_o7.number_input("讓球客勝", min_value=1.01, value=float(u_ocr.get("ha_odd", u_auto.get("ha_odd") or 1.68)), step=0.05, key=f"ucl_ha_{uw_sig}")

    uah_c1, uah_c2, uah_c3 = st.columns(3)
    ah_opts_u = [-2.5, -2.25, -2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5]
    u_ocr_ahl = float(u_ocr.get("asian_line", u_auto.get("asian_line", -0.25)))
    if u_ocr_ahl not in ah_opts_u:
        ah_opts_u = sorted(ah_opts_u + [u_ocr_ahl])
    u_ah_line = uah_c1.selectbox("亞洲讓球盤口", ah_opts_u, index=ah_opts_u.index(u_ocr_ahl), key=f"ucl_ahl_{uw_sig}")
    u_h_ah = uah_c2.number_input("讓球主隊賠率", min_value=1.01, value=float(u_ocr.get("h_ah_odd", u_auto.get("h_ah_odd") or 1.88)), step=0.02, key=f"ucl_hah_{uw_sig}")
    u_a_ah = uah_c3.number_input("讓球客隊賠率", min_value=1.01, value=float(u_ocr.get("a_ah_odd", u_auto.get("a_ah_odd") or 1.96)), step=0.02, key=f"ucl_aah_{uw_sig}")

    ug1, ug2, ug3, ucor1, ucor2, ucor3 = st.columns(6)
    g_opts_u = [1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5]
    u_gl = float(u_ocr.get("goal_line", u_auto.get("goal_line", 2.5)))
    if u_gl not in g_opts_u:
        g_opts_u = sorted(g_opts_u + [u_gl])
    ug_line = ug1.selectbox("入球線", g_opts_u, index=g_opts_u.index(u_gl), key=f"ucl_gl_{uw_sig}")
    uo_odd = ug2.number_input(f"入球大 ({ug_line:g})", min_value=1.01, value=float(u_ocr.get("over_g_odd", u_auto.get("over_g_odd") or 1.80)), step=0.05, key=f"ucl_og_{uw_sig}")
    uu_odd = ug3.number_input(f"入球細 ({ug_line:g})", min_value=1.01, value=float(u_ocr.get("under_g_odd", u_auto.get("under_g_odd") or 1.95)), step=0.05, key=f"ucl_ug_{uw_sig}")

    c_opts_u = [7.5, 8.5, 9.5, 10.5, 11.5, 12.5]
    u_cl = float(u_ocr.get("corner_line", u_auto.get("corner_line", 9.5)))
    if u_cl not in c_opts_u:
        c_opts_u = sorted(c_opts_u + [u_cl])
    uc_line = ucor1.selectbox("角球線", c_opts_u, index=c_opts_u.index(u_cl), key=f"ucl_cl_{uw_sig}")
    uoc_odd = ucor2.number_input(f"角球大 ({uc_line:g})", min_value=1.01, value=float(u_ocr.get("over_c_odd", u_auto.get("over_c_odd") or 1.85)), step=0.05, key=f"ucl_oc_{uw_sig}")
    uuc_odd = ucor3.number_input(f"角球細 ({uc_line:g})", min_value=1.01, value=float(u_ocr.get("under_c_odd", u_auto.get("under_c_odd") or 1.85)), step=0.05, key=f"ucl_uc_{uw_sig}")

    u_ev_df, _, u_trig, u_tot_rec = build_full_market_ev_table(
        pred=u_pred, matrix=u_mat, w_mod=0.25, bankroll=u_bankroll,
        home_rest=u_h_rest, away_rest=u_a_rest,
        h_odd=uh_odd, d_odd=ud_odd, a_odd=ua_odd,
        hhad_line=uhhad_l, hh_odd=uhh_odd, hd_odd=uhd_odd, ha_odd=uha_odd,
        asian_line=u_ah_line, h_ah_odd=u_h_ah, a_ah_odd=u_a_ah,
        goal_line=ug_line, over_g_odd=uo_odd, under_g_odd=uu_odd,
        corner_line=uc_line, over_c_odd=uoc_odd, under_c_odd=uuc_odd,
        home_label=u_home, away_label=u_away, ou_mod_w=0.25,
        sharp_odds=u_sharp_payload if u_use_sharp else None,
    )

    if u_trig >= 2:
        st.warning(f"⚠️ 同場相關曝險提示：本場觸發 **{u_trig}** 項（合計 ${u_tot_rec:.0f}），建議總投入控制在 4%（**${u_bankroll*0.04:.0f}**）以內。")

    st.markdown("#### 📊 歐聯全玩法期望值總表")
    st.dataframe(u_ev_df, width="stretch", hide_index=True)


# ==============================================================================
# Tab 4 Fragment: 即時走地對局量化分析 (In-Play)
# ==============================================================================
@st.fragment
def render_tab_inplay():
    st.subheader("⚡ 即時走地對局量化分析（貝氏賽前先驗平滑 ＋ 紅牌人數修正）")
    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
    live_min = t_col1.slider("當前分鐘數", min_value=1, max_value=89, value=45, key="ip_min")
    cur_h_goals = t_col2.number_input("主隊入球", min_value=0, max_value=15, value=0, step=1, key="ip_hg")
    cur_a_goals = t_col3.number_input("客隊入球", min_value=0, max_value=15, value=0, step=1, key="ip_ag")
    h_poss = t_col4.slider("主隊控球率 (%)", min_value=10, max_value=90, value=55, key="ip_poss")

    pr1, pr2, pr3, pr4 = st.columns(4)
    pre_lam_h = pr1.number_input("賽前主隊先驗 λ_H", min_value=0.2, max_value=5.0, value=1.45, step=0.1, key="ip_plh")
    pre_lam_a = pr2.number_input("賽前客隊先驗 λ_A", min_value=0.2, max_value=5.0, value=1.15, step=0.1, key="ip_pla")
    h_red = pr3.number_input("主隊紅牌", min_value=0, max_value=4, value=0, step=1, key="ip_hred")
    a_red = pr4.number_input("客隊紅牌", min_value=0, max_value=4, value=0, step=1, key="ip_ared")

    st.divider()
    stat_h, stat_a = st.columns(2)
    with stat_h:
        st.markdown("### 🏠 主隊實時數據")
        sh1, sh2, sh3 = st.columns(3)
        h_shots = sh1.number_input("主 射門", min_value=0, max_value=50, value=8, step=1, key="ip_hs")
        h_sot = sh2.number_input("主 射正", min_value=0, max_value=30, value=3, step=1, key="ip_hsot")
        h_cor = sh3.number_input("主 角球", min_value=0, max_value=25, value=4, step=1, key="ip_hcor")
        sh4, sh5, sh6 = st.columns(3)
        h_att = sh4.number_input("主 進攻", min_value=0, max_value=200, value=52, step=1, key="ip_hatt")
        h_dang = sh5.number_input("主 危險進攻", min_value=0, max_value=150, value=28, step=1, key="ip_hdang")
        h_big = sh6.number_input("主 重大機會", min_value=0, max_value=15, value=2, step=1, key="ip_hbig")

    with stat_a:
        st.markdown("### ✈️ 客隊實時數據")
        sa1, sa2, sa3 = st.columns(3)
        a_shots = sa1.number_input("客 射門", min_value=0, max_value=50, value=3, step=1, key="ip_as")
        a_sot = sa2.number_input("客 射正", min_value=0, max_value=30, value=1, step=1, key="ip_asot")
        a_cor = sa3.number_input("客 角球", min_value=0, max_value=25, value=1, step=1, key="ip_acor")
        sa4, sa5, sa6 = st.columns(3)
        a_att = sa4.number_input("客 進攻", min_value=0, max_value=200, value=35, step=1, key="ip_aatt")
        a_dang = sa5.number_input("客 危險進攻", min_value=0, max_value=150, value=12, step=1, key="ip_adang")
        a_big = sa6.number_input("客 重大機會", min_value=0, max_value=15, value=0, step=1, key="ip_abig")

    live_res = analyze_in_play_match(
        minute=live_min, h_goals=cur_h_goals, a_goals=cur_a_goals, h_poss=h_poss,
        h_shots=h_shots, a_shots=a_shots, h_sot=h_sot, a_sot=a_sot,
        h_corners=h_cor, a_corners=a_cor, h_attacks=h_att, a_attacks=a_att,
        h_dangerous=h_dang, a_dangerous=a_dang, h_big_chances=h_big, a_big_chances=a_big,
        pre_lam_h=pre_lam_h, pre_lam_a=pre_lam_a, h_red_cards=h_red, a_red_cards=a_red,
    )

    st.divider()
    lm1, lm2, lm3, lm4 = st.columns(4)
    lm1.metric("Live xG", f"{live_res['live_xg_h']} vs {live_res['live_xg_a']}", delta=f"比數 {cur_h_goals}-{cur_a_goals}")
    lm2.metric("動能支配比", f"{live_res['h_dom_pct']}% vs {live_res['a_dom_pct']}%")
    lm3.metric(f"剩餘 {90 - live_min} 分鐘預期再入球", f"{live_res['rem_total_goals']} 球", delta=f"再入1球 {live_res['p_rem_over_05']*100:.1f}%")
    lm4.metric("預計全場總角球", f"{live_res['total_exp_corners']} 球", delta=f"剩餘 +{live_res['rem_corners']}")

    for sig in live_res["signals"]:
        st.success(sig)

    live_table = pd.DataFrame([
        {"預測項目": "最終主勝 (1)", "機率": f"{live_res['p_final_h']*100:.1f}%", "公平賠率": f"{(1/live_res['p_final_h']):.2f}" if live_res["p_final_h"] > 0.01 else "-"},
        {"預測項目": "最終和局 (X)", "機率": f"{live_res['p_final_d']*100:.1f}%", "公平賠率": f"{(1/live_res['p_final_d']):.2f}" if live_res["p_final_d"] > 0.01 else "-"},
        {"預測項目": "最終客勝 (2)", "機率": f"{live_res['p_final_a']*100:.1f}%", "公平賠率": f"{(1/live_res['p_final_a']):.2f}" if live_res["p_final_a"] > 0.01 else "-"},
        {"預測項目": f"走地大 {cur_h_goals + cur_a_goals + 0.5} 球", "機率": f"{live_res['p_rem_over_05']*100:.1f}%", "公平賠率": f"{(1/live_res['p_rem_over_05']):.2f}" if live_res["p_rem_over_05"] > 0.01 else "-"},
        {"預測項目": f"走地大 {cur_h_goals + cur_a_goals + 1.5} 球", "機率": f"{live_res['p_rem_over_15']*100:.1f}%", "公平賠率": f"{(1/live_res['p_rem_over_15']):.2f}" if live_res["p_rem_over_15"] > 0.01 else "-"},
    ])
    st.dataframe(live_table, width="stretch", hide_index=True)


# ==============================================================================
# Tab 5 Fragment: HKJC 模擬買波、角球自動派彩與 CLV / 回撤風控面板
# ==============================================================================
@st.fragment
def render_tab_ledger():
    st.subheader("📝 模擬買波落注台、自動派彩（含角球大細）與 CLV 風控儀表板")

    bets_df = get_persistent_sim_bets()
    top_c1, top_c2, top_c3, top_c4 = st.columns([1.2, 1.3, 1.1, 1.0], vertical_alignment="bottom")
    init_bankroll = top_c1.number_input("模擬起始總本金 (HKD)", min_value=500, value=10000, step=1000, key="sim_init_br")

    with top_c2:
        if st.button("🔄 自動核對賽果＋角球並結算", width="stretch", key="sim_auto_settle_btn"):
            with st.spinner("正在向 ESPN 查詢最新完賽比數與角球統計..."):
                n_settled, settle_logs = auto_settle_pending_bets()
            if n_settled > 0:
                bets_df = load_all_sim_bets()
                st.session_state["sim_bets_backup"] = bets_df.copy()
                st.success(f"✅ 已自動完成結算 **{n_settled}** 張注單！")
            else:
                st.warning("未有注單完成自動結算，明細如下：")
            for msg in settle_logs:
                st.caption(msg)

    with top_c3:
        if st.button("☁️ 從雲端拉取帳本", width="stretch", key="sim_pull_cloud_btn"):
            ok_pull, pull_msg = sync_ledger_from_github()
            if ok_pull:
                bets_df = load_all_sim_bets()
                st.session_state["sim_bets_backup"] = bets_df.copy()
                st.session_state["sim_intentionally_empty"] = bets_df.empty
                st.success(f"✅ {pull_msg}")
                st.rerun(scope="fragment")
            else:
                st.error(pull_msg)

    with top_c4:
        if not bets_df.empty:
            csv_bytes = bets_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 匯出 CSV",
                data=csv_bytes,
                file_name=f"hkjc_sim_bets_{now_hk():%Y%m%d}.csv",
                mime="text/csv",
                width="stretch",
                key="sim_export_csv",
            )

    sync_info = get_last_sync_status()
    if sync_info["configured"] and not sync_info["ok"]:
        st.error(sync_info["message"])

    stats = compute_ledger_analytics(bets_df, init_bankroll=init_bankroll)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("模擬總資金", f"${stats['cur_balance']:,.1f}", delta=f"{stats['total_pnl']:+,.1f}")
    k2.metric("已結算投入", f"${stats['total_staked']:,.0f}", delta=f"待開獎 ${stats['pending_stake']:,.0f}")
    k3.metric("總回報率 ROI", f"{stats['roi_pct']:+.2f}%", delta=f"{stats['settled_cnt']} 注")
    k4.metric("命中率", f"{stats['win_rate']:.1f}%", delta=f"{stats['won_cnt']}/{stats['valid_cnt']}")
    k5.metric("平均 CLV", f"{stats['avg_clv_pct']:+.2f}%" if stats["clv_cnt"] > 0 else "-", delta=f"已記錄 {stats['clv_cnt']} 注")
    k6.metric("最大回撤 MDD", f"-{stats['max_dd_pct']:.1f}%", delta=f"-${stats['max_dd_hkd']:,.0f}")

    st.divider()
    st.markdown("### 🎫 新增模擬買波注單")

    sched_all = load_scheduled_matches()
    mode_options = ["從資料庫待開賽賽程挑選", "手動輸入自訂賽事"]
    entry_mode = st.segmented_control("選擇賽事來源", mode_options, default=mode_options[0], key="sim_entry_mode")

    if entry_mode == mode_options[0] and not sched_all.empty:
        fix_labels = [
            f"{format_hk_kickoff(r.get('kickoff_hk', ''), fallback_date=str(r['date']))} HKT | [{r['league']}] {r['home_team']} vs {r['away_team']}"
            for _, r in sched_all.iterrows()
        ]
        sel_fix = st.selectbox("選擇待開賽場次（香港時間 HKT）", fix_labels, key="sim_sched_pick")
        picked_row = sched_all.iloc[fix_labels.index(sel_fix)]
        s_date, s_league, s_home, s_away = str(picked_row["date"]), str(picked_row["league"]), str(picked_row["home_team"]), str(picked_row["away_team"])
    else:
        mc1, mc2, mc3, mc4 = st.columns([1.2, 1.5, 1.8, 1.8])
        s_date = mc1.text_input("比賽日期 (香港時間 DD/MM/YYYY)", value=now_hk().strftime("%d/%m/%Y"), key="sim_m_date")
        s_league = mc2.selectbox("聯賽 / 盃賽", list(LEAGUE_MOD_WEIGHTS.keys()) + ["UEFA-Champions-League", "其他盃賽/國際賽"], key="sim_m_lg")
        s_home = mc3.text_input("主隊名稱", value="Arsenal", key="sim_m_home")
        s_away = mc4.text_input("客隊名稱", value="Chelsea", key="sim_m_away")

    sim_hkjc = find_hkjc_match_odds(s_home, s_away, get_cached_hkjc_live_pool())
    if sim_hkjc:
        st.caption(f"🟢 已匹配 HKJC 即時賠率：**{sim_hkjc.get('hkjc_label')}**")

    bc1, bc2, bc3, bc4 = st.columns([1.5, 1.8, 1.1, 1.1])
    s_mkt = bc1.selectbox("足智彩玩法類別", MARKET_TYPES, key="sim_mkt_type")

    if s_mkt == "主客和 (HAD)":
        s_sel = bc2.selectbox("投注選項", [f"主勝 ({s_home})", "和局 (Draw)", f"客勝 ({s_away})"], key=f"sim_sel_had_{s_home}_{s_away}")
        s_line = bc3.number_input("盤口 (填 0)", value=0.0, step=0.5, disabled=True, key="sim_line_had")
    elif s_mkt == "讓球主客和 (HHAD)":
        hhad_opts_s = [-3, -2, -1, 1, 2, 3]
        def_s_hhad = int(sim_hkjc.get("hhad_line", -1)) if sim_hkjc else -1
        if def_s_hhad not in hhad_opts_s:
            hhad_opts_s = sorted(hhad_opts_s + [def_s_hhad])
        s_line = float(bc3.selectbox("主隊讓球", hhad_opts_s, index=hhad_opts_s.index(def_s_hhad), key=f"sim_line_hhad_{s_home}_{s_away}"))
        s_sel = bc2.selectbox("投注選項", [f"讓球[{int(s_line):+d}] 主勝 ({s_home})", f"讓球[{int(s_line):+d}] 和", f"讓球[{int(s_line):+d}] 客勝 ({s_away})"], key=f"sim_sel_hhad_{s_home}_{s_away}_{s_line}")
    elif s_mkt == "亞洲讓球 (HDC)":
        ah_list_s = [-2.5, -2.25, -2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5]
        def_s_ah = float(sim_hkjc.get("asian_line", -0.25)) if sim_hkjc else -0.25
        if def_s_ah not in ah_list_s:
            ah_list_s = sorted(ah_list_s + [def_s_ah])
        s_line = float(bc3.selectbox("主隊讓球盤口", ah_list_s, index=ah_list_s.index(def_s_ah), key=f"sim_line_hdc_{s_home}_{s_away}"))
        s_sel = bc2.selectbox("投注選項", [f"主隊 {s_home} ({s_line:+g})", f"客隊 {s_away} ({-s_line:+g})"], key=f"sim_sel_hdc_{s_home}_{s_away}_{s_line}")
    elif s_mkt == "入球大細 (HiLo)":
        g_list_s = [1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5]
        def_s_gl = float(sim_hkjc.get("goal_line", 2.5)) if sim_hkjc else 2.5
        if def_s_gl not in g_list_s:
            g_list_s = sorted(g_list_s + [def_s_gl])
        s_line = float(bc3.selectbox("入球線", g_list_s, index=g_list_s.index(def_s_gl), key=f"sim_line_hilo_{s_home}_{s_away}"))
        s_sel = bc2.selectbox("投注選項", [f"入球大 ({s_line:g})", f"入球細 ({s_line:g})"], key=f"sim_sel_hilo_{s_home}_{s_away}_{s_line}")
    elif s_mkt == "角球大細 (Corners)":
        c_list_s = [7.5, 8.5, 9.5, 10.5, 11.5, 12.5]
        def_s_cl = float(sim_hkjc.get("corner_line", 9.5)) if sim_hkjc else 9.5
        if def_s_cl not in c_list_s:
            c_list_s = sorted(c_list_s + [def_s_cl])
        s_line = float(bc3.selectbox("角球線", c_list_s, index=c_list_s.index(def_s_cl), key=f"sim_line_cor_{s_home}_{s_away}"))
        s_sel = bc2.selectbox("投注選項", [f"角球大 ({s_line:g})", f"角球細 ({s_line:g})"], key=f"sim_sel_cor_{s_home}_{s_away}_{s_line}")
    else:
        s_line = bc3.number_input("盤口數值", value=0.0, step=0.5, key="sim_line_other")
        s_sel = bc2.text_input("具體選項", value="2-1", key="sim_sel_other")

    default_sim_odd = 1.90
    if sim_hkjc:
        if s_mkt == "主客和 (HAD)":
            default_sim_odd = sim_hkjc.get("home_odd" if "主勝" in s_sel else ("draw_odd" if "和局" in s_sel else "away_odd")) or 1.90
        elif s_mkt == "讓球主客和 (HHAD)":
            default_sim_odd = sim_hkjc.get("hh_odd" if "主勝" in s_sel else ("hd_odd" if "和" in s_sel else "ha_odd")) or 1.90
        elif s_mkt == "亞洲讓球 (HDC)":
            default_sim_odd = sim_hkjc.get("h_ah_odd" if s_sel.startswith("主") else "a_ah_odd") or 1.90
        elif s_mkt == "入球大細 (HiLo)":
            default_sim_odd = sim_hkjc.get("over_g_odd" if "大" in s_sel else "under_g_odd") or 1.90
        elif s_mkt == "角球大細 (Corners)":
            default_sim_odd = sim_hkjc.get("over_c_odd" if "大" in s_sel else "under_c_odd") or 1.90

    s_odds = bc4.number_input(
        "HKJC 買入賠率", min_value=1.01, value=max(1.01, float(default_sim_odd or 1.90)), step=0.05,
        key=f"sim_odds_{s_home}_{s_away}_{s_mkt}_{s_sel}",
    )

    auto_mod_p, est_ev = 0.0, 0.0
    try:
        ucl_ref = load_ucl_model()
        if s_league == "UEFA-Champions-League" and s_home in ucl_ref.team_to_league and s_away in ucl_ref.team_to_league:
            p_res = ucl_ref.predict_ucl_match(s_home, s_away)
        elif s_league in ucl_ref.league_models:
            p_res = ucl_ref.league_models[s_league].predict_match(s_home, s_away)
        else:
            p_res = None

        if p_res is not None:
            mat_s = p_res["matrix"]
            if s_mkt == "主客和 (HAD)":
                auto_mod_p = p_res["prob_home"] if "主勝" in s_sel else (p_res["prob_draw"] if "和局" in s_sel else p_res["prob_away"])
                est_ev = (auto_mod_p * s_odds - 1.0) * 100.0
            elif s_mkt == "讓球主客和 (HHAD)":
                hh_p = PoissonMatchPredictor.evaluate_hhad_probs(mat_s, int(round(s_line)))
                auto_mod_p = hh_p["讓球主勝"] if "主勝" in s_sel else (hh_p["讓球和"] if "和" in s_sel else hh_p["讓球客勝"])
                est_ev = (auto_mod_p * s_odds - 1.0) * 100.0
            elif s_mkt == "亞洲讓球 (HDC)":
                side_s = "home" if s_sel.startswith("主") else "away"
                ah_r = PoissonMatchPredictor.evaluate_asian_handicap_ev(mat_s, s_line, s_odds, side_s)
                auto_mod_p, est_ev = ah_r["eff_win_prob"], ah_r["ev"] * 100.0
            elif s_mkt == "入球大細 (HiLo)":
                side_ou = "over" if "大" in s_sel else "under"
                ou_r = PoissonMatchPredictor.evaluate_ou_ev(mat_s, s_line, s_odds, s_odds, side_ou, mod_w=None)
                auto_mod_p, est_ev = ou_r["eff_win_prob"], ou_r["ev"] * 100.0
            elif s_mkt == "角球大細 (Corners)":
                pc = PoissonMatchPredictor.calc_corner_over_prob(p_res["exp_total_corners"], s_line)
                auto_mod_p = pc if "大" in s_sel else (1.0 - pc)
                est_ev = (auto_mod_p * s_odds - 1.0) * 100.0
    except Exception:
        auto_mod_p, est_ev = 0.0, 0.0

    is_wl = (s_league, s_mkt) in PROFITABLE_MARKETS
    kelly_rec_amt = 0.0
    if est_ev > 1.5 and s_odds > 1.01:
        q_f = min(0.03, ((est_ev / 100.0) / (s_odds - 1.0)) * 0.25)
        kelly_rec_amt = round(stats["cur_balance"] * q_f * (1.0 if is_wl else 0.4), -1)

    sc1, sc2, sc3 = st.columns([1.2, 2.3, 1.2], vertical_alignment="bottom")
    default_stake = max(50.0, kelly_rec_amt) if kelly_rec_amt >= 50.0 else 200.0
    s_stake = sc1.number_input("模擬投注金額 (HKD)", min_value=10.0, value=float(default_stake), step=50.0, key="sim_stake")
    s_notes = sc2.text_input("買波筆記", value="", placeholder="例如：白名單 +EV / 銳盤錯價", key="sim_notes")

    with sc3:
        if st.button("✅ 確認模擬落注", type="primary", width="stretch", key="sim_submit_btn"):
            add_sim_bet(
                match_date=s_date, league=s_league, home_team=s_home, away_team=s_away,
                market_type=s_mkt, selection=s_sel, line=s_line, odds=s_odds, stake=s_stake,
                model_prob=round(auto_mod_p * 100, 1), ev_pct=round(est_ev, 2),
                is_whitelist=is_wl, notes=s_notes,
            )
            st.session_state["sim_intentionally_empty"] = False
            st.session_state["sim_bets_backup"] = load_all_sim_bets()
            st.success(f"🎉 已記錄：{s_home} vs {s_away}｜{s_sel} @ {s_odds:.2f} (${s_stake:.0f})")
            st.rerun(scope="fragment")

    st.divider()

    if not stats["curve_df"].empty:
        st.markdown("### 📈 實際模擬資金 vs 模型預期資金曲線（區分實力與運氣）")
        st.caption(f"累計實際淨利 **${stats['total_pnl']:+,.1f}** vs 累計模型預期淨利 **${stats['expected_pnl']:+,.1f}**")
        st.line_chart(stats["curve_df"])

    st.markdown("### 📋 模擬買波歷史注單總表")
    if bets_df.empty:
        st.info("目前尚未有任何模擬買波記錄，可於上方落注台或 Tab 1 每日雷達一鍵新增！")
    else:
        filter_status = st.selectbox("篩選注單狀態", ["全部注單"] + STATUS_OPTIONS, key="sim_filter_status")
        disp_df = bets_df if filter_status == "全部注單" else bets_df[bets_df["status"] == filter_status]
        clv_col = disp_df["clv_pct"].map(lambda x: f"{x:+.2f}%" if pd.notna(x) and x != 0 else "-") if "clv_pct" in disp_df.columns else "-"

        show_cols = pd.DataFrame({
            "ID": disp_df["bet_id"],
            "比賽日期": disp_df["match_date"],
            "聯賽": disp_df["league"],
            "對陣": disp_df["home_team"] + " vs " + disp_df["away_team"],
            "玩法": disp_df["market_type"],
            "選項": disp_df["selection"],
            "買入賠率": disp_df["odds"].map(lambda x: f"{x:.2f}"),
            "CLV": clv_col,
            "注碼": disp_df["stake"].map(lambda x: f"${x:,.0f}"),
            "預估EV": disp_df["ev_pct"].map(lambda x: f"{x:+.1f}%"),
            "完場比數": disp_df["result_score"],
            "狀態": disp_df["status"],
            "淨盈虧": disp_df["pnl"].map(lambda x: f"${x:+,.1f}"),
        })
        st.dataframe(show_cols, width="stretch", hide_index=True)

        with st.expander("🛠️ 手動結算 / 補填收盤賠率 (計算 CLV) / 刪除注單", expanded=True):
            act_c1, act_c2, act_c3, act_c4, act_c5, act_c6 = st.columns([1.0, 1.4, 1.0, 1.0, 1.0, 0.9], vertical_alignment="bottom")
            bet_ids = bets_df["bet_id"].tolist()
            target_id = act_c1.selectbox("注單 ID", bet_ids, key="sim_edit_id")
            new_st = act_c2.selectbox("結算結果", STATUS_OPTIONS, index=1, key="sim_edit_status")
            sc_txt = act_c3.text_input("比數/角球", placeholder="2-1", key="sim_edit_score")
            close_odd_in = act_c4.number_input("收盤賠率(CLV)", min_value=0.0, value=0.0, step=0.02, key="sim_edit_close")
            with act_c5:
                if st.button("💾 更新", width="stretch", key="sim_save_settle"):
                    settle_bet_manual(int(target_id), new_st, sc_txt, closing_odds=(close_odd_in if close_odd_in > 1.0 else None))
                    st.session_state["sim_bets_backup"] = load_all_sim_bets()
                    st.success(f"注單 #{target_id} 已更新！")
                    st.rerun(scope="fragment")
            with act_c6:
                if st.button("🗑️ 刪除", width="stretch", key="sim_del_btn"):
                    delete_sim_bet(int(target_id))
                    latest_df = load_all_sim_bets()
                    st.session_state["sim_bets_backup"] = latest_df
                    st.session_state["sim_intentionally_empty"] = latest_df.empty
                    st.rerun(scope="fragment")

    with st.expander("📤 從 CSV 備份檔匯入還原買波記錄"):
        up_csv = st.file_uploader("上傳先前匯出的 `hkjc_sim_bets_*.csv`", type=["csv"], key="sim_import_csv_file")
        if up_csv is not None:
            if st.button("確認匯入 CSV 記錄", key="sim_confirm_import"):
                try:
                    n_imp = import_sim_bets_csv(up_csv)
                    st.session_state["sim_intentionally_empty"] = False
                    st.session_state["sim_bets_backup"] = load_all_sim_bets()
                    st.success(f"✅ 已匯入 **{n_imp}** 筆歷史記錄！")
                    st.rerun(scope="fragment")
                except Exception as e:
                    st.error(f"匯入失敗：{e}")


tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 每日 +EV 雷達",
    "🧮 全玩法計算器",
    "🏆 歐聯戰情室",
    "⚡ 即時走地",
    "📝 模擬帳本",
])

with tab1:
    render_tab_schedule()
with tab2:
    render_tab_domestic()
with tab3:
    render_tab_ucl()
with tab4:
    render_tab_inplay()
with tab5:
    render_tab_ledger()
