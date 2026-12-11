import base64
import io
import json
import os
import sqlite3
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import streamlit as st
except Exception:
    st = None

try:
    from config import ESPN_LEAGUES, LEDGER_DB_PATH, now_hk
    from team_utils import team_names_match
except ImportError:
    from src.config import ESPN_LEAGUES, LEDGER_DB_PATH, now_hk
    from src.team_utils import team_names_match

GITHUB_CSV_PATH = "data/sim_bets.csv"
GITHUB_DATA_BRANCH = "sim-ledger-data"
DEFAULT_REPO = "aaronli27/Football"

STATUS_OPTIONS = [
    "待開獎 (Pending)",
    "全贏 (Won)",
    "贏半 (Half Won)",
    "走盤/退本 (Push)",
    "輸半 (Half Lost)",
    "全輸 (Lost)",
]

MARKET_TYPES = [
    "主客和 (HAD)",
    "讓球主客和 (HHAD)",
    "亞洲讓球 (HDC)",
    "入球大細 (HiLo)",
    "角球大細 (Corners)",
    "波膽 (CRS)",
    "晉級隊伍 (To Qualify)",
    "過關 / 混合過關 (All-Up)",
]

ESPN_LEAGUE_SLUGS = dict(ESPN_LEAGUES)

_CLOUD_HYDRATED = False
_LAST_SYNC_STATUS = {"configured": False, "ok": True, "message": "未設定 GITHUB_TOKEN，僅儲存於本機 SQLite。"}


def get_last_sync_status() -> dict:
    return dict(_LAST_SYNC_STATUS)


def _get_github_config() -> tuple[str, str]:
    token = os.environ.get("GITHUB_TOKEN", "")
    repo = os.environ.get("GITHUB_REPO", DEFAULT_REPO)
    if st is not None:
        try:
            if "GITHUB_TOKEN" in st.secrets:
                token = str(st.secrets["GITHUB_TOKEN"]).strip()
            if "GITHUB_REPO" in st.secrets:
                repo = str(st.secrets["GITHUB_REPO"]).strip()
        except Exception:
            pass
    return token, repo


def _gh_request(url: str, token: str, method: str = "GET", payload: dict = None) -> tuple[int, dict]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "HKJC-Sim-Ledger",
    }
    data_bytes = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data_bytes, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, {}
    except Exception:
        return 0, {}


def _ensure_data_branch(token: str, repo: str) -> str:
    ref_url = f"https://api.github.com/repos/{repo}/git/ref/heads/{GITHUB_DATA_BRANCH}"
    st_code, _ = _gh_request(ref_url, token)
    if st_code == 200:
        return GITHUB_DATA_BRANCH

    main_url = f"https://api.github.com/repos/{repo}/git/ref/heads/main"
    m_code, m_data = _gh_request(main_url, token)
    sha = m_data.get("object", {}).get("sha")
    if m_code == 200 and sha:
        create_url = f"https://api.github.com/repos/{repo}/git/refs"
        c_code, _ = _gh_request(
            create_url,
            token,
            method="POST",
            payload={"ref": f"refs/heads/{GITHUB_DATA_BRANCH}", "sha": sha},
        )
        if c_code in (200, 201):
            return GITHUB_DATA_BRANCH
    return "main"


def _github_get_file_with_status(token: str, repo: str, path: str, branch: str) -> tuple:
    url = f"https://api.github.com/repos/{repo}/contents/{path}?ref={branch}"
    st_code, data = _gh_request(url, token)
    if st_code == 200 and data.get("content"):
        try:
            content = base64.b64decode(data["content"]).decode("utf-8-sig")
            return st_code, content, data.get("sha")
        except Exception:
            return st_code, None, None
    return st_code, None, None


def _github_get_file(token: str, repo: str, path: str, branch: str) -> tuple:
    _, content, sha = _github_get_file_with_status(token, repo, path, branch)
    return content, sha


def _github_put_file(token: str, repo: str, path: str, csv_text: str, message: str) -> tuple[bool, int]:
    branch = _ensure_data_branch(token, repo)
    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    encoded = base64.b64encode(csv_text.encode("utf-8-sig")).decode("ascii")
    last_code = 0
    for _ in range(2):
        _, sha = _github_get_file(token, repo, path, branch)
        payload = {"message": message, "content": encoded, "branch": branch}
        if sha:
            payload["sha"] = sha
        st_code, _ = _gh_request(url, token, method="PUT", payload=payload)
        last_code = st_code
        if st_code in (200, 201):
            return True, st_code
        if st_code == 409:
            continue
        return False, st_code
    return False, last_code


def _sync_db_to_github(action_note: str = "update sim bets", db_path: Path = None) -> bool:
    global _LAST_SYNC_STATUS
    target_db = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    token, repo = _get_github_config()
    if not token:
        _LAST_SYNC_STATUS = {"configured": False, "ok": True, "message": "未設定 GITHUB_TOKEN，僅儲存於本機 SQLite。"}
        return False
    try:
        conn = sqlite3.connect(target_db)
        df = pd.read_sql_query("SELECT * FROM sim_bets ORDER BY bet_id ASC", conn)
        conn.close()
        csv_text = df.to_csv(index=False)
        ok, code = _github_put_file(token, repo, GITHUB_CSV_PATH, csv_text, f"chore(sim): {action_note}")
        if ok:
            _LAST_SYNC_STATUS = {
                "configured": True,
                "ok": True,
                "message": f"已於 {now_hk():%H:%M:%S} HKT 同步至 GitHub ({GITHUB_DATA_BRANCH})。",
            }
        else:
            _LAST_SYNC_STATUS = {
                "configured": True,
                "ok": False,
                "message": f"GitHub 雲端備份失敗（HTTP {code}），請檢查 GITHUB_TOKEN 權限或稍後重試。",
            }
        return ok
    except Exception as e:
        _LAST_SYNC_STATUS = {
            "configured": True,
            "ok": False,
            "message": f"GitHub 雲端備份例外：{e}",
        }
        return False


def _is_default_ledger_db(db_path: Path = None) -> bool:
    if db_path is None:
        return True
    try:
        return Path(db_path).resolve() == LEDGER_DB_PATH.resolve()
    except Exception:
        return False


def _hydrate_db_from_github_if_needed(db_path: Path = None, force: bool = False) -> tuple[bool, str]:
    global _CLOUD_HYDRATED, _LAST_SYNC_STATUS
    if not _is_default_ledger_db(db_path):
        return False, "非預設帳本資料庫，略過雲端同步。"
    if _CLOUD_HYDRATED and not force:
        return True, _LAST_SYNC_STATUS.get("message", "")

    token, repo = _get_github_config()
    if not token:
        _LAST_SYNC_STATUS = {"configured": False, "ok": True, "message": "未設定 GITHUB_TOKEN，僅儲存於本機 SQLite。"}
        return False, _LAST_SYNC_STATUS["message"]

    conn = sqlite3.connect(LEDGER_DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM sim_bets")
    local_count = cur.fetchone()[0]
    conn.close()
    if local_count > 0 and not force:
        _CLOUD_HYDRATED = True
        if not _LAST_SYNC_STATUS.get("configured"):
            _LAST_SYNC_STATUS = {
                "configured": True,
                "ok": True,
                "message": f"已連線 GitHub 雲端備份（本機已有 {local_count} 筆注單）。",
            }
        return True, _LAST_SYNC_STATUS["message"]

    st_code, csv_text, _ = _github_get_file_with_status(token, repo, GITHUB_CSV_PATH, GITHUB_DATA_BRANCH)
    used_branch = GITHUB_DATA_BRANCH
    if not csv_text and st_code in (404, 0):
        st2, csv2, _ = _github_get_file_with_status(token, repo, GITHUB_CSV_PATH, "main")
        if csv2:
            st_code, csv_text, used_branch = st2, csv2, "main"

    if not csv_text or not csv_text.strip():
        if st_code == 404:
            # 雲端尚未建立備份檔，標記已完成初始化；若之後新增注單會自動建立
            _CLOUD_HYDRATED = True
            _LAST_SYNC_STATUS = {
                "configured": True,
                "ok": True,
                "message": f"已連線 GitHub ({GITHUB_DATA_BRANCH})，雲端尚無歷史備份檔。",
            }
            return True, _LAST_SYNC_STATUS["message"]
        # 網路錯誤或權限錯誤時不鎖死 _CLOUD_HYDRATED，允許下次重試
        _LAST_SYNC_STATUS = {
            "configured": True,
            "ok": False,
            "message": f"無法從 GitHub 讀取帳本（HTTP {st_code}），請檢查 GITHUB_TOKEN 權限或稍後重試。",
        }
        return False, _LAST_SYNC_STATUS["message"]

    try:
        df = pd.read_csv(io.StringIO(csv_text), keep_default_na=False)
        # 清除可能殘留的 UTF-8 BOM 欄位名
        df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]
        if df.empty:
            _CLOUD_HYDRATED = True
            _LAST_SYNC_STATUS = {
                "configured": True,
                "ok": True,
                "message": f"已連線 GitHub ({used_branch})，目前帳本為 0 筆。",
            }
            return True, _LAST_SYNC_STATUS["message"]
        # 先標記已還原再呼叫 restore，避免任何遞迴呼叫 init_sim_db
        _CLOUD_HYDRATED = True
        restored = restore_sim_bets_dataframe(df, sync_github=False, replace=force)
        _LAST_SYNC_STATUS = {
            "configured": True,
            "ok": True,
            "message": f"已從 GitHub ({used_branch}) 還原 {restored} 筆歷史注單。",
        }
        return True, _LAST_SYNC_STATUS["message"]
    except Exception as e:
        _CLOUD_HYDRATED = False
        _LAST_SYNC_STATUS = {
            "configured": True,
            "ok": False,
            "message": f"從 GitHub 還原帳本失敗：{e}",
        }
        return False, _LAST_SYNC_STATUS["message"]


def sync_ledger_from_github() -> tuple[bool, str]:
    """強制從 GitHub sim-ledger-data 分支拉取最新帳本覆寫本機快取（跨裝置同步或接收自動結算）。"""
    init_sim_db(hydrate=False)
    return _hydrate_db_from_github_if_needed(force=True)


def init_sim_db(db_path: Path = None, hydrate: bool = True):
    target_db = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    target_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target_db)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sim_bets (
            bet_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            match_date TEXT NOT NULL,
            league TEXT NOT NULL,
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            market_type TEXT NOT NULL,
            selection TEXT NOT NULL,
            line REAL DEFAULT 0.0,
            odds REAL NOT NULL,
            stake REAL NOT NULL,
            model_prob REAL DEFAULT 0.0,
            ev_pct REAL DEFAULT 0.0,
            is_whitelist INTEGER DEFAULT 0,
            status TEXT DEFAULT '待開獎 (Pending)',
            result_score TEXT DEFAULT '',
            pnl REAL DEFAULT 0.0,
            notes TEXT DEFAULT '',
            closing_odds REAL DEFAULT 0.0,
            clv_pct REAL DEFAULT 0.0
        )
    """)
    cols = {r[1] for r in cur.execute("PRAGMA table_info(sim_bets)").fetchall()}
    if "closing_odds" not in cols:
        cur.execute("ALTER TABLE sim_bets ADD COLUMN closing_odds REAL DEFAULT 0.0")
    if "clv_pct" not in cols:
        cur.execute("ALTER TABLE sim_bets ADD COLUMN clv_pct REAL DEFAULT 0.0")
    conn.commit()
    conn.close()
    if hydrate:
        _hydrate_db_from_github_if_needed(db_path=db_path)


def calc_hkjc_pnl(status: str, stake: float, odds: float) -> float:
    if status == "全贏 (Won)":
        return round(stake * (odds - 1.0), 2)
    elif status == "贏半 (Half Won)":
        return round(stake * (odds - 1.0) * 0.5, 2)
    elif status == "走盤/退本 (Push)":
        return 0.0
    elif status == "輸半 (Half Lost)":
        return round(-stake * 0.5, 2)
    elif status == "全輸 (Lost)":
        return round(-stake, 2)
    return 0.0


def calc_clv_pct(bet_odds: float, closing_odds: float) -> float:
    if closing_odds and closing_odds > 1.0 and bet_odds and bet_odds > 1.0:
        return round(((float(bet_odds) / float(closing_odds)) - 1.0) * 100.0, 2)
    return 0.0


def add_sim_bet(
    match_date: str,
    league: str,
    home_team: str,
    away_team: str,
    market_type: str,
    selection: str,
    line: float,
    odds: float,
    stake: float,
    model_prob: float = 0.0,
    ev_pct: float = 0.0,
    is_whitelist: bool = False,
    notes: str = "",
    closing_odds: float = 0.0,
    db_path: Path = None,
    sync_github: bool = True,
):
    target_db = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    init_sim_db(target_db)
    conn = sqlite3.connect(target_db)
    cur = conn.cursor()
    created_at = now_hk().strftime("%Y-%m-%d %H:%M")
    clv_val = calc_clv_pct(odds, closing_odds)
    cur.execute(
        """
        INSERT INTO sim_bets (
            created_at, match_date, league, home_team, away_team,
            market_type, selection, line, odds, stake,
            model_prob, ev_pct, is_whitelist, status, result_score, pnl, notes,
            closing_odds, clv_pct
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '待開獎 (Pending)', '', 0.0, ?, ?, ?)
        """,
        (
            created_at,
            match_date,
            league,
            home_team,
            away_team,
            market_type,
            selection,
            float(line),
            float(odds),
            float(stake),
            float(model_prob),
            float(ev_pct),
            1 if is_whitelist else 0,
            notes,
            float(closing_odds or 0.0),
            clv_val,
        ),
    )
    conn.commit()
    conn.close()
    if sync_github and db_path is None:
        _sync_db_to_github(f"add bet {home_team} vs {away_team}")


def restore_sim_bets_dataframe(
    df: pd.DataFrame,
    db_path: Path = None,
    sync_github: bool = True,
    replace: bool = False,
) -> int:
    """以單一交易完整還原注單 DataFrame（保留原有 status / result_score / pnl / closing_odds / clv_pct）。"""
    target_db = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    init_sim_db(target_db, hydrate=False)
    if df is None or df.empty:
        return 0

    conn = sqlite3.connect(target_db)
    cur = conn.cursor()
    if replace:
        cur.execute("DELETE FROM sim_bets")
    existing_cnt = cur.execute("SELECT COUNT(*) FROM sim_bets").fetchone()[0]
    preserve_ids = (existing_cnt == 0) and ("bet_id" in df.columns)
    inserted = 0
    for _, r in df.iterrows():
        status = str(r.get("status") or "待開獎 (Pending)")
        stake = float(r["stake"])
        odds = float(r["odds"])
        raw_pnl = str(r.get("pnl", "")).strip()
        pnl = float(raw_pnl) if raw_pnl not in ("", "nan", "None") else calc_hkjc_pnl(status, stake, odds)
        raw_close = str(r.get("closing_odds", "")).strip()
        closing_o = float(raw_close) if raw_close not in ("", "nan", "None") else 0.0
        raw_clv = str(r.get("clv_pct", "")).strip()
        clv_p = float(raw_clv) if raw_clv not in ("", "nan", "None") else calc_clv_pct(odds, closing_o)

        raw_bid = str(r.get("bet_id", "")).strip() if preserve_ids else ""
        parsed_bid = None
        if raw_bid and raw_bid not in ("nan", "None"):
            try:
                parsed_bid = int(float(raw_bid))
            except Exception:
                parsed_bid = None

        row_vals = (
            str(r.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M")),
            str(r["match_date"]),
            str(r["league"]),
            str(r["home_team"]),
            str(r["away_team"]),
            str(r["market_type"]),
            str(r["selection"]),
            float(r.get("line") or 0.0),
            odds,
            stake,
            float(r.get("model_prob") or 0.0),
            float(r.get("ev_pct") or 0.0),
            int(float(r.get("is_whitelist") or 0)),
            status,
            str(r.get("result_score") or ""),
            pnl,
            str(r.get("notes") or ""),
            closing_o,
            clv_p,
        )
        if parsed_bid is not None and parsed_bid > 0:
            cur.execute(
                """
                INSERT OR REPLACE INTO sim_bets (
                    bet_id, created_at, match_date, league, home_team, away_team,
                    market_type, selection, line, odds, stake,
                    model_prob, ev_pct, is_whitelist, status, result_score, pnl, notes,
                    closing_odds, clv_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (parsed_bid,) + row_vals,
            )
        else:
            cur.execute(
                """
                INSERT INTO sim_bets (
                    created_at, match_date, league, home_team, away_team,
                    market_type, selection, line, odds, stake,
                    model_prob, ev_pct, is_whitelist, status, result_score, pnl, notes,
                    closing_odds, clv_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                row_vals,
            )
        inserted += 1
    conn.commit()
    conn.close()
    if sync_github and _is_default_ledger_db(db_path):
        _sync_db_to_github(f"restore {inserted} bets")
    return inserted


def settle_bet_manual(
    bet_id: int,
    new_status: str,
    result_score: str = "",
    closing_odds: float = None,
    db_path: Path = None,
    sync_github: bool = True,
):
    target_db = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    init_sim_db(target_db)
    conn = sqlite3.connect(target_db)
    cur = conn.cursor()
    cur.execute("SELECT stake, odds, closing_odds FROM sim_bets WHERE bet_id = ?", (bet_id,))
    row = cur.fetchone()
    if row:
        stake, odds, prev_close = float(row[0]), float(row[1]), float(row[2] or 0.0)
        pnl = calc_hkjc_pnl(new_status, stake, odds)
        eff_close = float(closing_odds) if (closing_odds is not None and closing_odds > 1.0) else prev_close
        clv_p = calc_clv_pct(odds, eff_close)
        cur.execute(
            "UPDATE sim_bets SET status = ?, result_score = ?, pnl = ?, closing_odds = ?, clv_pct = ? WHERE bet_id = ?",
            (new_status, result_score, pnl, eff_close, clv_p, bet_id),
        )
        conn.commit()
    conn.close()
    if sync_github and db_path is None:
        _sync_db_to_github(f"settle bet #{bet_id} -> {new_status}")


def delete_sim_bet(bet_id: int, db_path: Path = None, sync_github: bool = True):
    target_db = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    init_sim_db(target_db)
    conn = sqlite3.connect(target_db)
    cur = conn.cursor()
    cur.execute("DELETE FROM sim_bets WHERE bet_id = ?", (bet_id,))
    conn.commit()
    conn.close()
    if sync_github and db_path is None:
        _sync_db_to_github(f"delete bet #{bet_id}")


def _settle_quarter_diff(diff: float) -> str:
    if diff >= 0.5 - 1e-9:
        return "全贏 (Won)"
    elif np.isclose(diff, 0.25, atol=1e-6):
        return "贏半 (Half Won)"
    elif np.isclose(diff, 0.0, atol=1e-6):
        return "走盤/退本 (Push)"
    elif np.isclose(diff, -0.25, atol=1e-6):
        return "輸半 (Half Lost)"
    return "全輸 (Lost)"


def _evaluate_corners_outcome(selection: str, line: float, total_corners: int) -> str:
    sel = str(selection or "").strip()
    diff = (total_corners - line) if "大" in sel else (line - total_corners)
    return _settle_quarter_diff(diff)


def _evaluate_outcome_from_score(market_type: str, selection: str, line: float, hg: int, ag: int) -> str:
    sel = str(selection or "").strip()

    if market_type == "主客和 (HAD)":
        if "主勝" in sel:
            return "全贏 (Won)" if hg > ag else "全輸 (Lost)"
        elif "客勝" in sel:
            return "全贏 (Won)" if ag > hg else "全輸 (Lost)"
        elif "和局" in sel or "Draw" in sel:
            return "全贏 (Won)" if hg == ag else "全輸 (Lost)"

    elif market_type == "讓球主客和 (HHAD)":
        adj_h = hg + int(round(line))
        if "主勝" in sel:
            return "全贏 (Won)" if adj_h > ag else "全輸 (Lost)"
        elif "客勝" in sel:
            return "全贏 (Won)" if ag > adj_h else "全輸 (Lost)"
        elif "和" in sel:
            return "全贏 (Won)" if adj_h == ag else "全輸 (Lost)"

    elif market_type == "亞洲讓球 (HDC)":
        is_home = sel.startswith("主") or "主隊" in sel
        diff = (hg - ag + line) if is_home else (ag - hg - line)
        return _settle_quarter_diff(diff)

    elif market_type == "入球大細 (HiLo)":
        tot = hg + ag
        diff = (tot - line) if "大" in sel else (line - tot)
        return _settle_quarter_diff(diff)

    elif market_type == "波膽 (CRS)":
        actual_sc = f"{hg}-{ag}"
        clean_sel = sel.replace(":", "-").strip()
        return "全贏 (Won)" if actual_sc == clean_sel else "全輸 (Lost)"

    return "待開獎 (Pending)"


def _fetch_espn_scoreboard_cached(slug: str, dt_str: str, cache: dict) -> list:
    key = (slug, dt_str)
    if key in cache:
        return cache[key]
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={dt_str}&limit=300"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            events = json.loads(resp.read().decode("utf-8")).get("events", [])
    except Exception:
        events = []
    cache[key] = events
    return events


def _fetch_espn_match_corners(slug: str, event_id: str, corners_cache: dict):
    """從 ESPN Summary API 提取主客隊完場角球數 (home_corners, away_corners)。"""
    key = (slug, str(event_id))
    if key in corners_cache:
        return corners_cache[key]
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={event_id}"
    res = None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        hc = ac = None
        for t_obj in data.get("boxscore", {}).get("teams", []):
            side = t_obj.get("homeAway", "")
            for st_item in t_obj.get("statistics", []):
                if st_item.get("name") == "wonCorners":
                    try:
                        val = int(float(st_item.get("displayValue", "")))
                        if side == "home":
                            hc = val
                        elif side == "away":
                            ac = val
                    except Exception:
                        pass
        if hc is not None and ac is not None:
            res = (hc, ac)
    except Exception:
        res = None
    corners_cache[key] = res
    return res


def _fetch_espn_finished_match(
    league: str,
    match_date_str: str,
    home_team: str,
    away_team: str,
    scoreboard_cache: dict = None,
):
    """向 ESPN Scoreboard API 查詢指定日期前後 3 天內的完賽資訊 dict(hg, ag, event_id, slug)。"""
    cache = scoreboard_cache if scoreboard_cache is not None else {}
    slug = ESPN_LEAGUE_SLUGS.get(league, "all")
    try:
        base_dt = datetime.strptime(match_date_str.strip(), "%d/%m/%Y")
    except Exception:
        try:
            base_dt = datetime.strptime(match_date_str.strip(), "%Y-%m-%d")
        except Exception:
            base_dt = datetime.now()

    for delta in (0, -1, 1, -2, 2, -3):
        dt_str = (base_dt + pd.Timedelta(days=delta)).strftime("%Y%m%d")
        events = _fetch_espn_scoreboard_cached(slug, dt_str, cache)

        for ev in events:
            comp = (ev.get("competitions") or [{}])[0]
            st_type = (comp.get("status") or {}).get("type") or {}
            st_state = str(st_type.get("state", "")).lower()
            st_name = str(st_type.get("name", "")).upper()
            is_done = bool(st_type.get("completed")) or st_state == "post" or "FINAL" in st_name or "FULL_TIME" in st_name
            if not is_done:
                continue

            competitors = comp.get("competitors") or []
            h_item = next((c for c in competitors if c.get("homeAway") == "home"), None)
            a_item = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not h_item or not a_item:
                continue

            ht_obj = h_item.get("team") or {}
            at_obj = a_item.get("team") or {}
            h_candidates = [ht_obj.get("displayName"), ht_obj.get("shortDisplayName"), ht_obj.get("name")]
            a_candidates = [at_obj.get("displayName"), at_obj.get("shortDisplayName"), at_obj.get("name")]

            if team_names_match(home_team, h_candidates, threshold=0.76) and team_names_match(away_team, a_candidates, threshold=0.76):
                try:
                    ev_slug = slug
                    if ev_slug == "all":
                        # 盡可能從 event 回傳中取得聯賽 slug 以便查 summary
                        ev_slug = (ev.get("season") or {}).get("slug") or "all"
                    return {
                        "hg": int(h_item.get("score")),
                        "ag": int(a_item.get("score")),
                        "event_id": str(ev.get("id") or ""),
                        "slug": slug if slug != "all" else "eng.1",
                    }
                except Exception:
                    continue

    if slug != "all":
        return _fetch_espn_finished_match("ALL", match_date_str, home_team, away_team, scoreboard_cache=cache)
    return None


def _fetch_espn_finished_score(league: str, match_date_str: str, home_team: str, away_team: str, scoreboard_cache: dict = None):
    info = _fetch_espn_finished_match(league, match_date_str, home_team, away_team, scoreboard_cache=scoreboard_cache)
    return (info["hg"], info["ag"]) if info else None


def auto_settle_pending_bets(db_path: Path = None, sync_github: bool = True) -> tuple[int, list[str]]:
    """回傳 (settled_count, debug_logs)，支援 HAD / HHAD / HDC / HiLo / CRS 及角球大細自動結算。"""
    target_db = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    init_sim_db(target_db)
    conn_l = sqlite3.connect(target_db)
    cur_l = conn_l.cursor()
    cur_l.execute(
        "SELECT bet_id, match_date, league, home_team, away_team, market_type, selection, line, odds, stake "
        "FROM sim_bets WHERE status = '待開獎 (Pending)'"
    )
    pending = cur_l.fetchall()
    if not pending:
        conn_l.close()
        return 0, ["目前沒有狀態為「待開獎 (Pending)」的注單。"]

    settled_count = 0
    debug_logs = []
    scoreboard_cache = {}
    corners_cache = {}

    for bet_id, m_date, lg, ht, at, mkt, sel, line, odds, stake in pending:
        match_info = _fetch_espn_finished_match(lg, m_date, ht, at, scoreboard_cache=scoreboard_cache)
        if match_info is None:
            debug_logs.append(f"注單 #{bet_id} [{m_date} | {lg} | {ht} vs {at}]：ESPN API 暫未查到完賽比數（可能尚未完場或隊名差異）。")
            continue

        hg, ag = match_info["hg"], match_info["ag"]

        if mkt == "角球大細 (Corners)":
            eid = match_info.get("event_id")
            slug = ESPN_LEAGUE_SLUGS.get(lg, match_info.get("slug", "all"))
            cor = _fetch_espn_match_corners(slug, eid, corners_cache) if eid else None
            if cor is None:
                debug_logs.append(f"注單 #{bet_id} [{ht} vs {at}] 完場 {hg}-{ag}，但 ESPN 未提供角球明細，請手動輸入角球結算。")
                continue
            hc, ac = cor
            tot_c = hc + ac
            outcome = _evaluate_corners_outcome(sel, float(line), tot_c)
            pnl = calc_hkjc_pnl(outcome, float(stake), float(odds))
            score_label = f"{hg}-{ag} (角{hc}-{ac}, 總{tot_c})"
            cur_l.execute(
                "UPDATE sim_bets SET status = ?, result_score = ?, pnl = ? WHERE bet_id = ?",
                (outcome, score_label, pnl, bet_id),
            )
            settled_count += 1
            debug_logs.append(f"✅ 注單 #{bet_id} [{ht} vs {at}] 角球 {hc}-{ac} (總{tot_c}) -> {outcome} ({pnl:+.1f} HKD)")
            continue

        outcome = _evaluate_outcome_from_score(mkt, sel, float(line), hg, ag)
        if outcome != "待開獎 (Pending)":
            pnl = calc_hkjc_pnl(outcome, float(stake), float(odds))
            cur_l.execute(
                "UPDATE sim_bets SET status = ?, result_score = ?, pnl = ? WHERE bet_id = ?",
                (outcome, f"{hg}-{ag}", pnl, bet_id),
            )
            settled_count += 1
            debug_logs.append(f"✅ 注單 #{bet_id} [{ht} vs {at}] 完場 {hg}-{ag} -> {outcome} ({pnl:+.1f} HKD)")
        else:
            debug_logs.append(f"注單 #{bet_id} [{ht} vs {at}] 完場 {hg}-{ag}，但玩法「{mkt}」需手動結算。")

    conn_l.commit()
    conn_l.close()
    if settled_count > 0 and sync_github and db_path is None:
        _sync_db_to_github(f"auto-settle {settled_count} bets")
    return settled_count, debug_logs


def compute_ledger_analytics(bets_df: pd.DataFrame, init_bankroll: float = 10000.0) -> dict:
    """計算專業投組風控指標：ROI、勝率、平均 CLV、最大回撤 (Max Drawdown) 與預期 vs 實際資金曲線。"""
    if bets_df is None or bets_df.empty:
        return {
            "total_pnl": 0.0, "total_staked": 0.0, "pending_stake": 0.0,
            "cur_balance": float(init_bankroll), "roi_pct": 0.0, "win_rate": 0.0,
            "won_cnt": 0, "valid_cnt": 0, "settled_cnt": 0,
            "avg_clv_pct": 0.0, "clv_cnt": 0,
            "max_dd_hkd": 0.0, "max_dd_pct": 0.0,
            "expected_pnl": 0.0, "curve_df": pd.DataFrame(),
        }

    settled = bets_df[bets_df["status"] != "待開獎 (Pending)"].sort_values("bet_id").copy()
    pending = bets_df[bets_df["status"] == "待開獎 (Pending)"]

    total_pnl = float(settled["pnl"].sum()) if not settled.empty else 0.0
    total_staked = float(settled["stake"].sum()) if not settled.empty else 0.0
    pending_stake = float(pending["stake"].sum()) if not pending.empty else 0.0
    cur_balance = float(init_bankroll) + total_pnl
    roi_pct = (total_pnl / total_staked * 100.0) if total_staked > 0 else 0.0

    won_cnt = int((settled["pnl"] > 0).sum()) if not settled.empty else 0
    valid_cnt = int((settled["pnl"] != 0).sum()) if not settled.empty else 0
    win_rate = (won_cnt / valid_cnt * 100.0) if valid_cnt > 0 else 0.0

    clv_series = bets_df["clv_pct"] if "clv_pct" in bets_df.columns else pd.Series(dtype=float)
    closing_series = bets_df["closing_odds"] if "closing_odds" in bets_df.columns else pd.Series(dtype=float)
    valid_clv = clv_series[closing_series > 1.0] if not closing_series.empty else pd.Series(dtype=float)
    avg_clv_pct = float(valid_clv.mean()) if not valid_clv.empty else 0.0

    max_dd_hkd = 0.0
    max_dd_pct = 0.0
    expected_pnl = 0.0
    curve_df = pd.DataFrame()

    if not settled.empty:
        settled["exp_pnl_bet"] = settled["stake"].astype(float) * (settled["ev_pct"].astype(float) / 100.0)
        settled["actual_equity"] = float(init_bankroll) + settled["pnl"].astype(float).cumsum()
        settled["expected_equity"] = float(init_bankroll) + settled["exp_pnl_bet"].cumsum()
        expected_pnl = float(settled["exp_pnl_bet"].sum())

        equity_with_start = np.concatenate([[float(init_bankroll)], settled["actual_equity"].values])
        peaks = np.maximum.accumulate(equity_with_start)
        dd_hkd = peaks - equity_with_start
        dd_pct = np.where(peaks > 0, (dd_hkd / peaks) * 100.0, 0.0)
        max_dd_hkd = round(float(dd_hkd.max()), 1)
        max_dd_pct = round(float(dd_pct.max()), 2)

        curve_df = pd.DataFrame({
            "注單編號": [f"#{i+1}" for i in range(len(settled))],
            "實際模擬資金 (HKD)": settled["actual_equity"].values,
            "模型預期資金 (HKD)": settled["expected_equity"].values,
        }).set_index("注單編號")

    return {
        "total_pnl": total_pnl,
        "total_staked": total_staked,
        "pending_stake": pending_stake,
        "cur_balance": cur_balance,
        "roi_pct": roi_pct,
        "win_rate": win_rate,
        "won_cnt": won_cnt,
        "valid_cnt": valid_cnt,
        "settled_cnt": len(settled),
        "avg_clv_pct": round(avg_clv_pct, 2),
        "clv_cnt": int(len(valid_clv)),
        "max_dd_hkd": max_dd_hkd,
        "max_dd_pct": max_dd_pct,
        "expected_pnl": round(expected_pnl, 1),
        "curve_df": curve_df,
    }


def load_all_sim_bets(db_path: Path = None) -> pd.DataFrame:
    target_db = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    init_sim_db(target_db)
    conn = sqlite3.connect(target_db)
    df = pd.read_sql_query("SELECT * FROM sim_bets ORDER BY bet_id DESC", conn)
    conn.close()
    return df


def import_sim_bets_csv(uploaded_file, db_path: Path = None, sync_github: bool = True) -> int:
    target_db = Path(db_path) if db_path is not None else LEDGER_DB_PATH
    init_sim_db(target_db)
    df = pd.read_csv(uploaded_file, keep_default_na=False)
    required = {"match_date", "league", "home_team", "away_team", "market_type", "selection", "odds", "stake"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV 缺少必要欄位：{required - set(df.columns)}")
    return restore_sim_bets_dataframe(df, db_path=db_path, sync_github=sync_github)
