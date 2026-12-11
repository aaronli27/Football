from datetime import datetime, timedelta, timezone
from pathlib import Path

HK_TZ = timezone(timedelta(hours=8))


def now_hk() -> datetime:
    """回傳目前香港時間 (UTC+8) 的 timezone-aware datetime。"""
    return datetime.now(HK_TZ)


def iso_to_hk_datetime(iso_str: str):
    """將 ESPN UTC ISO 時間（例 '2026-12-12T20:00Z'）或 HKJC 時間（例 '2026-12-13T04:00:00+08:00'）統一轉為香港時間 (UTC+8)。"""
    if not iso_str:
        return None
    s = str(iso_str).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(HK_TZ)
    except Exception:
        return None


def format_hk_kickoff(kickoff_hk: str = "", fallback_date: str = "", include_year: bool = False) -> str:
    """將 'YYYY-MM-DD HH:MM' 格式化為香港時間字串（預設 'DD/MM HH:MM'，可選含年份）。"""
    s = str(kickoff_hk or "").strip()
    if len(s) >= 16 and "-" in s and ":" in s:
        try:
            dt = datetime.strptime(s[:16], "%Y-%m-%d %H:%M")
            return dt.strftime("%d/%m/%Y %H:%M" if include_year else "%d/%m %H:%M")
        except Exception:
            pass
    return str(fallback_date or "").strip()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "soccer.db"
LEDGER_DB_PATH = DATA_DIR / "sim_ledger.db"
FEATURES_PATH = DATA_DIR / "five_dim_features.csv"
ENRICHED_FEATURES_PATH = DATA_DIR / "residual_features_enriched.csv"
PKL_MODEL_PATH = DATA_DIR / "lgb_residual_model.pkl"

# 歐洲八大聯賽（football-data.co.uk 賽季分檔格式）
EURO_LEAGUES = {
    "ENG-Premier League": "E0",
    "ENG-Championship": "E1",
    "ESP-La Liga": "SP1",
    "GER-Bundesliga": "D1",
    "ITA-Serie A": "I1",
    "FRA-Ligue 1": "F1",
    "NED-Eredivisie": "N1",
    "POR-Primeira Liga": "P1",
}

# 其他聯賽（football-data.co.uk/new/ 全歷史單檔格式）
# 每個聯賽皆附帶 expected_country，防止下載錯誤或網站重定向造成資料張冠李戴
EXTRA_LEAGUES = {
    "JPN-J1 League": {"code": "JPN", "expected_country": "Japan"},
    "NOR-Eliteserien": {"code": "NOR", "expected_country": "Norway"},
}

# ESPN 賽程、傷停陣容與完賽比數 API 代碼對照表
ESPN_LEAGUES = {
    "ENG-Premier League": "eng.1",
    "ENG-Championship": "eng.2",
    "ESP-La Liga": "esp.1",
    "GER-Bundesliga": "ger.1",
    "ITA-Serie A": "ita.1",
    "FRA-Ligue 1": "fra.1",
    "NED-Eredivisie": "ned.1",
    "POR-Primeira Liga": "por.1",
    "JPN-J1 League": "jpn.1",
    "NOR-Eliteserien": "nor.1",
    "KOR-K League 1": "kor.1",
    "UEFA-Champions-League": "uefa.champions",
}

ALL_DOMESTIC_LEAGUES = list(EURO_LEAGUES.keys()) + list(EXTRA_LEAGUES.keys())

# 各聯賽校準權重設定（供回測與線上共用，避免雙邊漂移）
LEAGUE_CALIBRATION = {
    "ENG-Premier League": {"mod_w_1x2": 0.35, "nb_w": 0.18, "away_damp": 1.00, "ou_mod_w": 0.30},
    "ENG-Championship": {"mod_w_1x2": 0.28, "nb_w": 0.20, "away_damp": 0.97, "ou_mod_w": 0.28},
    "ESP-La Liga": {"mod_w_1x2": 0.30, "nb_w": 0.12, "away_damp": 0.98, "ou_mod_w": 0.28},
    "GER-Bundesliga": {"mod_w_1x2": 0.20, "nb_w": 0.48, "away_damp": 0.98, "ou_mod_w": 0.30},
    "ITA-Serie A": {"mod_w_1x2": 0.15, "nb_w": 0.10, "away_damp": 0.93, "ou_mod_w": 0.25},
    "FRA-Ligue 1": {"mod_w_1x2": 0.22, "nb_w": 0.15, "away_damp": 0.96, "ou_mod_w": 0.28},
    "NED-Eredivisie": {"mod_w_1x2": 0.28, "nb_w": 0.42, "away_damp": 0.98, "ou_mod_w": 0.30},
    "POR-Primeira Liga": {"mod_w_1x2": 0.25, "nb_w": 0.16, "away_damp": 0.95, "ou_mod_w": 0.26},
    "JPN-J1 League": {"mod_w_1x2": 0.26, "nb_w": 0.22, "away_damp": 0.97, "ou_mod_w": 0.28},
    "NOR-Eliteserien": {"mod_w_1x2": 0.24, "nb_w": 0.28, "away_damp": 0.96, "ou_mod_w": 0.28},
}

LEAGUE_MOD_WEIGHTS = {lg: cfg["mod_w_1x2"] for lg, cfg in LEAGUE_CALIBRATION.items()}

# 跨聯賽歐戰相對實力係數（以英超 1.00 為基準）
LEAGUE_STRENGTH = {
    "ENG-Premier League": 1.00,
    "ESP-La Liga": 0.96,
    "GER-Bundesliga": 0.95,
    "ITA-Serie A": 0.95,
    "FRA-Ligue 1": 0.91,
    "POR-Primeira Liga": 0.86,
    "NED-Eredivisie": 0.85,
    "ENG-Championship": 0.82,
    "JPN-J1 League": 0.78,
    "NOR-Eliteserien": 0.77,
}

# 經無前視偏差回測驗證之正 ROI 主力白名單賽道
PROFITABLE_MARKETS = {
    ("NOR-Eliteserien", "主客和 (HAD)"),
    ("ITA-Serie A", "主客和 (HAD)"),
    ("ENG-Championship", "入球大細 (HiLo)"),
    ("ENG-Championship", "主客和 (HAD)"),
    ("FRA-Ligue 1", "亞洲讓球 (HDC)"),
    ("NED-Eredivisie", "主客和 (HAD)"),
    ("NED-Eredivisie", "亞洲讓球 (HDC)"),
    ("ENG-Premier League", "主客和 (HAD)"),
    ("ENG-Premier League", "入球大細 (HiLo)"),
    ("ENG-Premier League", "亞洲讓球 (HDC)"),
}


def get_current_euro_season_code(ref_dt: datetime = None) -> str:
    """回傳歐洲跨年賽季代碼（例如 2026年8月~2027年7月 -> '2627'）。"""
    dt = ref_dt or datetime.now()
    start_year = dt.year if dt.month >= 7 else dt.year - 1
    end_year = start_year + 1
    return f"{start_year % 100:02d}{end_year % 100:02d}"


def get_euro_seasons(num_seasons: int = 7, ref_dt: datetime = None) -> list[str]:
    """動態產生最近 N 個歐洲賽季代碼（自動包含當季，避免硬編碼過期）。"""
    dt = ref_dt or datetime.now()
    current_start = dt.year if dt.month >= 7 else dt.year - 1
    first_start = max(2020, current_start - num_seasons + 1)
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(first_start, current_start + 1)]
