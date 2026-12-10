from pathlib import Path
from unittest.mock import patch
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "src" / "app.py"


def test_streamlit_app_renders_without_exceptions():
    """以 Streamlit AppTest 無頭驗證 src/app.py 五大分頁完整載入且無例外錯誤。"""
    fake_intel = {
        "found_event": False,
        "home_rest_days": 6,
        "away_rest_days": 6,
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
        "summary_note": "測試模式：無傷停折減",
    }

    with (
        patch("hkjc_api.fetch_hkjc_live_matches", return_value=[]),
        patch("odds_fetcher.fetch_espn_live_odds", return_value={}),
        patch("lineup_intel.fetch_match_lineup_and_injuries", return_value=fake_intel),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=60)
        at.run()
        assert not at.exception, f"Streamlit app raised exception: {at.exception}"
        assert len(at.tabs) == 5
