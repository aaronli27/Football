import pytest

from config import get_current_euro_season_code, get_euro_seasons
from team_utils import normalize_team, parse_handicap_line, team_names_match, team_similarity
from datetime import datetime


def test_normalize_team_canonical_aliases():
    assert normalize_team("Man City") == "Manchester City"
    assert normalize_team("man city") == "Manchester City"
    assert normalize_team("Man United") == "Manchester United"
    assert normalize_team("Man Utd") == "Manchester United"
    assert normalize_team("Wolves") == "Wolverhampton Wanderers"
    assert normalize_team("PSG") == "Paris Saint-Germain"
    assert normalize_team("Inter") == "Internazionale"
    assert normalize_team("Bodø/Glimt") == "Bodo/Glimt"


def test_team_similarity_avoids_false_positives():
    assert team_names_match("Manchester City", ["Man City", "MCFC"])
    assert team_names_match("Internazionale", ["Inter Milan", "Inter"])
    # 避免常見同城/同詞綴球隊誤配
    assert team_similarity("Internazionale", "Inter Miami") < 0.76
    assert team_similarity("Real Madrid", "Real Sociedad") < 0.76
    assert team_similarity("Manchester City", "Manchester United") < 0.76


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("-0/0.5", -0.25),
        ("-0.0/0.5", -0.25),
        ("-0.5/1.0", -0.75),
        ("-0.5/-1.0", -0.75),
        ("+0/0.5", 0.25),
        ("0/0.5", 0.25),
        ("+0.5/1.0", 0.75),
        ("[-1]", -1.0),
        ("[+2]", 2.0),
        ("2.5/3.0", 2.75),
        ("0", 0.0),
        ("", 0.0),
    ],
)
def test_parse_handicap_line_all_cases(raw, expected):
    assert parse_handicap_line(raw) == pytest.approx(expected, abs=1e-6)


def test_dynamic_euro_seasons_includes_2627():
    dt = datetime(2026, 12, 10)
    assert get_current_euro_season_code(dt) == "2627"
    seasons = get_euro_seasons(num_seasons=7, ref_dt=dt)
    assert "2627" in seasons
    assert seasons[-1] == "2627"
    assert seasons[0] == "2021"
