import numpy as np
import pytest

from model import PoissonMatchPredictor
from pricing import (
    evaluate_asian_handicap,
    evaluate_over_under,
    remove_vig_power,
    remove_vig_proportional,
    remove_vig_three_way,
    remove_vig_two_way,
    settle_quarter_line_return,
)


def test_power_devig_sums_to_one_and_handles_longshot_bias():
    # 強弱懸殊盤口：主勝 1.25 / 和 5.80 / 客勝 12.00
    p_pow = remove_vig_power([1.25, 5.80, 12.00])
    p_prop = remove_vig_proportional([1.25, 5.80, 12.00])
    assert sum(p_pow) == pytest.approx(1.0, abs=1e-9)
    # Power Method 應降低冷門高賠（12.00）隱含機率、提高熱門端（1.25）機率
    assert p_pow[0] > p_prop[0]
    assert p_pow[2] < p_prop[2]


def test_two_way_and_three_way_devig():
    p1, p2 = remove_vig_two_way(1.90, 1.90)
    assert p1 == pytest.approx(0.5, abs=1e-6)
    assert p2 == pytest.approx(0.5, abs=1e-6)
    ph, pd_, pa = remove_vig_three_way(2.10, 3.40, 3.50)
    assert ph + pd_ + pa == pytest.approx(1.0, abs=1e-6)


def test_quarter_line_settlement_returns():
    assert settle_quarter_line_return(0.5, 1.90) == pytest.approx(0.90)
    assert settle_quarter_line_return(0.25, 1.90) == pytest.approx(0.45)
    assert settle_quarter_line_return(0.0, 1.90) == pytest.approx(0.0)
    assert settle_quarter_line_return(-0.25, 1.90) == pytest.approx(-0.5)
    assert settle_quarter_line_return(-0.5, 1.90) == pytest.approx(-1.0)


def test_asian_handicap_home_away_symmetry():
    # 對稱矩陣（lam_h == lam_a），主讓 0 球時主客勝率與 EV 應完全對稱
    mat = PoissonMatchPredictor.build_blended_matrix(1.5, 1.5, rho=-0.08, nb_weight=0.15)
    h_res = evaluate_asian_handicap(mat, 0.0, 1.90, 1.90, side="home", mod_w=None)
    a_res = evaluate_asian_handicap(mat, 0.0, 1.90, 1.90, side="away", mod_w=None)
    assert h_res["ev"] == pytest.approx(a_res["ev"], abs=1e-6)
    assert h_res["p_push"] == pytest.approx(a_res["p_push"], abs=1e-6)

    # 非零盤口：主讓 -0.5（客受讓 +0.5），主隊全贏機率 + 客隊全贏機率 應為 1.0
    h_m05 = evaluate_asian_handicap(mat, -0.5, 2.00, 1.85, side="home", mod_w=None)
    a_p05 = evaluate_asian_handicap(mat, -0.5, 2.00, 1.85, side="away", mod_w=None)
    assert h_m05["p_win_full"] + a_p05["p_win_full"] == pytest.approx(1.0, abs=1e-6)
    # 主讓 -0.5（較難贏）全贏率應低於客受讓 +0.5（含和局即贏）
    assert h_m05["p_win_full"] < a_p05["p_win_full"]


def test_over_under_whole_line_push_not_counted_as_under():
    mat = PoissonMatchPredictor.build_blended_matrix(1.2, 1.2, rho=-0.08, nb_weight=0.15)
    over_20 = evaluate_over_under(mat, 2.0, 1.90, 1.90, side="over", mod_w=None)
    under_20 = evaluate_over_under(mat, 2.0, 1.90, 1.90, side="under", mod_w=None)
    # 總入球恰好 2 球應為走盤 (p_push > 0)，不應全算在細球
    assert over_20["p_push"] > 0.15
    assert over_20["p_push"] == pytest.approx(under_20["p_push"], abs=1e-6)
    assert over_20["p_win_full"] + over_20["p_push"] + under_20["p_win_full"] == pytest.approx(1.0, abs=1e-6)
