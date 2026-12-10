import numpy as np
from scipy.optimize import brentq


def remove_vig_proportional(odds: list[float]) -> tuple[float, ...]:
    """傳統等比例去水（作為備援）。"""
    invs = [1.0 / float(o) for o in odds]
    total = sum(invs)
    return tuple(i / total for i in invs)


def remove_vig_power(odds: list[float]) -> tuple[float, ...]:
    """
    Power Method 去水：求解 sum((1/odd_i)^k) = 1。
    相比等比例去水，能更準確修正足球冷門高賠端的 Favourite-Longshot Bias。
    """
    invs = np.array([1.0 / max(1.0001, float(o)) for o in odds], dtype=float)
    total = float(invs.sum())
    if total <= 1.0 + 1e-9:
        return tuple((invs / total).tolist())

    try:
        k = brentq(lambda x: float(np.sum(invs ** x)) - 1.0, 1.0, 20.0, xtol=1e-9)
        probs = invs ** k
        probs /= probs.sum()
        return tuple(probs.tolist())
    except Exception:
        return remove_vig_proportional(odds)


def remove_vig_two_way(o1: float, o2: float, method: str = "power") -> tuple[float, float]:
    fn = remove_vig_power if method == "power" else remove_vig_proportional
    p1, p2 = fn([o1, o2])
    return float(p1), float(p2)


def remove_vig_three_way(o1: float, o2: float, o3: float, method: str = "power") -> tuple[float, float, float]:
    fn = remove_vig_power if method == "power" else remove_vig_proportional
    p1, p2, p3 = fn([o1, o2, o3])
    return float(p1), float(p2), float(p3)


def settle_quarter_line_return(diff: float, odd: float) -> float:
    """
    計算單一比分在四分之一盤（含平手/半球/半一/整數盤）下的單位淨回報（投注 1 單位）：
      diff >= +0.5  -> 全贏 (odd - 1)
      diff == +0.25 -> 贏半 (odd - 1) * 0.5
      diff ==  0.0  -> 走盤 0.0
      diff == -0.25 -> 輸半 -0.5
      diff <= -0.5  -> 全輸 -1.0
    """
    if diff >= 0.5 - 1e-9:
        return odd - 1.0
    if np.isclose(diff, 0.25, atol=1e-6):
        return (odd - 1.0) * 0.5
    if np.isclose(diff, 0.0, atol=1e-6):
        return 0.0
    if np.isclose(diff, -0.25, atol=1e-6):
        return -0.5
    return -1.0


def _summarize_quarter_diff_matrix(matrix: np.ndarray, diff_mat: np.ndarray, target_odd: float) -> tuple:
    p_win_full = float(matrix[diff_mat >= 0.5 - 1e-9].sum())
    p_win_half = float(matrix[np.abs(diff_mat - 0.25) <= 1e-6].sum())
    p_push = float(matrix[np.abs(diff_mat) <= 1e-6].sum())
    p_loss_half = float(matrix[np.abs(diff_mat + 0.25) <= 1e-6].sum())
    p_loss_full = float(matrix[diff_mat <= -0.5 + 1e-9].sum())
    raw_ev = (
        p_win_full * (target_odd - 1.0)
        + p_win_half * (target_odd - 1.0) * 0.5
        - p_loss_half * 0.5
        - p_loss_full
    )
    return p_win_full, p_win_half, p_push, p_loss_half, p_loss_full, float(raw_ev)


def evaluate_asian_handicap(
    matrix: np.ndarray,
    home_line: float,
    home_odd: float,
    away_odd: float,
    side: str = "home",
    mod_w: float = None,
) -> dict:
    """
    評估亞洲讓球盤（HDC），支援全盤口（整數盤、半球盤、雙盤口）。
    `home_line` 永遠為主隊視角盤口（例如 -0.5 表示主隊讓半球、客隊受讓 +0.5）。
    若提供 `mod_w`（0~1），則對有效非走盤勝率進行市場去水融合校準。
    """
    max_g = matrix.shape[0]
    target_odd = float(home_odd if side == "home" else away_odd)
    idx = np.arange(max_g, dtype=float)
    goal_diff = idx[:, None] - idx[None, :]
    diff_mat = (goal_diff + home_line) if side == "home" else (-goal_diff - home_line)

    p_win_full, p_win_half, p_push, p_loss_half, p_loss_full, raw_ev = _summarize_quarter_diff_matrix(
        matrix, diff_mat, target_odd
    )

    eff_non_push = max(1e-6, 1.0 - p_push)
    eff_action = p_win_full + p_loss_full + 0.5 * (p_win_half + p_loss_half)
    mod_eff_win = (p_win_full + 0.5 * p_win_half) / max(1e-6, eff_action)
    mod_eff_win = float(np.clip(mod_eff_win, 0.03, 0.97))

    if mod_w is not None and home_odd > 1.0 and away_odd > 1.0:
        mkt_h, mkt_a = remove_vig_two_way(home_odd, away_odd)
        mkt_side_p = mkt_h if side == "home" else mkt_a
        cal_eff_win = (1.0 - mod_w) * mkt_side_p + mod_w * mod_eff_win
        cal_ev = eff_action * (cal_eff_win * (target_odd - 1.0) - (1.0 - cal_eff_win))
    else:
        cal_eff_win = mod_eff_win
        cal_ev = raw_ev

    return {
        "ev": float(cal_ev),
        "raw_ev": float(raw_ev),
        "eff_win_prob": float(cal_eff_win),
        "p_win_full": float(p_win_full),
        "p_win_half": float(p_win_half),
        "p_push": float(p_push),
        "p_loss_half": float(p_loss_half),
        "p_loss_full": float(p_loss_full),
        "eff_non_push": float(eff_non_push),
    }


def evaluate_over_under(
    matrix: np.ndarray,
    line: float,
    over_odd: float,
    under_odd: float,
    side: str = "over",
    mod_w: float = 0.30,
) -> dict:
    """
    評估入球大細盤（HiLo），完整支援 0.5 球線、整數盤（2.0 / 3.0 走盤退本）與雙盤口（2.25 / 2.75）。
    """
    max_g = matrix.shape[0]
    target_odd = float(over_odd if side == "over" else under_odd)
    idx = np.arange(max_g, dtype=float)
    tot_mat = idx[:, None] + idx[None, :]
    diff_mat = (tot_mat - line) if side == "over" else (line - tot_mat)

    p_win_full, p_win_half, p_push, p_loss_half, p_loss_full, raw_ev = _summarize_quarter_diff_matrix(
        matrix, diff_mat, target_odd
    )

    eff_action = p_win_full + p_loss_full + 0.5 * (p_win_half + p_loss_half)
    mod_eff_win = (p_win_full + 0.5 * p_win_half) / max(1e-6, eff_action)
    mod_eff_win = float(np.clip(mod_eff_win, 0.03, 0.97))

    if mod_w is not None and over_odd > 1.0 and under_odd > 1.0:
        mkt_o, mkt_u = remove_vig_two_way(over_odd, under_odd)
        mkt_side_p = mkt_o if side == "over" else mkt_u
        cal_eff_win = (1.0 - mod_w) * mkt_side_p + mod_w * mod_eff_win
        cal_ev = eff_action * (cal_eff_win * (target_odd - 1.0) - (1.0 - cal_eff_win))
    else:
        cal_eff_win = mod_eff_win
        cal_ev = raw_ev

    return {
        "ev": float(cal_ev),
        "raw_ev": float(raw_ev),
        "eff_win_prob": float(cal_eff_win),
        "p_win_full": float(p_win_full),
        "p_win_half": float(p_win_half),
        "p_push": float(p_push),
        "p_loss_half": float(p_loss_half),
        "p_loss_full": float(p_loss_full),
    }
