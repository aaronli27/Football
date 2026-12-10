import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson

try:
    from config import DB_PATH
    from pricing import evaluate_asian_handicap, evaluate_over_under
except ImportError:
    from src.config import DB_PATH
    from src.pricing import evaluate_asian_handicap, evaluate_over_under

DEFAULT_MAX_GOALS = 10

FORMATION_PROFILES = {
    "標準 / 未知": {"att": 1.00, "def": 1.00, "cor": 1.00, "desc": "無額外陣型修正"},
    "4-3-3 (高位逼搶/邊路推進)": {"att": 1.06, "def": 1.03, "cor": 1.08, "desc": "邊鋒拉開寬度，進攻與角球頻率高，身後易留反擊空間"},
    "4-2-3-1 (均衡控球/雙後腰)": {"att": 1.03, "def": 0.98, "cor": 1.04, "desc": "中場保護穩健，攻守最均衡"},
    "3-5-2 (三中衛/中路密集)": {"att": 1.02, "def": 0.96, "cor": 1.02, "desc": "中路人數優勢強，翼衛上下奔跑體能消耗大"},
    "3-4-3 (翼衛壓上/高節奏對攻)": {"att": 1.08, "def": 1.06, "cor": 1.10, "desc": "前場三人組與翼衛全線壓上，大開大合易出大球與角球"},
    "5-3-2 / 5-4-1 (低位死守/防反)": {"att": 0.90, "def": 0.88, "cor": 0.86, "desc": "禁區密集防守壓縮對手射門空間，自身反擊次數少"},
    "4-4-2 (雙前鋒/平行中場)": {"att": 1.01, "def": 1.01, "cor": 1.03, "desc": "兩翼傳中頻率高，中路面對三中場易被控球壓制"},
}


def get_formation_matchup_adjustment(home_form: str, away_form: str) -> dict:
    hp = FORMATION_PROFILES.get(home_form, FORMATION_PROFILES["標準 / 未知"])
    ap = FORMATION_PROFILES.get(away_form, FORMATION_PROFILES["標準 / 未知"])

    h_att_mult = hp["att"]
    a_att_mult = ap["att"]
    cor_mult = (hp["cor"] + ap["cor"]) / 2.0
    notes = []

    if "5-3-2" in away_form and ("4-3-3" in home_form or "4-2-3-1" in home_form):
        h_att_mult *= 0.94
        cor_mult *= 1.08
        notes.append("客隊擺出五後衛低位大巴，主隊圍攻易刷高角球但破門效率略降")
    if "4-4-2" in home_form and ("4-3-3" in away_form or "3-5-2" in away_form):
        a_att_mult *= 1.05
        notes.append("客隊三中場人數占優，對主隊平行 4-4-2 具備中路控球壓制力")
    if "3-4-3" in home_form and "3-4-3" in away_form:
        h_att_mult *= 1.04
        a_att_mult *= 1.04
        notes.append("雙方皆採三中衛翼衛壓上陣型，邊路對攻空間極大，利好入球大與角球大")
    if "3-5-2" in home_form and "4-3-3" in away_form:
        h_att_mult *= 1.03
        a_att_mult *= 1.03
        notes.append("主隊中路人數占優，但客隊雙邊鋒可打擊主隊翼衛身後肋部空檔")

    if not notes:
        notes.append(f"主隊 ({home_form.split()[0]})：{hp['desc']}；客隊 ({away_form.split()[0]})：{ap['desc']}")

    return {
        "h_lambda_mult": h_att_mult * ap["def"],
        "a_lambda_mult": a_att_mult * hp["def"],
        "cor_mult": cor_mult,
        "tactical_note": " ｜ ".join(notes),
    }


def get_rest_fatigue_adjustment(home_rest_days: int, away_rest_days: int) -> dict:
    def calc_factor(days: int):
        if days <= 3:
            return 0.92, 1.07, f"一周雙賽密集疲勞(休{days}天：進攻-8%、防守失球風險+7%)"
        elif days == 4:
            return 0.96, 1.03, "短休調整(休4天：進攻-4%、防守風險+3%)"
        elif days >= 10:
            return 0.98, 1.00, f"長休復出(休{days}天：比賽節奏略慢-2%)"
        return 1.00, 1.00, f"體能充沛(休{days}天：正常基準)"

    h_att, h_def, h_note = calc_factor(home_rest_days)
    a_att, a_def, a_note = calc_factor(away_rest_days)

    return {
        "h_lambda_mult": h_att * a_def,
        "a_lambda_mult": a_att * h_def,
        "rest_note": f"主隊：{h_note} ｜ 客隊：{a_note}",
    }


class PoissonMatchPredictor:
    def __init__(
        self,
        league: str = "ENG-Premier League",
        goal_weight: float = 0.4,
        half_life_days: float = 45.0,
        shrinkage_prior: float = 1.5,
        lookback_days: int = 365,
        db_path: Path = None,
    ):
        self.league = league
        self.db_path = Path(db_path) if db_path is not None else DB_PATH
        self.goal_weight = goal_weight
        self.xg_weight = 1.0 - goal_weight
        self.xi = np.log(2) / half_life_days
        self.shrinkage_prior = shrinkage_prior
        self.lookback_days = lookback_days

        self.teams = []
        self.elo_ratings = {}
        self.home_alpha = {}
        self.home_beta = {}
        self.away_alpha = {}
        self.away_beta = {}
        self.gamma = 1.15
        self.rho = -0.10
        self.team_stats = {}
        self.team_ppda = {}
        self.avg_home_corners = 5.2
        self.avg_away_corners = 4.5
        self.avg_league_goals = 2.65
        self._fit()

    @staticmethod
    def _tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
        if x == 0 and y == 0:
            return 1.0 - (lam * mu * rho)
        elif x == 0 and y == 1:
            return 1.0 + (lam * rho)
        elif x == 1 and y == 0:
            return 1.0 + (mu * rho)
        elif x == 1 and y == 1:
            return 1.0 - rho
        return 1.0

    def _compute_dynamic_elo(self, df: pd.DataFrame) -> dict:
        sorted_df = df.sort_values("dt").reset_index(drop=True)
        elos = {t: 1500.0 for t in self.teams}
        last_dt = {}
        k_base = 24.0

        for h, a, dt, hg, ag in zip(
            sorted_df["home_team"].values,
            sorted_df["away_team"].values,
            sorted_df["dt"].values,
            sorted_df["home_goals"].values,
            sorted_df["away_goals"].values,
        ):
            if pd.isna(hg) or pd.isna(ag):
                continue

            # 休賽季回歸均值（間隔超過 35 天向 1500 基準收斂 25%）
            if pd.notna(dt):
                for team in (h, a):
                    if team in last_dt and (dt - last_dt[team]).astype("timedelta64[D]").astype(int) > 35:
                        elos[team] = 0.75 * elos[team] + 0.25 * 1500.0

            dr = (elos[h] + 65.0) - elos[a]
            exp_h = 1.0 / (1.0 + 10.0 ** (-dr / 400.0))
            actual_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
            goal_diff = abs(int(hg) - int(ag))
            g_mult = 1.0 if goal_diff <= 1 else (1.5 if goal_diff == 2 else (1.75 + (goal_diff - 3) / 8.0))

            delta = k_base * g_mult * (actual_h - exp_h)
            elos[h] += delta
            elos[a] -= delta
            if pd.notna(dt):
                last_dt[h] = dt
                last_dt[a] = dt

        return elos

    def _fit(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(match_stats)")
        cols = {row[1] for row in cur.fetchall()}

        has_rc = "home_red_cards" in cols and "away_red_cards" in cols
        rc_sel = "s.home_red_cards, s.away_red_cards" if has_rc else "NULL AS home_red_cards, NULL AS away_red_cards"

        if "home_npxg" in cols and "home_ppda" in cols:
            query = f"""
            SELECT m.match_id, m.date, m.home_team, m.away_team, m.home_goals, m.away_goals,
                COALESCE(s.home_npxg, s.home_xg) AS home_xg,
                COALESCE(s.away_npxg, s.away_xg) AS away_xg,
                s.home_shots, s.away_shots, s.home_sot, s.away_sot,
                s.home_corners, s.away_corners,
                s.home_ppda, s.away_ppda,
                {rc_sel}
            FROM matches m
            LEFT JOIN match_stats s ON m.match_id = s.match_id
            WHERE m.league = ? AND m.status = 'finished'
            """
        else:
            query = f"""
            SELECT m.match_id, m.date, m.home_team, m.away_team, m.home_goals, m.away_goals,
                s.home_xg, s.away_xg,
                s.home_shots, s.away_shots, s.home_sot, s.away_sot,
                s.home_corners, s.away_corners,
                NULL AS home_ppda, NULL AS away_ppda,
                {rc_sel}
            FROM matches m
            LEFT JOIN match_stats s ON m.match_id = s.match_id
            WHERE m.league = ? AND m.status = 'finished'
            """

        df = pd.read_sql_query(query, conn, params=(self.league,))
        conn.close()

        if df.empty:
            raise ValueError(f"資料庫中找不到聯賽 {self.league} 的已完賽數據，請先執行 scraper.py")

        df["dt"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
        df = df.dropna(subset=["dt"])
        max_dt = df["dt"].max()
        df["days_ago"] = (max_dt - df["dt"]).dt.days.fillna(0).clip(lower=0)
        df = df[df["days_ago"] <= self.lookback_days].copy()
        df["weight"] = np.exp(-self.xi * df["days_ago"])
        # 紅牌異常場次降權（10 打 11 易出現非對稱大比分，降至 0.65 權重保護真實 11v11 戰力）
        has_red = (df["home_red_cards"].fillna(0) > 0) | (df["away_red_cards"].fillna(0) > 0)
        df.loc[has_red, "weight"] *= 0.65

        self.teams = sorted(list(set(df["home_team"]).union(set(df["away_team"]))))
        self.elo_ratings = self._compute_dynamic_elo(df)
        self.avg_league_goals = float((df["home_goals"] + df["away_goals"]).mean())

        df["y_home"] = np.where(
            df["home_xg"].notna(),
            self.goal_weight * df["home_goals"] + self.xg_weight * df["home_xg"],
            df["home_goals"],
        )
        df["y_away"] = np.where(
            df["away_xg"].notna(),
            self.goal_weight * df["away_goals"] + self.xg_weight * df["away_xg"],
            df["away_goals"],
        )

        n_teams = len(self.teams)
        team_idx = {t: i for i, t in enumerate(self.teams)}

        h_idx = df["home_team"].map(team_idx).astype(int).values
        a_idx = df["away_team"].map(team_idx).astype(int).values
        y_h = df["y_home"].astype(float).values
        y_a = df["y_away"].astype(float).values
        g_h = df["home_goals"].astype(int).values
        g_a = df["away_goals"].astype(int).values
        weights = df["weight"].astype(float).values

        elo_prior_log = np.array([(self.elo_ratings[t] - 1500.0) / 700.0 for t in self.teams])
        m00 = (g_h == 0) & (g_a == 0)
        m01 = (g_h == 0) & (g_a == 1)
        m10 = (g_h == 1) & (g_a == 0)
        m11 = (g_h == 1) & (g_a == 1)
        sp = self.shrinkage_prior
        sp_split = sp * 0.8

        def neg_log_likelihood_and_grad(params):
            log_h_a = params[0:n_teams]
            log_h_b = params[n_teams : 2 * n_teams]
            log_a_a = params[2 * n_teams : 3 * n_teams]
            log_a_b = params[3 * n_teams : 4 * n_teams]
            log_gamma = params[4 * n_teams]
            rho = params[4 * n_teams + 1]

            lam = np.exp(log_h_a[h_idx] + log_a_b[a_idx] + log_gamma)
            mu = np.exp(log_a_a[a_idx] + log_h_b[h_idx])

            ll_poisson = weights * (y_h * np.log(lam + 1e-12) - lam + y_a * np.log(mu + 1e-12) - mu)

            tau = np.ones_like(lam)
            tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
            tau[m01] = 1.0 + lam[m01] * rho
            tau[m10] = 1.0 + mu[m10] * rho
            tau[m11] = 1.0 - rho
            active = tau > 1e-6
            tau_safe = np.maximum(1e-6, tau)

            ll_total = np.sum(ll_poisson + weights * np.log(tau_safe))

            diff_ha = log_h_a - 0.5 * elo_prior_log
            diff_hb = log_h_b + 0.5 * elo_prior_log
            diff_aa = log_a_a - 0.5 * elo_prior_log
            diff_ab = log_a_b + 0.5 * elo_prior_log
            split_a = log_h_a - log_a_a
            split_b = log_h_b - log_a_b

            reg_elo_anchor = sp * (
                np.sum(diff_ha * diff_ha)
                + np.sum(diff_hb * diff_hb)
                + np.sum(diff_aa * diff_aa)
                + np.sum(diff_ab * diff_ab)
            )
            reg_split = sp_split * (np.sum(split_a * split_a) + np.sum(split_b * split_b))
            nll = float(-ll_total + reg_elo_anchor + reg_split)

            # 解析梯度（讓 L-BFGS-B 從數值微分的 80x 評估降至 1x，10 聯賽擬合速度提升 15~25 倍）
            d_log_lam = weights * (lam - y_h * (lam / (lam + 1e-12)))
            d_log_mu = weights * (mu - y_a * (mu / (mu + 1e-12)))
            d_rho = 0.0

            m00_a = m00 & active
            if np.any(m00_a):
                t00 = weights[m00_a] * lam[m00_a] * mu[m00_a] / tau_safe[m00_a]
                d_log_lam[m00_a] += t00 * rho
                d_log_mu[m00_a] += t00 * rho
                d_rho += float(np.sum(t00))

            m01_a = m01 & active
            if np.any(m01_a):
                t01 = weights[m01_a] * lam[m01_a] / tau_safe[m01_a]
                d_log_lam[m01_a] -= t01 * rho
                d_rho -= float(np.sum(t01))

            m10_a = m10 & active
            if np.any(m10_a):
                t10 = weights[m10_a] * mu[m10_a] / tau_safe[m10_a]
                d_log_mu[m10_a] -= t10 * rho
                d_rho -= float(np.sum(t10))

            m11_a = m11 & active
            if np.any(m11_a):
                d_rho += float(np.sum(weights[m11_a] / tau_safe[m11_a]))

            grad = np.empty_like(params)
            grad[0:n_teams] = np.bincount(h_idx, weights=d_log_lam, minlength=n_teams) + 2.0 * sp * diff_ha + 2.0 * sp_split * split_a
            grad[n_teams : 2 * n_teams] = np.bincount(h_idx, weights=d_log_mu, minlength=n_teams) + 2.0 * sp * diff_hb + 2.0 * sp_split * split_b
            grad[2 * n_teams : 3 * n_teams] = np.bincount(a_idx, weights=d_log_mu, minlength=n_teams) + 2.0 * sp * diff_aa - 2.0 * sp_split * split_a
            grad[3 * n_teams : 4 * n_teams] = np.bincount(a_idx, weights=d_log_lam, minlength=n_teams) + 2.0 * sp * diff_ab - 2.0 * sp_split * split_b
            grad[4 * n_teams] = float(np.sum(d_log_lam))
            grad[4 * n_teams + 1] = d_rho
            return nll, grad

        init_params = np.zeros(4 * n_teams + 2)
        init_params[4 * n_teams] = 0.16
        init_params[4 * n_teams + 1] = -0.08
        bounds = [(-2.5, 2.5)] * (4 * n_teams) + [(-0.5, 1.0), (-0.35, 0.35)]
        res = minimize(neg_log_likelihood_and_grad, init_params, method="L-BFGS-B", jac=True, bounds=bounds)

        opt_ha = np.exp(res.x[0:n_teams])
        opt_hb = np.exp(res.x[n_teams : 2 * n_teams])
        opt_aa = np.exp(res.x[2 * n_teams : 3 * n_teams])
        opt_ab = np.exp(res.x[3 * n_teams : 4 * n_teams])

        scale_h = np.mean(opt_ha)
        opt_ha /= scale_h
        opt_ab *= scale_h

        scale_a = np.mean(opt_aa)
        opt_aa /= scale_a
        opt_hb *= scale_a

        self.home_alpha = {t: float(opt_ha[i]) for i, t in enumerate(self.teams)}
        self.home_beta = {t: float(opt_hb[i]) for i, t in enumerate(self.teams)}
        self.away_alpha = {t: float(opt_aa[i]) for i, t in enumerate(self.teams)}
        self.away_beta = {t: float(opt_ab[i]) for i, t in enumerate(self.teams)}
        self.gamma = float(np.exp(res.x[4 * n_teams]))
        self.rho = float(res.x[4 * n_teams + 1])

        cor_df = df.dropna(subset=["home_corners", "away_corners"])
        if not cor_df.empty:
            cor_w = cor_df["weight"].sum()
            self.avg_home_corners = (cor_df["home_corners"] * cor_df["weight"]).sum() / cor_w
            self.avg_away_corners = (cor_df["away_corners"] * cor_df["weight"]).sum() / cor_w

        self.team_ppda = {}
        for team in self.teams:
            h_rows = df[(df["home_team"] == team) & (df["home_ppda"].notna())]
            a_rows = df[(df["away_team"] == team) & (df["away_ppda"].notna())]
            vals = list(h_rows["home_ppda"]) + list(a_rows["away_ppda"])
            w_list = list(h_rows["weight"]) + list(a_rows["weight"])
            if vals and sum(w_list) > 0:
                self.team_ppda[team] = round(float(np.average(vals, weights=w_list)), 2)
            else:
                self.team_ppda[team] = 11.5

        prior_cor = 2.0
        for t in self.teams:
            h_g = df[df["home_team"] == t]
            a_g = df[df["away_team"] == t]
            h_c = h_g.dropna(subset=["home_corners", "away_corners"])
            a_c = a_g.dropna(subset=["home_corners", "away_corners"])
            hcw, acw = h_c["weight"].sum(), a_c["weight"].sum()

            h_cor_att = ((h_c["home_corners"] * h_c["weight"]).sum() + prior_cor * self.avg_home_corners) / ((hcw + prior_cor) * self.avg_home_corners)
            h_cor_def = ((h_c["away_corners"] * h_c["weight"]).sum() + prior_cor * self.avg_away_corners) / ((hcw + prior_cor) * self.avg_away_corners)
            a_cor_att = ((a_c["away_corners"] * a_c["weight"]).sum() + prior_cor * self.avg_away_corners) / ((acw + prior_cor) * self.avg_away_corners)
            a_cor_def = ((a_c["home_corners"] * a_c["weight"]).sum() + prior_cor * self.avg_home_corners) / ((acw + prior_cor) * self.avg_home_corners)

            tot_sot = (h_g["home_sot"].fillna(0) * h_g["weight"]).sum() + (a_g["away_sot"].fillna(0) * a_g["weight"]).sum()
            tot_sh = (h_g["home_shots"].fillna(0) * h_g["weight"]).sum() + (a_g["away_shots"].fillna(0) * a_g["weight"]).sum()
            sot_ratio = float(tot_sot / tot_sh) if tot_sh > 0 else 0.33

            self.team_stats[t] = {
                "elo": round(self.elo_ratings[t], 1),
                "ppda": self.team_ppda[t],
                "sot_ratio": round(sot_ratio, 4),
                "home_attack": self.home_alpha[t],
                "home_defense": self.home_beta[t],
                "away_attack": self.away_alpha[t],
                "away_defense": self.away_beta[t],
                "home_cor_att": h_cor_att,
                "home_cor_def": h_cor_def,
                "away_cor_att": a_cor_att,
                "away_cor_def": a_cor_def,
                "matches_played": len(h_g) + len(a_g),
            }

    def list_teams(self):
        return self.teams

    def get_team_ratings(self) -> pd.DataFrame:
        rows = []
        for t in self.teams:
            ha, hb = self.home_alpha[t], self.home_beta[t]
            aa, ab = self.away_alpha[t], self.away_beta[t]
            net = ((ha / hb) + (aa / ab)) / 2.0
            rows.append({
                "球隊": t,
                "動態 Elo": round(self.elo_ratings[t], 0),
                "PPDA 壓迫": self.team_ppda.get(t, 11.5),
                "射正率": f"{self.team_stats[t]['sot_ratio']*100:.1f}%",
                "主場攻/防 (α/β)": f"{ha:.2f} / {hb:.2f}",
                "客場攻/防 (α/β)": f"{aa:.2f} / {ab:.2f}",
                "綜合淨戰力": round(net, 3),
            })
        return pd.DataFrame(rows).sort_values("動態 Elo", ascending=False).reset_index(drop=True)

    @staticmethod
    def _poisson_pmf_vec(lam: float, max_goals: int) -> np.ndarray:
        k = np.arange(max_goals, dtype=float)
        lam_safe = max(1e-9, float(lam))
        return np.exp(-lam_safe + k * np.log(lam_safe) - gammaln(k + 1.0))

    @staticmethod
    def _nbinom_pmf_vec(lam: float, max_goals: int, dispersion: float = 0.16) -> np.ndarray:
        k = np.arange(max_goals, dtype=float)
        r = 1.0 / dispersion
        lam_safe = max(1e-9, float(lam))
        p = r / (r + lam_safe)
        log_pmf = gammaln(k + r) - gammaln(r) - gammaln(k + 1.0) + r * np.log(p) + k * np.log(1.0 - p)
        return np.exp(log_pmf)

    @classmethod
    def _nbinom_matrix(cls, lam_h: float, mu_a: float, max_goals: int = DEFAULT_MAX_GOALS, dispersion: float = 0.16) -> np.ndarray:
        h_probs = cls._nbinom_pmf_vec(lam_h, max_goals, dispersion=dispersion)
        a_probs = cls._nbinom_pmf_vec(mu_a, max_goals, dispersion=dispersion)
        mat = np.outer(h_probs, a_probs)
        return mat / mat.sum()

    @classmethod
    def build_blended_matrix(
        cls,
        lam_home: float,
        mu_away: float,
        rho: float = -0.08,
        nb_weight: float = 0.15,
        max_goals: int = DEFAULT_MAX_GOALS,
    ) -> np.ndarray:
        h_pmf = cls._poisson_pmf_vec(lam_home, max_goals)
        a_pmf = cls._poisson_pmf_vec(mu_away, max_goals)
        dc_mat = np.outer(h_pmf, a_pmf)
        if max_goals >= 2:
            dc_mat[0, 0] *= max(0.0, 1.0 - lam_home * mu_away * rho)
            dc_mat[0, 1] *= max(0.0, 1.0 + lam_home * rho)
            dc_mat[1, 0] *= max(0.0, 1.0 + mu_away * rho)
            dc_mat[1, 1] *= max(0.0, 1.0 - rho)
        dc_mat /= dc_mat.sum()

        nb_mat = cls._nbinom_matrix(lam_home, mu_away, max_goals=max_goals, dispersion=0.18)
        blended = (1.0 - nb_weight) * dc_mat + nb_weight * nb_mat
        return blended / blended.sum()

    def get_score_matrix(self, home_team: str, away_team: str, max_goals: int = DEFAULT_MAX_GOALS) -> tuple:
        if home_team not in self.home_alpha or away_team not in self.away_alpha:
            raise ValueError(f"找不到球隊：{home_team} 或 {away_team}")

        lam_home = self.home_alpha[home_team] * self.away_beta[away_team] * self.gamma
        mu_away = self.away_alpha[away_team] * self.home_beta[home_team]
        nb_weight = 0.45 if (self.league == "GER-Bundesliga" or (lam_home + mu_away) > 3.10) else 0.15
        blended_matrix = self.build_blended_matrix(lam_home, mu_away, rho=self.rho, nb_weight=nb_weight, max_goals=max_goals)
        return blended_matrix, lam_home, mu_away

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        home_rest_days: int = 6,
        away_rest_days: int = 6,
        home_formation: str = "標準 / 未知",
        away_formation: str = "標準 / 未知",
        injury_adj: dict = None,
        max_goals: int = DEFAULT_MAX_GOALS,
    ) -> dict:
        if home_team not in self.home_alpha or away_team not in self.away_alpha:
            raise ValueError(f"找不到球隊：{home_team} 或 {away_team}")

        base_lam_h = self.home_alpha[home_team] * self.away_beta[away_team] * self.gamma
        base_mu_a = self.away_alpha[away_team] * self.home_beta[home_team]

        rest_adj = get_rest_fatigue_adjustment(home_rest_days, away_rest_days)
        form_adj = get_formation_matchup_adjustment(home_formation, away_formation)

        inj = injury_adj or {"h_att_mult": 1.0, "h_def_mult": 1.0, "a_att_mult": 1.0, "a_def_mult": 1.0}
        h_inj_mult = inj.get("h_att_mult", 1.0) * inj.get("a_def_mult", 1.0)
        a_inj_mult = inj.get("a_att_mult", 1.0) * inj.get("h_def_mult", 1.0)

        lam_home = base_lam_h * rest_adj["h_lambda_mult"] * form_adj["h_lambda_mult"] * h_inj_mult
        mu_away = base_mu_a * rest_adj["a_lambda_mult"] * form_adj["a_lambda_mult"] * a_inj_mult

        h_ppda = self.team_ppda.get(home_team, 11.5)
        a_ppda = self.team_ppda.get(away_team, 11.5)
        if h_ppda < 9.5 and a_ppda < 9.5:
            lam_home *= 1.03
            mu_away *= 1.03
            press_note = f"🔥 雙高位逼搶對攻（主 PPDA {h_ppda} vs 客 PPDA {a_ppda}，節奏加快有利大球）"
        elif h_ppda > 13.5 and a_ppda > 13.5:
            lam_home *= 0.96
            mu_away *= 0.96
            press_note = f"🛡️ 雙低位保守陣地戰（主 PPDA {h_ppda} vs 客 PPDA {a_ppda}，節奏偏慢）"
        else:
            press_note = f"⚖️ 壓迫強度均衡（主 PPDA {h_ppda} vs 客 PPDA {a_ppda}，數值越低代表前場逼搶越兇）"

        is_high_var = (self.league == "GER-Bundesliga") or ((lam_home + mu_away) > 3.10)
        nb_weight = 0.45 if is_high_var else 0.15
        matrix = self.build_blended_matrix(lam_home, mu_away, rho=self.rho, nb_weight=nb_weight, max_goals=max_goals)

        h_stats = self.team_stats[home_team]
        a_stats = self.team_stats[away_team]
        exp_home_corners = h_stats["home_cor_att"] * a_stats["away_cor_def"] * self.avg_home_corners * form_adj["cor_mult"]
        exp_away_corners = a_stats["away_cor_att"] * h_stats["home_cor_def"] * self.avg_away_corners * form_adj["cor_mult"]
        exp_total_corners = exp_home_corners + exp_away_corners

        prob_home = float(np.sum(np.tril(matrix, -1)))
        prob_draw = float(np.trace(matrix))
        prob_away = float(np.sum(np.triu(matrix, 1)))
        prob_over_25 = self.calc_total_over_prob(matrix, 2.5)

        scores = [(f"{i}-{j}", float(matrix[i, j])) for i in range(max_goals) for j in range(max_goals)]
        scores.sort(key=lambda x: x[1], reverse=True)

        fair_odds = {
            "主勝 (1)": round(1.0 / prob_home, 2) if prob_home > 0 else None,
            "和局 (X)": round(1.0 / prob_draw, 2) if prob_draw > 0 else None,
            "客勝 (2)": round(1.0 / prob_away, 2) if prob_away > 0 else None,
            "入球大 (2.5)": round(1.0 / prob_over_25, 2) if prob_over_25 > 0 else None,
            "入球細 (2.5)": round(1.0 / (1.0 - prob_over_25), 2) if (1.0 - prob_over_25) > 0 else None,
        }

        return {
            "match": f"{home_team} vs {away_team}",
            "home_elo": round(self.elo_ratings[home_team], 0),
            "away_elo": round(self.elo_ratings[away_team], 0),
            "home_ppda": h_ppda,
            "away_ppda": a_ppda,
            "press_note": press_note,
            "sot_efficiency_diff": round(h_stats["sot_ratio"] - a_stats["sot_ratio"], 4),
            "dist_mode": f"Dixon-Coles ({int((1-nb_weight)*100)}%) + 負二項厚尾 ({int(nb_weight*100)}%)",
            "matrix": matrix,
            "base_lambda_home": round(base_lam_h, 2),
            "base_lambda_away": round(base_mu_a, 2),
            "lambda_home": round(lam_home, 2),
            "lambda_away": round(mu_away, 2),
            "exp_home_corners": round(exp_home_corners, 1),
            "exp_away_corners": round(exp_away_corners, 1),
            "exp_total_corners": round(exp_total_corners, 1),
            "prob_home": prob_home,
            "prob_draw": prob_draw,
            "prob_away": prob_away,
            "prob_over_25": prob_over_25,
            "prob_under_25": 1.0 - prob_over_25,
            "fair_odds": fair_odds,
            "top_scores": scores[:5],
            "rest_note": rest_adj["rest_note"],
            "tactical_note": form_adj["tactical_note"],
        }

    @staticmethod
    def calc_total_over_prob(matrix: np.ndarray, line: float) -> float:
        max_g = matrix.shape[0]
        return float(sum(matrix[i, j] for i in range(max_g) for j in range(max_g) if (i + j) > line))

    @staticmethod
    def calc_corner_over_prob(exp_total_corners: float, line: float) -> float:
        return float(1.0 - poisson.cdf(int(np.floor(line)), exp_total_corners))

    @staticmethod
    def evaluate_asian_handicap_ev(
        matrix: np.ndarray,
        line: float,
        odd: float,
        side: str = "home",
        opp_odd: float = None,
        mod_w: float = None,
    ) -> dict:
        """
        評估亞洲讓球 EV（line 永遠為主隊視角盤口）。
        若提供 opp_odd 與 mod_w，會執行市場去水融合校準。
        """
        if side == "home":
            home_odd, away_odd = odd, (opp_odd if opp_odd is not None else 0.0)
        else:
            home_odd, away_odd = (opp_odd if opp_odd is not None else 0.0), odd
        return evaluate_asian_handicap(matrix, line, home_odd, away_odd, side=side, mod_w=mod_w)

    @staticmethod
    def evaluate_ou_ev(
        matrix: np.ndarray,
        line: float,
        over_odd: float,
        under_odd: float,
        side: str = "over",
        mod_w: float = 0.30,
    ) -> dict:
        return evaluate_over_under(matrix, line, over_odd, under_odd, side=side, mod_w=mod_w)

    @staticmethod
    def evaluate_hhad_probs(matrix: np.ndarray, handicap: int) -> dict:
        max_g = matrix.shape[0]
        p_h, p_d, p_a = 0.0, 0.0, 0.0
        for i in range(max_g):
            for j in range(max_g):
                adj_diff = (i + handicap) - j
                if adj_diff > 0:
                    p_h += matrix[i, j]
                elif adj_diff == 0:
                    p_d += matrix[i, j]
                else:
                    p_a += matrix[i, j]
        return {"讓球主勝": float(p_h), "讓球和": float(p_d), "讓球客勝": float(p_a)}


def analyze_in_play_match(
    minute: int,
    h_goals: int,
    a_goals: int,
    h_poss: float,
    h_shots: int,
    a_shots: int,
    h_sot: int,
    a_sot: int,
    h_corners: int,
    a_corners: int,
    h_attacks: int,
    a_attacks: int,
    h_dangerous: int,
    a_dangerous: int,
    h_big_chances: int,
    a_big_chances: int,
    pre_lam_h: float = 1.45,
    pre_lam_a: float = 1.15,
    h_red_cards: int = 0,
    a_red_cards: int = 0,
) -> dict:
    """
    貝氏先驗平滑走地模型：
    結合賽前預期入球先驗 (pre_lam_h / pre_lam_a) 與場上即時 Live xG，
    解決開賽前 20 分鐘線性外推爆衝問題，並納入紅牌人數差修正。
    """
    elapsed = max(1, min(90, int(minute)))
    rem_mins = max(1, 90 - elapsed)
    late_boost = 1.12 if elapsed >= 65 else 1.02

    h_other_sot = max(0, h_sot - h_big_chances)
    h_off_shots = max(0, h_shots - h_sot)
    live_xg_h = (h_big_chances * 0.38) + (h_other_sot * 0.16) + (h_off_shots * 0.03) + (h_dangerous * 0.008)

    a_other_sot = max(0, a_sot - a_big_chances)
    a_off_shots = max(0, a_shots - a_sot)
    live_xg_a = (a_big_chances * 0.38) + (a_other_sot * 0.16) + (a_off_shots * 0.03) + (a_dangerous * 0.008)

    a_poss = 100.0 - h_poss
    h_mom = (h_dangerous * 1.5) + (h_shots * 3.0) + (h_sot * 6.0) + (h_corners * 2.5) + (h_big_chances * 12.0) + (h_poss * 0.3)
    a_mom = (a_dangerous * 1.5) + (a_shots * 3.0) + (a_sot * 6.0) + (a_corners * 2.5) + (a_big_chances * 12.0) + (a_poss * 0.3)
    total_mom = max(1e-5, h_mom + a_mom)
    h_dom_pct = (h_mom / total_mom) * 100.0
    a_dom_pct = 100.0 - h_dom_pct

    # 貝氏先驗平滑（等效先驗權重 35 分鐘，隨比賽進行平滑過渡至即時場上速率）
    prior_mins = 35.0
    prior_rate_h = max(0.2, float(pre_lam_h)) / 90.0
    prior_rate_a = max(0.2, float(pre_lam_a)) / 90.0
    rate_h = ((live_xg_h + prior_mins * prior_rate_h) / (elapsed + prior_mins)) * late_boost
    rate_a = ((live_xg_a + prior_mins * prior_rate_a) / (elapsed + prior_mins)) * late_boost

    # 紅牌修正（每少打一人：己方進攻 *0.78，對手進攻 *1.24）
    h_red = max(0, int(h_red_cards))
    a_red = max(0, int(a_red_cards))
    if h_red > 0:
        rate_h *= 0.78 ** h_red
        rate_a *= 1.24 ** h_red
    if a_red > 0:
        rate_a *= 0.78 ** a_red
        rate_h *= 1.24 ** a_red

    # 比賽進入 30 分鐘後，若落後/平手且場上壓制力強才給予追分加成（避免開賽初段雜訊放大）
    if elapsed >= 30:
        if h_goals <= a_goals and h_dom_pct >= 62.0:
            rate_h *= 1.12
        if a_goals <= h_goals and a_dom_pct >= 62.0:
            rate_a *= 1.12

    rem_lam_h = rate_h * rem_mins
    rem_lam_a = rate_a * rem_mins
    rem_total_goals = rem_lam_h + rem_lam_a

    # 角球同樣套用溫和先驗（預設全場 9.5 角球）避免前 10 分鐘失真
    prior_cor_rate = 9.5 / 90.0
    cor_rate = ((h_corners + a_corners + 20.0 * prior_cor_rate) / (elapsed + 20.0)) * (1.10 if elapsed >= 65 else 1.0)
    rem_corners = cor_rate * rem_mins

    max_rem = 7
    mat = np.outer([poisson.pmf(i, rem_lam_h) for i in range(max_rem)], [poisson.pmf(j, rem_lam_a) for j in range(max_rem)])
    mat /= mat.sum()
    p_next_goal_any = 1.0 - float(mat[0, 0])
    p_rem_over_05 = p_next_goal_any
    p_rem_over_15 = 1.0 - float(mat[0, 0] + mat[1, 0] + mat[0, 1])

    p_final_h, p_final_d, p_final_a = 0.0, 0.0, 0.0
    for i in range(max_rem):
        for j in range(max_rem):
            fh, fa = h_goals + i, a_goals + j
            if fh > fa:
                p_final_h += float(mat[i, j])
            elif fh == fa:
                p_final_d += float(mat[i, j])
            else:
                p_final_a += float(mat[i, j])

    signals = []
    if h_red > a_red:
        signals.append(f"🟥 **人數劣勢警示**：主隊少打 {h_red - a_red} 人，防守失球風險大幅上升，慎防客隊反撲。")
    elif a_red > h_red:
        signals.append(f"🟥 **人數優勢訊號**：客隊少打 {a_red - h_red} 人，主隊進攻空間與大球機率顯著上升。")

    if h_dom_pct >= 65.0 and (live_xg_h - live_xg_a) >= 0.45:
        if h_goals <= a_goals:
            signals.append(f"🔥 **強烈建議：走地主隊讓球 / 主隊下一球**（主隊場上壓制力達 {h_dom_pct:.0f}%，Live xG {live_xg_h:.2f} vs {live_xg_a:.2f} 卻未領先，存在明顯『得勢未得分』價值）")
        else:
            signals.append(f"✅ **建議：走地主隊讓球**（主隊全面掌控局面，動能佔比 {h_dom_pct:.0f}%，客隊反撲威脅極低）")
    elif a_dom_pct >= 65.0 and (live_xg_a - live_xg_h) >= 0.45:
        if a_goals <= h_goals:
            signals.append(f"🔥 **強烈建議：走地客隊讓球 / 客隊下一球**（客隊反客為主壓制力達 {a_dom_pct:.0f}%，Live xG {live_xg_a:.2f} vs {live_xg_h:.2f}，具備極高追平或反超動能）")
        else:
            signals.append(f"✅ **建議：走地客隊讓球**（客隊攻勢完全主導比賽，動能佔比 {a_dom_pct:.0f}%）")
    else:
        signals.append("⚖️ **讓球方向：雙方攻守勢均力敵**（場上動能接近，不建議強追讓球方，優先考慮受讓方或轉戰入球/角球盤）")

    if rem_total_goals >= 1.15 and p_rem_over_05 >= 0.68:
        signals.append(f"⚽ **入球大細：偏好多入球（追走地大球）**（剩餘時間預期再入 **{rem_total_goals:.2f}** 球，再出現至少 1 球機率高達 **{p_rem_over_05*100:.1f}%**，至少 2 球機率 **{p_rem_over_15*100:.1f}%**）")
    elif rem_total_goals <= 0.55 and elapsed >= 55:
        signals.append(f"🧊 **入球大細：偏好少入球（走地細球）**（雙方禁區創造力低迷，剩餘時間預期入球僅 **{rem_total_goals:.2f}** 球，無球收場機率高）")
    else:
        signals.append(f"📊 **入球大細：中性節奏**（剩餘時間預期再入 **{rem_total_goals:.2f}** 球，再入一球機率 **{p_rem_over_05*100:.1f}%**，建議等高水再切入）")

    total_exp_corners = h_corners + a_corners + rem_corners
    if (h_dangerous + a_dangerous) / elapsed >= 1.15 and rem_corners >= 3.2:
        signals.append(f"🚩 **角球方向：看好走地角球大**（危險進攻頻率極高，預計全場總角球達 **{total_exp_corners:.1f}** 球，剩餘時間預計再刷 **{rem_corners:.1f}** 個角球）")
    elif rem_corners <= 2.0 and elapsed >= 60:
        signals.append(f"🛑 **角球方向：偏好看好角球細**（邊路推進停滯，預計全場總角球僅 **{total_exp_corners:.1f}** 球）")

    return {
        "live_xg_h": round(live_xg_h, 2),
        "live_xg_a": round(live_xg_a, 2),
        "h_dom_pct": round(h_dom_pct, 1),
        "a_dom_pct": round(a_dom_pct, 1),
        "rem_lam_h": round(rem_lam_h, 2),
        "rem_lam_a": round(rem_lam_a, 2),
        "rem_total_goals": round(rem_total_goals, 2),
        "p_rem_over_05": p_rem_over_05,
        "p_rem_over_15": p_rem_over_15,
        "rem_corners": round(rem_corners, 1),
        "total_exp_corners": round(total_exp_corners, 1),
        "p_final_h": p_final_h,
        "p_final_d": p_final_d,
        "p_final_a": p_final_a,
        "signals": signals,
    }
