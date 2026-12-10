import json
import pickle
import re
import warnings
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit

try:
    from config import DATA_DIR, ENRICHED_FEATURES_PATH, FEATURES_PATH, LEAGUE_CALIBRATION, PKL_MODEL_PATH
except ImportError:
    from src.config import DATA_DIR, ENRICHED_FEATURES_PATH, FEATURES_PATH, LEAGUE_CALIBRATION, PKL_MODEL_PATH

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_LGB = False

MODEL_OUT_PATH = ENRICHED_FEATURES_PATH
LEARNED_WEIGHTS_PATH = DATA_DIR / "league_blend_weights.json"

# 三分類 (H/D/A) 殘差模型賽前無洩漏特徵清單
FEATURE_COLS = [
    "elo_diff",
    "xg_lam_diff",
    "xg_lam_sum",
    "sot_efficiency_diff",
    "dc_prob_home",
    "dc_prob_draw",
    "dc_prob_away",
    "mkt_prob_home",
    "mkt_prob_draw",
    "mkt_prob_away",
    "ah_line",
    "ah_eu_divergence",
    "market_overround",
    "rest_days_diff",
]

# 大小球 (Over 2.5) 專用殘差模型賽前特徵清單
OU_FEATURE_COLS = [
    "elo_diff",
    "xg_lam_diff",
    "xg_lam_sum",
    "sot_efficiency_diff",
    "dc_prob_over25",
    "mkt_prob_over25",
    "ah_line",
    "market_overround",
    "rest_days_diff",
]

_DATE_IN_ID_RE = re.compile(r"(\d{2}/\d{2}/\d{4})")


def extract_match_dates(df: pd.DataFrame) -> pd.Series:
    """優先讀取明確的 match_date 欄位（YYYY-MM-DD），否則從 match_id 擷取 DD/MM/YYYY。"""
    if "match_date" in df.columns:
        parsed = pd.to_datetime(df["match_date"], errors="coerce")
        if parsed.notna().all():
            return parsed
    else:
        parsed = pd.Series(pd.NaT, index=df.index)

    missing = parsed.isna()
    if missing.any() and "match_id" in df.columns:
        extracted = df.loc[missing, "match_id"].astype(str).str.extract(_DATE_IN_ID_RE)[0]
        parsed.loc[missing] = pd.to_datetime(extracted, format="%d/%m/%Y", errors="coerce")
    return parsed


def _build_regressor(seed: int = 42):
    if HAS_LGB:
        return lgb.LGBMRegressor(
            objective="regression",
            n_estimators=80,
            learning_rate=0.03,
            num_leaves=7,
            min_child_samples=15,
            colsample_bytree=0.8,
            subsample=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=seed,
            verbose=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=80,
        learning_rate=0.03,
        max_leaf_nodes=7,
        min_samples_leaf=15,
        l2_regularization=2.0,
        random_state=seed,
    )


def train_and_evaluate_residual_model(
    features_path: Path = None,
    model_out_path: Path = None,
    pkl_path: Path = None,
):
    """
    訓練升級版第二層多目標殘差樹模型：
    1. 三分類 1X2 殘差模型（同時校準 H / D / A，並正規化為合法機率分佈）。
    2. 大小球 (Over 2.5) 殘差模型（僅以具備 O/U 賠率之樣本訓練）。
    3. 打包各聯賽最佳化融合權重（league_blend_weights）進同一模型檔供線上快取推論。
    """
    src_path = Path(features_path) if features_path is not None else FEATURES_PATH
    out_csv = Path(model_out_path) if model_out_path is not None else MODEL_OUT_PATH
    out_pkl = Path(pkl_path) if pkl_path is not None else PKL_MODEL_PATH

    if not src_path.exists():
        raise FileNotFoundError(f"找不到 {src_path}，請先執行 `python src/backtest.py`。")

    df = pd.read_csv(src_path)
    df["dt"] = extract_match_dates(df)
    df = df.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)

    for col in set(FEATURE_COLS + OU_FEATURE_COLS):
        if col not in df.columns:
            df[col] = 0.0

    df.to_csv(out_csv, index=False)

    X = df[FEATURE_COLS].fillna(0.0).astype(float)
    y_res_h = df["residual_home"].astype(float)
    y_res_d = df["residual_draw"].astype(float) if "residual_draw" in df.columns else pd.Series(0.0, index=df.index)
    y_res_a = df["residual_away"].astype(float) if "residual_away" in df.columns else pd.Series(0.0, index=df.index)

    y_true_3way = np.column_stack([
        (y_res_h + df["dc_prob_home"]).round().clip(0, 1).values,
        (y_res_d + df["dc_prob_draw"]).round().clip(0, 1).values,
        (y_res_a + df["dc_prob_away"]).round().clip(0, 1).values,
    ])

    tscv = TimeSeriesSplit(n_splits=5)
    oof_h = np.zeros(len(df))
    oof_d = np.zeros(len(df))
    oof_a = np.zeros(len(df))
    valid_mask = np.zeros(len(df), dtype=bool)

    engine_name = "LightGBM (Multi-Target 3-Way + O/U)" if HAS_LGB else "HistGradientBoostingRegressor"
    print(f"啟動無洩漏多目標第二層殘差模型訓練 ({engine_name})，共 {len(df)} 筆樣本...\n")

    for fold, (tr, va) in enumerate(tscv.split(X)):
        mh = _build_regressor(seed=42 + fold).fit(X.iloc[tr], y_res_h.iloc[tr])
        md = _build_regressor(seed=142 + fold).fit(X.iloc[tr], y_res_d.iloc[tr])
        ma = _build_regressor(seed=242 + fold).fit(X.iloc[tr], y_res_a.iloc[tr])
        oof_h[va] = mh.predict(X.iloc[va])
        oof_d[va] = md.predict(X.iloc[va])
        oof_a[va] = ma.predict(X.iloc[va])
        valid_mask[va] = True

    dc_3 = df.loc[valid_mask, ["dc_prob_home", "dc_prob_draw", "dc_prob_away"]].values
    mkt_3 = df.loc[valid_mask, ["mkt_prob_home", "mkt_prob_draw", "mkt_prob_away"]].values
    adj_3 = np.clip(
        dc_3 + 0.65 * np.column_stack([oof_h[valid_mask], oof_d[valid_mask], oof_a[valid_mask]]),
        0.02,
        0.96,
    )
    adj_3 = adj_3 / adj_3.sum(axis=1, keepdims=True)
    y_val_3 = y_true_3way[valid_mask]

    def _multiclass_metrics(p, y):
        p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
        brier = float(np.mean(np.sum((p_c - y) ** 2, axis=1)))
        ll = float(-np.mean(np.sum(y * np.log(p_c), axis=1)))
        return brier, ll

    b_dc, l_dc = _multiclass_metrics(dc_3, y_val_3)
    b_ml, l_ml = _multiclass_metrics(adj_3, y_val_3)
    b_mk, l_mk = _multiclass_metrics(mkt_3, y_val_3)

    print("=" * 72)
    print("【三分類 1X2 殘差修正：嚴格時間序列樣本外驗證 (Out-Of-Fold)】")
    print(f"1. 純 Dixon-Coles 基準       -> 3-Way Brier: {b_dc:.4f} | LogLoss: {l_dc:.4f}")
    print(f"2. Dixon-Coles + 三分類殘差  -> 3-Way Brier: {b_ml:.4f} | LogLoss: {l_ml:.4f}  (變化: {b_ml - b_dc:+.4f})")
    print(f"3. 市場去水基準              -> 3-Way Brier: {b_mk:.4f} | LogLoss: {l_mk:.4f}")
    print("=" * 72)

    # 訓練全量三分類正式模型
    final_h = _build_regressor(seed=42).fit(X, y_res_h)
    final_d = _build_regressor(seed=142).fit(X, y_res_d)
    final_a = _build_regressor(seed=242).fit(X, y_res_a)

    # 訓練大小球 (Over 2.5) 殘差模型
    final_ou = None
    b_ou_dc = b_ou_ml = None
    if "residual_over25" in df.columns and "has_ou25_odds" in df.columns:
        ou_df = df[df["has_ou25_odds"] == 1].reset_index(drop=True)
        if len(ou_df) >= 200:
            X_ou = ou_df[OU_FEATURE_COLS].fillna(0.0).astype(float)
            y_ou_res = ou_df["residual_over25"].astype(float)
            y_ou_true = (y_ou_res + ou_df["dc_prob_over25"]).round().clip(0, 1).astype(int)
            oof_ou = np.zeros(len(ou_df))
            v_ou = np.zeros(len(ou_df), dtype=bool)
            for fold, (tr, va) in enumerate(tscv.split(X_ou)):
                m_ou = _build_regressor(seed=342 + fold).fit(X_ou.iloc[tr], y_ou_res.iloc[tr])
                oof_ou[va] = m_ou.predict(X_ou.iloc[va])
                v_ou[va] = True
            p_ou_dc = ou_df.loc[v_ou, "dc_prob_over25"].values
            p_ou_ml = np.clip(p_ou_dc + 0.65 * oof_ou[v_ou], 0.03, 0.97)
            b_ou_dc = brier_score_loss(y_ou_true.loc[v_ou], p_ou_dc)
            b_ou_ml = brier_score_loss(y_ou_true.loc[v_ou], p_ou_ml)
            print(f"【大小球 O/U 2.5 殘差模型】樣本 {len(ou_df)} 場 -> Brier: {b_ou_dc:.4f} -> {b_ou_ml:.4f} ({b_ou_ml - b_ou_dc:+.4f})")
            final_ou = _build_regressor(seed=342).fit(X_ou, y_ou_res)

    learned_weights = {}
    if LEARNED_WEIGHTS_PATH.exists():
        try:
            with open(LEARNED_WEIGHTS_PATH, "r", encoding="utf-8") as f:
                learned_weights = json.load(f)
        except Exception:
            learned_weights = {}

    bundle = {
        "model": final_h,  # 向後相容鍵值
        "models_3way": {"h": final_h, "d": final_d, "a": final_a},
        "model_ou25": final_ou,
        "features": FEATURE_COLS,
        "ou_features": OU_FEATURE_COLS,
        "league_blend_weights": learned_weights,
    }
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, "wb") as f:
        pickle.dump(bundle, f)
    _load_model_bundle_cached.cache_clear()
    print(f"正式環境多目標殘差模型已匯出至：{out_pkl.resolve()}")
    return {
        "n_samples": len(df),
        "brier_3way_dc": b_dc,
        "brier_3way_ml": b_ml,
        "brier_3way_mkt": b_mk,
        "brier_ou_dc": b_ou_dc,
        "brier_ou_ml": b_ou_ml,
    }


@lru_cache(maxsize=4)
def _load_model_bundle_cached(path_str: str, mtime: float) -> dict:
    with open(path_str, "rb") as f:
        return pickle.load(f)


def _get_bundle(pkl_path: Path = None) -> dict | None:
    target = Path(pkl_path) if pkl_path is not None else PKL_MODEL_PATH
    if not target.exists():
        return None
    try:
        return _load_model_bundle_cached(str(target), target.stat().st_mtime)
    except Exception:
        return None


def get_learned_blend_weights(league: str, pkl_path: Path = None) -> tuple[float, float]:
    """取得各聯賽經 LogLoss 最小化學習的最適融合權重 (w_1x2, w_ou)，無則退回 config 預設值。"""
    default_cfg = LEAGUE_CALIBRATION.get(league, {"mod_w_1x2": 0.25, "ou_mod_w": 0.28})
    bundle = _get_bundle(pkl_path)
    if bundle and isinstance(bundle.get("league_blend_weights"), dict):
        lw = bundle["league_blend_weights"].get(league)
        if lw:
            return float(lw.get("mod_w_1x2", default_cfg["mod_w_1x2"])), float(lw.get("ou_mod_w", default_cfg["ou_mod_w"]))
    return float(default_cfg["mod_w_1x2"]), float(default_cfg["ou_mod_w"])


def predict_3way_residual_adjustment(feature_dict: dict, pkl_path: Path = None) -> tuple[float, float, float]:
    """回傳 (ΔP_home, ΔP_draw, ΔP_away) 三分類殘差修正值。"""
    bundle = _get_bundle(pkl_path)
    if not bundle:
        return 0.0, 0.0, 0.0
    try:
        cols = bundle["features"]
        row_df = pd.DataFrame([{c: float(feature_dict.get(c, 0.0)) for c in cols}])
        models_3 = bundle.get("models_3way")
        if models_3:
            dh = round(0.65 * float(models_3["h"].predict(row_df)[0]), 4)
            dd = round(0.65 * float(models_3["d"].predict(row_df)[0]), 4)
            da = round(0.65 * float(models_3["a"].predict(row_df)[0]), 4)
            return dh, dd, da
        dh = round(0.65 * float(bundle["model"].predict(row_df)[0]), 4)
        return dh, round(-0.3 * dh, 4), round(-0.7 * dh, 4)
    except Exception:
        return 0.0, 0.0, 0.0


def predict_over25_residual_adjustment(feature_dict: dict, pkl_path: Path = None) -> float:
    """回傳大 2.5 球機率的殘差修正值 (ΔP_over25)。"""
    bundle = _get_bundle(pkl_path)
    if not bundle or not bundle.get("model_ou25"):
        return 0.0
    try:
        cols = bundle.get("ou_features", OU_FEATURE_COLS)
        row_df = pd.DataFrame([{c: float(feature_dict.get(c, 0.0)) for c in cols}])
        return round(0.65 * float(bundle["model_ou25"].predict(row_df)[0]), 4)
    except Exception:
        return 0.0


def predict_home_residual_adjustment(feature_dict: dict, pkl_path: Path = None) -> float:
    """向後相容介面：回傳主勝機率的殘差修正值 (ΔP_home)。"""
    dh, _, _ = predict_3way_residual_adjustment(feature_dict, pkl_path=pkl_path)
    return dh


if __name__ == "__main__":
    train_and_evaluate_residual_model()
