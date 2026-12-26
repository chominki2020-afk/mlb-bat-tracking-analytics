"""Chronological validation of the bat-tracking metrics (RQ1-RQ4).

RQ1  Year-to-year repeatability of 13 batter metrics.
RQ2  Incremental forecasting: fit on 2024->2025 pairs only, score blind on 2025->2026 pairs.
RQ3  Low-IVB changeup trend and swing-plane matching.
RQ4  Within-batter swing changes versus outcome changes (observational, not causal proof).

Usage:
    python src/02_validate_bat_tracking.py --mode {full,sample} [--data-dir DIR] [--results-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_BOOTSTRAP = 1000
ALPHA = 0.05

THRESHOLDS = {
    "full": {"qualified": 250, "plane": 50, "height": 30},
    "sample": {"qualified": 100, "plane": 10, "height": 5},
}

REPEATABILITY_METRICS = [
    "avg_bat_speed", "fast_swing_pct", "avg_swing_length", "avg_attack_angle",
    "ideal_attack_angle_pct", "avg_swing_path_tilt", "avg_attack_direction",
    "avg_intercept_x", "avg_intercept_y", "whiff_pct", "hard_hit_pct",
    "barrel_pct", "avg_xwobacon",
]

TARGETS = {
    "next_xwobacon": "avg_xwobacon",
    "next_barrel_pct": "barrel_pct",
    "next_hard_hit_pct": "hard_hit_pct",
    "next_whiff_pct": "whiff_pct",
}
BATTED_BALL = ["avg_ev_bip", "hard_hit_pct", "barrel_pct", "avg_launch_angle_bip"]
BAT_SPEED = ["avg_bat_speed", "avg_swing_length", "fast_swing_pct"]
SWING_GEOMETRY = [
    "avg_attack_angle", "ideal_attack_angle_pct", "avg_swing_path_tilt",
    "avg_attack_direction", "avg_intercept_x", "avg_intercept_y",
]

MECHANIC_DELTAS = {
    "delta_bat_speed": "avg_bat_speed",
    "delta_swing_length": "avg_swing_length",
    "delta_attack_angle": "avg_attack_angle",
    "delta_ideal_aa_pct": "ideal_attack_angle_pct",
    "delta_swing_path_tilt": "avg_swing_path_tilt",
    "delta_intercept_y": "avg_intercept_y",
}
OUTCOME_DELTAS = {
    "delta_xwobacon": "avg_xwobacon",
    "delta_barrel_pct": "barrel_pct",
    "delta_hard_hit_pct": "hard_hit_pct",
    "delta_whiff_pct": "whiff_pct",
}

ATTACK_ANGLE_BIN = """CASE
    WHEN attack_angle < 2 THEN '1: Steep Down (<2°)'
    WHEN attack_angle < 8 THEN '2: Flat (2-8°)'
    WHEN attack_angle < 14 THEN '3: Ideal Low (8-14°)'
    WHEN attack_angle <= 20 THEN '4: Ideal High (14-20°)'
    ELSE '5: Uppercut (>20°)' END"""
HARD_HIT_PCT = """100.0 * SUM(is_hard_hit)
    / NULLIF(COUNT(*) FILTER (WHERE is_bip = 1 AND launch_speed IS NOT NULL), 0)"""


def sql_path(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def season_pairs(seasons: pd.DataFrame, y1: int, y2: int, min_swings: int) -> pd.DataFrame:
    qualified = seasons[seasons["n_comp_swings"] >= min_swings]
    first = qualified[qualified["game_year"] == y1]
    second = qualified[qualified["game_year"] == y2].drop(columns=["batter_name", "bat_side"])
    return first.merge(second, on="batter_id", suffixes=("_y1", "_y2"), validate="one_to_one")


def repeatability(pairs_by_window: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for metric in REPEATABILITY_METRICS:
        for window, pairs in pairs_by_window.items():
            data = pairs[[f"{metric}_y1", f"{metric}_y2"]].dropna()
            a, b = data.iloc[:, 0].to_numpy(), data.iloc[:, 1].to_numpy()
            n = len(data)
            r = stats.pearsonr(a, b).statistic
            half_width = stats.norm.ppf(0.975) / np.sqrt(n - 3)
            rows.append({
                "metric": metric, "pair_window": window, "n_batters": n,
                "pearson_r": r,
                "ci_low_95": np.tanh(np.arctanh(r) - half_width),
                "ci_high_95": np.tanh(np.arctanh(r) + half_width),
                "spearman_rho": stats.spearmanr(a, b).statistic,
                "mean_y1": a.mean(), "mean_y2": b.mean(),
                "delta_mean": b.mean() - a.mean(),
            })
    return pd.DataFrame(rows)


def nested_models(prior: str) -> dict[str, list[str]]:
    m1 = list(dict.fromkeys([prior] + BATTED_BALL))
    m2 = m1 + BAT_SPEED
    return {
        "M0_baseline_prior": [prior],
        "M1_ev_batted_ball": m1,
        "M2_plus_bat_speed": m2,
        "M3_plus_2025_swing_geom": m2 + SWING_GEOMETRY,
    }


def rmse(errors: np.ndarray, axis: int | None = None) -> np.ndarray:
    return np.sqrt(np.mean(errors ** 2, axis=axis))


def bootstrap_p(err_m3: np.ndarray, err_m2: np.ndarray) -> float:
    """One-sided P(RMSE_M3 >= RMSE_M2) over paired resamples of test batters.

    p < 0.05 supports M3 reducing blind-test RMSE relative to M2.
    """
    idx = np.random.default_rng(SEED).integers(0, len(err_m3), size=(N_BOOTSTRAP, len(err_m3)))
    return float(np.mean(rmse(err_m3[idx], axis=1) >= rmse(err_m2[idx], axis=1)))


def m3_verdict(delta: float, p: float) -> str:
    if delta >= 0:
        return "Rejected"
    return "Adopted" if p < ALPHA else "Marginal"


def incremental_forecast(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target, prior in TARGETS.items():
        models = nested_models(prior)
        needed = [f"{c}_y1" for c in models["M3_plus_2025_swing_geom"]] + [f"{prior}_y2"]
        # Complete cases on the largest model keep every model on identical batters.
        tr, te = train[needed].dropna(), test[needed].dropna()
        y_train, y_test = tr[f"{prior}_y2"].to_numpy(), te[f"{prior}_y2"].to_numpy()

        predictions = {}
        for name, features in models.items():
            cols = [f"{c}_y1" for c in features]
            model = Pipeline([
                ("scale", StandardScaler()),
                ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 25))),
            ])
            predictions[name] = model.fit(tr[cols], y_train).predict(te[cols])

        errors = {name: y_test - pred for name, pred in predictions.items()}
        rmses = {name: float(rmse(err)) for name, err in errors.items()}
        for name, pred in predictions.items():
            delta_m2 = rmses[name] - rmses["M2_plus_bat_speed"]
            p, verdict = np.nan, "Baseline"
            if name == "M3_plus_2025_swing_geom":
                p = bootstrap_p(errors[name], errors["M2_plus_bat_speed"])
                verdict = m3_verdict(delta_m2, p)
            rows.append({
                "target": target, "model_name": name, "n_train": len(tr), "n_test": len(te),
                "test_rmse": rmses[name],
                "test_mae": mean_absolute_error(y_test, pred),
                "test_r2": r2_score(y_test, pred),
                "test_pearson_r": stats.pearsonr(y_test, pred).statistic,
                "rmse_delta_vs_m1": rmses[name] - rmses["M1_ev_batted_ball"],
                "rmse_delta_vs_m2": delta_m2,
                "bootstrap_p_vs_m2": p, "bootstrap_p_holm": np.nan, "verdict": verdict,
            })
    df = pd.DataFrame(rows)
    m3_mask = df["model_name"] == "M3_plus_2025_swing_geom"
    pvals = df.loc[m3_mask, "bootstrap_p_vs_m2"].to_numpy()
    order = np.argsort(pvals)
    holm = np.empty_like(pvals)
    running_max = 0.0
    m = len(pvals)
    for rank, idx in enumerate(order):
        adj = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, adj)
        holm[idx] = running_max
    df.loc[m3_mask, "bootstrap_p_holm"] = holm
    return df


def changeup_trend(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute("""
        SELECT game_year, pitch_type, COUNT(*) AS n_pitches,
               AVG(ivb_in) AS avg_ivb_in,
               100.0 * AVG(CASE WHEN ivb_in <= 2.0 THEN 1 WHEN ivb_in > 2.0 THEN 0 END) AS pct_low_ivb_le2,
               AVG(release_speed) AS avg_velo_mph,
               AVG(release_spin_rate) AS avg_rpm,
               100.0 * SUM(is_whiff) / NULLIF(SUM(is_swing), 0) AS whiff_pct,
               AVG(estimated_woba) FILTER (WHERE is_bip = 1) AS bip_xwobacon,
               100.0 * SUM(is_gb) / NULLIF(SUM(is_bip), 0) AS bip_gb_pct
        FROM changeups
        GROUP BY game_year, pitch_type
        ORDER BY pitch_type, game_year
    """).df()


def plane_matching(con: duckdb.DuckDBPyConnection, min_swings: int) -> pd.DataFrame:
    return con.execute(f"""
        SELECT pitch_family, {ATTACK_ANGLE_BIN} AS attack_angle_bin,
               COUNT(*) AS n_swings,
               100.0 * AVG(is_whiff) AS whiff_pct,
               CAST(SUM(is_bip) AS BIGINT) AS n_bip,
               {HARD_HIT_PCT} AS hard_hit_pct,
               100.0 * SUM(is_barrel) / NULLIF(SUM(is_bip), 0) AS barrel_pct,
               AVG(estimated_woba) FILTER (WHERE is_bip = 1) AS avg_xwobacon,
               100.0 * AVG(delta_run_exp) AS run_value_per_100
        FROM swings
        WHERE game_year = 2026 AND is_competitive = 1
          AND attack_angle IS NOT NULL AND pitch_family <> 'Other'
        GROUP BY ALL
        HAVING COUNT(*) >= {min_swings}
        ORDER BY pitch_family, attack_angle_bin
    """).df()


def height_attack_matrix(con: duckdb.DuckDBPyConnection, min_swings: int) -> pd.DataFrame:
    return con.execute(f"""
        WITH matrix AS (
            SELECT CASE WHEN pitch_type IN ('FF','SI','FC') THEN 'Fastball'
                        WHEN pitch_type IN ('CH','FS','FO') AND ivb_in <= 2.0 THEN 'Low-IVB Changeup'
                        ELSE 'Breaking/Other' END AS pitch_group_broad,
                   CASE WHEN rel_zone_height < 0.33 THEN 'Low (<0.33)'
                        WHEN rel_zone_height <= 0.67 THEN 'Middle (0.33-0.67)'
                        ELSE 'High (>0.67)' END AS zone_height_bin,
                   {ATTACK_ANGLE_BIN} AS attack_angle_bin,
                   COUNT(*) AS n_swings,
                   100.0 * AVG(is_whiff) AS whiff_pct,
                   CAST(SUM(is_bip) AS BIGINT) AS n_bip,
                   {HARD_HIT_PCT} AS hard_hit_pct,
                   AVG(estimated_woba) FILTER (WHERE is_bip = 1) AS avg_xwobacon
            FROM swings
            WHERE game_year = 2026 AND is_competitive = 1 AND pitch_type IS NOT NULL
              AND rel_zone_height IS NOT NULL AND attack_angle IS NOT NULL
            GROUP BY ALL
            HAVING COUNT(*) >= {min_swings}
        )
        SELECT * FROM matrix
        ORDER BY list_position(['Fastball', 'Low-IVB Changeup', 'Breaking/Other'], pitch_group_broad),
                 list_position(['Low (<0.33)', 'Middle (0.33-0.67)', 'High (>0.67)'], zone_height_bin),
                 attack_angle_bin
    """).df()


def zscore(values: pd.Series) -> pd.Series:
    return (values - values.mean()) / values.std(ddof=1)


def adjusted_effect(delta_outcome: np.ndarray, z_mechanic: np.ndarray,
                    baseline_outcome: np.ndarray, baseline_mechanic: np.ndarray
                    ) -> tuple[float, float, float]:
    """OLS effect per +1 SD mechanic change, holding both baselines fixed."""
    # Standardizing the controls leaves the z_mechanic estimate unchanged and conditions X'X well.
    controls = [(c - c.mean()) / c.std(ddof=1) for c in (baseline_outcome, baseline_mechanic)]
    x = np.column_stack([np.ones(len(z_mechanic)), z_mechanic, *controls])
    beta, *_ = np.linalg.lstsq(x, delta_outcome, rcond=None)
    residuals = delta_outcome - x @ beta
    dof = len(delta_outcome) - x.shape[1]
    covariance = (residuals @ residuals / dof) * np.linalg.inv(x.T @ x)
    t_stat = beta[1] / np.sqrt(covariance[1, 1])
    return float(beta[1]), float(t_stat), float(2 * stats.t.sf(abs(t_stat), dof))


def natural_experiment(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mechanic_delta, mechanic in MECHANIC_DELTAS.items():
        for outcome_delta, outcome in OUTCOME_DELTAS.items():
            data = pairs[[f"{mechanic}_y1", f"{mechanic}_y2",
                          f"{outcome}_y1", f"{outcome}_y2"]].dropna()
            d_mechanic = data[f"{mechanic}_y2"] - data[f"{mechanic}_y1"]
            d_outcome = data[f"{outcome}_y2"] - data[f"{outcome}_y1"]
            raw = stats.pearsonr(d_mechanic, d_outcome)
            beta, t_stat, p = adjusted_effect(
                d_outcome.to_numpy(), zscore(d_mechanic).to_numpy(),
                data[f"{outcome}_y1"].to_numpy(), data[f"{mechanic}_y1"].to_numpy())
            rows.append({
                "mechanic_delta": mechanic_delta, "outcome_delta": outcome_delta,
                "n_pairs": len(data), "raw_r": raw.statistic, "raw_p": raw.pvalue,
                "adj_beta_per_sd": beta, "adj_t_stat": t_stat, "adj_p": p,
                "verdict": "Significant" if p < ALPHA else "Non-significant",
            })
    return pd.DataFrame(rows)


def swing_changers(pairs: pd.DataFrame) -> pd.DataFrame:
    out = pairs[["batter_id", "batter_name", "bat_side"]].copy()
    out["n_swings_2025"] = pairs["n_comp_swings_y1"]
    out["n_swings_2026"] = pairs["n_comp_swings_y2"]
    for label, metric, delta in [
        ("bat_speed", "avg_bat_speed", "delta_bat_speed"),
        ("attack_angle", "avg_attack_angle", "delta_attack_angle"),
        ("intercept_y", "avg_intercept_y", "delta_intercept_y"),
        ("xwobacon", "avg_xwobacon", "delta_xwobacon"),
        ("whiff", "whiff_pct", "delta_whiff_pct"),
    ]:
        out[f"{label}_2025"] = pairs[f"{metric}_y1"]
        out[f"{label}_2026"] = pairs[f"{metric}_y2"]
        out[delta] = out[f"{label}_2026"] - out[f"{label}_2025"]
    score = zscore(out["delta_bat_speed"]).abs() + zscore(out["delta_attack_angle"]).abs()
    return out.loc[score.sort_values(ascending=False, kind="stable").index[:25]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["full", "sample"], default="full")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()
    data_dir = args.data_dir or ROOT / "data" / args.mode
    results_dir = args.results_dir or ROOT / ("results" if args.mode == "full" else "results_sample")
    limits = THRESHOLDS[args.mode]

    seasons = pd.read_csv(data_dir / "batter_seasons.csv", encoding="utf-8-sig")
    pairs_24_25 = season_pairs(seasons, 2024, 2025, limits["qualified"])
    pairs_25_26 = season_pairs(seasons, 2025, 2026, limits["qualified"])

    con = duckdb.connect()
    for table in ("swings", "changeups"):
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM "
                    f"read_parquet({sql_path(data_dir / (table + '.parquet'))})")

    qualified_seasons = seasons[seasons["n_comp_swings"] >= limits["qualified"]].sort_values(
        ["game_year", "avg_bat_speed", "batter_id"], ascending=[True, False, True]
    )
    leaderboard = qualified_seasons[qualified_seasons["game_year"] == 2026]
    forecast = incremental_forecast(pairs_24_25, pairs_25_26)
    experiment = natural_experiment(pd.concat([pairs_24_25, pairs_25_26], ignore_index=True))
    outputs = {
        "rq1_repeatability.csv": repeatability(
            {"2024->2025": pairs_24_25, "2025->2026": pairs_25_26}),
        "rq2_incremental_forecast.csv": forecast,
        "rq3_changeup_trend.csv": changeup_trend(con),
        "rq3_plane_matching.csv": plane_matching(con, limits["plane"]),
        "rq3_height_attack_matrix.csv": height_attack_matrix(con, limits["height"]),
        "rq4_natural_experiment.csv": experiment,
        "rq4_swing_changers_2026.csv": swing_changers(pairs_25_26),
        "batter_leaderboard_2026.csv": leaderboard.sort_values(
            ["avg_bat_speed", "batter_id"], ascending=[False, True]),
        "batter_seasons_qualified.csv": qualified_seasons,
    }
    con.close()

    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"mode={args.mode} qualified pairs: 2024->2025={len(pairs_24_25)}, "
          f"2025->2026={len(pairs_25_26)}")
    for name, frame in outputs.items():
        frame.to_csv(results_dir / name, index=False, encoding="utf-8-sig")
        print(f"  {name}: {len(frame)} rows")
    for row in forecast[forecast["verdict"] != "Baseline"].itertuples():
        print(f"  {row.target}: M3-M2 RMSE {row.rmse_delta_vs_m2:+.5f}, "
              f"p={row.bootstrap_p_vs_m2:.3f} -> {row.verdict}")
    print(f"  RQ4 significant adjusted effects: "
          f"{(experiment['verdict'] == 'Significant').sum()}/{len(experiment)}")
    print("BAT_VALIDATION_OK")


if __name__ == "__main__":
    main()
