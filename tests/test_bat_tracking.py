"""Integrity checks for the prepared data, validation results and figures."""
import argparse
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
YEARS = [2024, 2025, 2026]
WINDOWS = {"2024->2025", "2025->2026"}
FULL_COUNTS = {
    "raw_tracked_swings": 978970,
    "comp_swings": 879605,
    "changeup_rows": 291324,
    "ch_rows": 223730,
    "fs_rows": 67594,
}
SAMPLE_MINIMUMS = {"raw_tracked_swings": 15000, "comp_swings": 10000, "changeup_rows": 5000}
TARGETS = {"next_xwobacon", "next_barrel_pct", "next_hard_hit_pct", "next_whiff_pct"}
MODELS = {"M0_baseline_prior", "M1_ev_batted_ball", "M2_plus_bat_speed", "M3_plus_2025_swing_geom"}
PITCH_GROUPS = {"Fastball", "Low-IVB Changeup", "Breaking/Other"}
ZONES = {"Low (<0.33)", "Middle (0.33-0.67)", "High (>0.67)"}
FIGURES = [
    "fig1_repeatability_ranking.png",
    "fig2_oos_forecast_comparison.png",
    "fig3_plane_matching_changeup.png",
    "fig4_natural_experiment.png",
]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MIN_FIGURE_BYTES = 20000


class Report:
    def __init__(self):
        self.passed = 0
        self.failed = 0

    def check(self, name, condition, detail=""):
        if condition:
            self.passed += 1
            print(f"  PASS  {name}")
        else:
            self.failed += 1
            print(f"  FAIL  {name}" + (f" -- {detail}" if detail != "" else ""))

    def run(self, title, function, *args):
        print(f"\n[{title}]")
        try:
            function(self, *args)
        except Exception as error:
            self.check(f"{title} completed", False, f"{type(error).__name__}: {error}")


def in_range(frame, columns, low, high):
    """Nulls are allowed for empty cells, but a wholly empty column is not."""
    return all(frame[c].notna().any() and frame[c].dropna().between(low, high).all() for c in columns)


def has_names(frame, share=1.0):
    named = frame["batter_name"].fillna("").astype(str).str.strip().ne("")
    return len(frame) > 0 and named.mean() >= share


def sql_path(path):
    return "'" + path.as_posix().replace("'", "''") + "'"


def check_swings(report, data_dir, mode):
    pq = sql_path(data_dir / "swings.parquet")
    con = duckdb.connect()
    result = con.execute(f"""
        SELECT count(*) AS raw_rows,
               count(*) FILTER (is_competitive = 1) AS comp_rows,
               list_sort(list(DISTINCT game_year)) AS years,
               count(*) FILTER (is_competitive = 1 AND description IN
                   ('foul_bunt', 'missed_bunt', 'bunt_foul_tip', 'swinging_pitchout')) AS comp_bunts,
               count(*) FILTER (description IS DISTINCT FROM 'hit_into_play'
                   AND (is_hard_hit = 1 OR is_barrel = 1)) AS non_bip_quality,
               count(*) FILTER (is_hard_hit = 1) AS hard_hits,
               count(*) FILTER (is_barrel = 1) AS barrels,
               count(*) FILTER (is_whiff = 1 AND is_bip = 1) AS whiff_and_bip,
               count(*) FILTER (trim(coalesce(batter_name, '')) <> '') AS named,
               min(bat_speed) AS bat_speed_min, max(bat_speed) AS bat_speed_max,
               min(attack_angle) AS attack_angle_min, max(attack_angle) AS attack_angle_max,
               min(swing_path_tilt) AS swing_path_tilt_min, max(swing_path_tilt) AS swing_path_tilt_max
        FROM read_parquet({pq})
    """)
    swings = dict(zip([column[0] for column in result.description], result.fetchone()))
    savant_mismatch = con.execute(f"""
        WITH base AS (
            SELECT game_year, batter_id, description, bat_speed, launch_speed, is_competitive,
                   CASE WHEN description IN ('foul_bunt', 'missed_bunt', 'bunt_foul_tip', 'swinging_pitchout')
                        THEN 1 ELSE 0 END AS is_bunt
            FROM read_parquet({pq})
        ),
        cut AS (
            SELECT game_year, batter_id, QUANTILE_CONT(bat_speed, 0.10) AS p10
            FROM base WHERE is_bunt = 0
            GROUP BY game_year, batter_id
        )
        SELECT count(*)
        FROM base b LEFT JOIN cut c ON b.game_year = c.game_year AND b.batter_id = c.batter_id
        WHERE b.is_competitive <> CASE
            WHEN b.is_bunt = 0
             AND (b.bat_speed >= c.p10
                  OR (b.bat_speed >= 60.0 AND b.description = 'hit_into_play' AND b.launch_speed >= 90.0))
            THEN 1 ELSE 0 END
    """).fetchone()[0]
    con.close()
    summary = json.loads((data_dir / "prep_summary.json").read_text(encoding="utf-8-sig"))

    report.check("prep_summary mode matches --mode", summary["mode"] == mode, summary["mode"])
    report.check("prep_summary years", sorted(summary["years"]) == YEARS, summary["years"])
    for name, key in (("raw_rows", "raw_tracked_swings"), ("comp_rows", "comp_swings")):
        check_count(report, mode, key, swings[name], summary[key])
    report.check("swings.parquet has 2024-2026", swings["years"] == YEARS, swings["years"])
    report.check("no bunts/pitchouts in competitive swings", swings["comp_bunts"] == 0, swings["comp_bunts"])
    report.check("is_competitive matches Savant top-90% + 60/90 BIP rule", savant_mismatch == 0, savant_mismatch)
    report.check("no hard-hit/barrel flags outside balls in play", swings["non_bip_quality"] == 0,
                 swings["non_bip_quality"])
    report.check("hard-hit and barrel flags are populated", swings["hard_hits"] > 0 and swings["barrels"] > 0)
    report.check("no swing is both whiff and ball in play", swings["whiff_and_bip"] == 0, swings["whiff_and_bip"])
    for column, low, high in (("bat_speed", 0, 120), ("attack_angle", -90, 90), ("swing_path_tilt", 0, 90)):
        minimum, maximum = swings[f"{column}_min"], swings[f"{column}_max"]
        report.check(f"{column} within [{low}, {high}]",
                     minimum is not None and low <= minimum and maximum <= high, f"{minimum}..{maximum}")
    report.check("swings batter_name filled for >= 99% of rows",
                 swings["raw_rows"] > 0 and swings["named"] >= 0.99 * swings["raw_rows"],
                 f"{swings['named']} of {swings['raw_rows']}")


def check_count(report, mode, key, actual, expected):
    report.check(f"{key} matches prep_summary", actual == expected, f"parquet {actual}, summary {expected}")
    if mode == "full":
        report.check(f"{key} == {FULL_COUNTS[key]:,}", actual == FULL_COUNTS[key], actual)
    elif key in SAMPLE_MINIMUMS:
        report.check(f"{key} >= {SAMPLE_MINIMUMS[key]:,}", actual >= SAMPLE_MINIMUMS[key], actual)


def check_changeups(report, data_dir, mode):
    total, ch, fs, years = duckdb.connect().execute(f"""
        SELECT count(*), count(*) FILTER (pitch_type = 'CH'), count(*) FILTER (pitch_type = 'FS'),
               list_sort(list(DISTINCT game_year))
        FROM read_parquet({sql_path(data_dir / 'changeups.parquet')})
    """).fetchone()
    summary = json.loads((data_dir / "prep_summary.json").read_text(encoding="utf-8-sig"))
    for key, actual in (("changeup_rows", total), ("ch_rows", ch), ("fs_rows", fs)):
        check_count(report, mode, key, actual, summary[key])
    report.check("changeups.parquet contains only CH and FS", ch + fs == total, f"{ch} + {fs} != {total}")
    report.check("changeups.parquet has 2024-2026", years == YEARS, years)


def check_batter_seasons(report, data_dir):
    seasons = pd.read_csv(data_dir / "batter_seasons.csv", encoding="utf-8-sig")
    summary = json.loads((data_dir / "prep_summary.json").read_text(encoding="utf-8-sig"))
    report.check("batter_season_rows matches prep_summary", len(seasons) == summary["batter_season_rows"], len(seasons))
    years = sorted(seasons["game_year"].unique().tolist())
    report.check("batter_seasons.csv has 2024-2026", years == YEARS, years)
    rates = ["fast_swing_pct", "ideal_attack_angle_pct", "whiff_pct", "hard_hit_pct", "barrel_pct"]
    for column in rates:
        report.check(f"batter_seasons {column} within [0, 100]", in_range(seasons, [column], 0, 100))
    report.check("batter_seasons avg_xwobacon within [0, 2]", in_range(seasons, ["avg_xwobacon"], 0, 2))
    report.check("batter_seasons batter_name filled for >= 99% of rows", has_names(seasons, 0.99))


def check_rq1(report, results_dir):
    data = pd.read_csv(results_dir / "rq1_repeatability.csv")
    report.check("rq1 has 26 rows", len(data) == 26, len(data))
    report.check("rq1 has both season windows", set(data["pair_window"]) == WINDOWS, set(data["pair_window"]))
    report.check("rq1 has 13 metrics", data["metric"].nunique() == 13, data["metric"].nunique())
    report.check("rq1 metric/window pairs are unique", not data.duplicated(["metric", "pair_window"]).any())
    ordered = (data["ci_low_95"] <= data["pearson_r"]) & (data["pearson_r"] <= data["ci_high_95"])
    report.check("rq1 Pearson r lies inside its 95% CI", ordered.all(), f"{(~ordered).sum()} rows")
    report.check("rq1 n_batters > 0", (data["n_batters"] > 0).all())


def check_rq2(report, results_dir):
    data = pd.read_csv(results_dir / "rq2_incremental_forecast.csv")
    report.check("rq2 has 16 rows", len(data) == 16, len(data))
    pairs = set(zip(data["target"], data["model_name"]))
    report.check("rq2 covers 4 targets x 4 models", pairs == {(t, m) for t in TARGETS for m in MODELS})
    for column in ("test_rmse", "n_train", "n_test"):
        report.check(f"rq2 {column} > 0", (data[column] > 0).all())
    report.check("rq2 verdicts are valid",
                 data["verdict"].isin(["Baseline", "Adopted", "Marginal", "Rejected"]).all(), set(data["verdict"]))
    m3 = data.loc[data["model_name"] == "M3_plus_2025_swing_geom", "bootstrap_p_vs_m2"]
    report.check("rq2 M3 bootstrap p within [0, 1]", len(m3) == 4 and m3.between(0, 1).all(), m3.tolist())


def check_rq3(report, results_dir, mode):
    trend = pd.read_csv(results_dir / "rq3_changeup_trend.csv")
    pairs = set(zip(trend["game_year"], trend["pitch_type"]))
    report.check("rq3 trend has 6 rows (3 years x CH/FS)",
                 len(trend) == 6 and pairs == {(y, p) for y in YEARS for p in ("CH", "FS")}, sorted(pairs))
    if mode == "full":
        ch = trend[trend["pitch_type"] == "CH"].set_index("game_year")
        for column, direction in (("avg_ivb_in", -1), ("pct_low_ivb_le2", 1)):
            first, last = ch.at[2024, column], ch.at[2026, column]
            word = "below" if direction < 0 else "above"
            report.check(f"rq3 CH {column} 2026 {word} 2024", direction * (last - first) > 0, f"{first} -> {last}")
    for name, percentages in (("rq3_plane_matching", ["whiff_pct", "hard_hit_pct", "barrel_pct"]),
                              ("rq3_height_attack_matrix", ["whiff_pct", "hard_hit_pct"])):
        data = pd.read_csv(results_dir / f"{name}.csv")
        report.check(f"{name} is non-empty", len(data) > 0)
        report.check(f"{name} percentages within [0, 100]", in_range(data, percentages, 0, 100))
        report.check(f"{name} avg_xwobacon within [0, 2]", in_range(data, ["avg_xwobacon"], 0, 2))
    report.check("rq3_height_attack_matrix group and height labels",
                 set(data["pitch_group_broad"]) == PITCH_GROUPS and set(data["zone_height_bin"]) == ZONES,
                 f"{set(data['pitch_group_broad'])}, {set(data['zone_height_bin'])}")


def check_rq4(report, results_dir):
    data = pd.read_csv(results_dir / "rq4_natural_experiment.csv")
    report.check("rq4 has 24 rows (6 mechanics x 4 outcomes)",
                 len(data) == 24 and data["mechanic_delta"].nunique() == 6 and data["outcome_delta"].nunique() == 4
                 and not data.duplicated(["mechanic_delta", "outcome_delta"]).any(), len(data))
    for column in ("raw_p", "adj_p"):
        report.check(f"rq4 {column} within [0, 1]", data[column].between(0, 1).all())
    report.check("rq4 verdicts are valid", data["verdict"].isin(["Significant", "Non-significant"]).all(),
                 set(data["verdict"]))
    for name in ("rq4_swing_changers_2026", "batter_leaderboard_2026", "batter_seasons_qualified"):
        report.check(f"{name} is non-empty with every batter named", has_names(pd.read_csv(results_dir / f"{name}.csv")))
    qualified = pd.read_csv(results_dir / "batter_seasons_qualified.csv")
    leaderboard = pd.read_csv(results_dir / "batter_leaderboard_2026.csv")
    report.check("batter_seasons_qualified has 2024-2026",
                 sorted(qualified["game_year"].unique().tolist()) == YEARS,
                 sorted(qualified["game_year"].unique().tolist()))
    report.check("batter_seasons_qualified 2026 count matches leaderboard",
                 int((qualified["game_year"] == 2026).sum()) == len(leaderboard),
                 f"{int((qualified['game_year'] == 2026).sum())} vs {len(leaderboard)}")


def check_figures(report, figures_dir):
    for name in FIGURES:
        path = figures_dir / name
        content = path.read_bytes() if path.is_file() else b""
        report.check(f"{name} is a PNG of at least {MIN_FIGURE_BYTES:,} bytes",
                     len(content) >= MIN_FIGURE_BYTES and content.startswith(PNG_SIGNATURE),
                     f"{len(content)} bytes" if content else "missing or empty")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--check-figures", action="store_true")
    args = parser.parse_args()
    data_dir = args.data_dir or ROOT / "data" / args.mode
    results_dir = args.results_dir or ROOT / ("results" if args.mode == "full" else "results_sample")

    report = Report()
    report.run("Data: swings", check_swings, data_dir, args.mode)
    report.run("Data: changeups", check_changeups, data_dir, args.mode)
    report.run("Data: batter seasons", check_batter_seasons, data_dir)
    report.run("RQ1 repeatability", check_rq1, results_dir)
    report.run("RQ2 incremental forecast", check_rq2, results_dir)
    report.run("RQ3 changeups and plane matching", check_rq3, results_dir, args.mode)
    report.run("RQ4 natural experiment", check_rq4, results_dir)
    if args.check_figures:
        report.run("Figures", check_figures, args.figures_dir)

    print(f"\nPASS: {report.passed}  FAIL: {report.failed}")
    if report.failed:
        return 1
    print("BAT_TRACKING_TESTS_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
