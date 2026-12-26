"""Build analysis tables from raw Statcast CSVs (full) or the committed samples (sample).

Usage:
    python src/01_prepare_data.py --mode full [--raw-dir DIR] [--out-dir DIR] [--export-sample]
    python src/01_prepare_data.py --mode sample
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
LOOKUP_CSV = DATA_DIR / "batter_lookup.csv"
SAMPLE_SWINGS_CSV = DATA_DIR / "sample_swings.csv"
SAMPLE_CHANGEUPS_CSV = DATA_DIR / "sample_changeups.csv"

RAW_FILES = [
    "statcast_2024-04-01_2024-09-30.csv",
    "statcast_2025-03-27_2025-09-28.csv",
    "statcast_2026-03-25_2026-09-27.csv",
]

RAW_CHANGEUP_COLUMNS = [
    "game_pk", "game_date", "game_year", "at_bat_number", "pitch_number",
    "pitcher", "batter", "pitch_type", "release_speed", "release_spin_rate",
    "pfx_z", "description", "bb_type", "launch_speed",
    "estimated_woba_using_speedangle",
]
RAW_SWING_COLUMNS = RAW_CHANGEUP_COLUMNS + [
    "stand", "p_throws", "pfx_x", "plate_x", "plate_z", "sz_top", "sz_bot",
    "events", "launch_angle", "launch_speed_angle", "delta_run_exp",
    "bat_speed", "swing_length", "attack_angle", "attack_direction",
    "swing_path_tilt", "intercept_ball_minus_batter_pos_x_inches",
    "intercept_ball_minus_batter_pos_y_inches",
]

TEXT_COLUMNS = {"pitch_type", "description", "bb_type", "stand", "p_throws", "events"}
INTEGER_COLUMNS = {
    "game_pk", "game_year", "at_bat_number", "pitch_number", "pitcher", "batter",
    "launch_speed_angle",
}

SAMPLE_PRIORITY_BATTERS = [592450, 691406, 650333, 660271, 519317]
SAMPLE_N_BATTERS = 35
SAMPLE_SWINGS_PER_BATTER_YEAR = 280
SAMPLE_CHANGEUPS_PER_YEAR = {"CH": 2500, "FS": 1000}
QUALIFIED_COMP_SWINGS = 250

WHIFFS = (
    "('swinging_strike','swinging_strike_blocked','foul_tip','missed_bunt',"
    "'bunt_foul_tip','swinging_pitchout')"
)
SWINGS = (
    "('swinging_strike','swinging_strike_blocked','foul','foul_tip','hit_into_play',"
    "'foul_bunt','missed_bunt','bunt_foul_tip','swinging_pitchout')"
)


def sql_str(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def load_raw(con: duckdb.DuckDBPyConnection, table: str, paths: list[Path],
             columns: list[str], where: str) -> None:
    """Load columns as text so exported samples keep the exact raw values."""
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing input file(s): " + ", ".join(missing))
    files = "[" + ", ".join(sql_str(p.as_posix()) for p in paths) + "]"
    con.execute(f"""
        CREATE TEMP TABLE {table} AS
        SELECT {", ".join(columns)}
        FROM read_csv({files}, header = true, all_varchar = true, delim = ',',
                      quote = '"', escape = '"', union_by_name = true)
        WHERE {where}
    """)


def typed(columns: list[str]) -> str:
    parts = []
    for col in columns:
        if col in TEXT_COLUMNS:
            parts.append(col)
        elif col == "game_date":
            parts.append("CAST(game_date AS DATE) AS game_date")
        elif col in INTEGER_COLUMNS:
            parts.append(f"CAST(CAST({col} AS DOUBLE) AS BIGINT) AS {col}")
        else:
            parts.append(f"CAST({col} AS DOUBLE) AS {col}")
    return ", ".join(parts)


def build_swings(con: duckdb.DuckDBPyConnection, source: str) -> None:
    con.execute(f"""
        CREATE TEMP TABLE batter_lookup AS
        SELECT CAST(batter_id AS BIGINT) AS batter_id, batter_name, bat_side
        FROM read_csv({sql_str(LOOKUP_CSV.as_posix())}, header = true, all_varchar = true)
    """)
    con.execute(f"""
        CREATE TEMP TABLE swings AS
        WITH t AS (
            SELECT {typed(RAW_SWING_COLUMNS)} FROM {source} WHERE bat_speed IS NOT NULL
        ),
        bunt_flagged AS (
            SELECT
                t.*,
                CASE WHEN t.description IN ('foul_bunt','missed_bunt','bunt_foul_tip','swinging_pitchout')
                     THEN 1 ELSE 0 END AS is_bunt
            FROM t
        ),
        -- Baseball Savant competitive swings: fastest 90% of each batter-season's non-bunt swings,
        -- plus any remaining 60+ mph non-bunt swing that yields a 90+ mph batted ball in play.
        cutoffs AS (
            SELECT
                game_year,
                batter,
                QUANTILE_CONT(bat_speed, 0.10) AS p10_bat_speed
            FROM bunt_flagged
            WHERE is_bunt = 0
            GROUP BY game_year, batter
        )
        SELECT
            t.game_pk, t.game_date, t.game_year, t.at_bat_number, t.pitch_number,
            t.batter AS batter_id, l.batter_name, l.bat_side, t.pitcher AS pitcher_id,
            t.stand, t.p_throws, t.pitch_type, t.release_speed, t.release_spin_rate,
            t.pfx_x, t.pfx_z, t.pfx_z * 12.0 AS ivb_in,
            t.plate_x, t.plate_z, t.sz_top, t.sz_bot,
            (t.plate_z - t.sz_bot) / NULLIF(t.sz_top - t.sz_bot, 0) AS rel_zone_height,
            t.description, t.events, t.bb_type,
            t.launch_speed, t.launch_angle, t.launch_speed_angle,
            t.estimated_woba_using_speedangle AS estimated_woba,
            t.delta_run_exp, t.bat_speed, t.swing_length,
            t.attack_angle, t.attack_direction, t.swing_path_tilt,
            t.intercept_ball_minus_batter_pos_x_inches AS intercept_x,
            t.intercept_ball_minus_batter_pos_y_inches AS intercept_y,
            CASE WHEN t.is_bunt = 0
                  AND (t.bat_speed >= c.p10_bat_speed
                       OR (t.bat_speed >= 60.0
                           AND t.description = 'hit_into_play'
                           AND t.launch_speed >= 90.0))
                 THEN 1 ELSE 0 END AS is_competitive,
            CASE WHEN t.description = 'hit_into_play' THEN 1 ELSE 0 END AS is_bip,
            CASE WHEN t.description IN {WHIFFS} THEN 1 ELSE 0 END AS is_whiff,
            CASE WHEN t.description = 'hit_into_play' AND t.launch_speed >= 95.0
                 THEN 1 ELSE 0 END AS is_hard_hit,
            CASE WHEN t.description = 'hit_into_play' AND t.launch_speed_angle = 6
                 THEN 1 ELSE 0 END AS is_barrel,
            CASE WHEN t.attack_angle BETWEEN 5.0 AND 20.0 THEN 1 ELSE 0 END AS is_ideal_attack_angle,
            CASE WHEN t.bat_speed >= 75.0 THEN 1 ELSE 0 END AS is_fast_swing,
            CASE
                WHEN t.pitch_type = 'FF' AND t.pfx_z * 12.0 >= 16.0 THEN 'High-IVB 4-Seam'
                WHEN t.pitch_type IN ('FF','SI','FC') THEN 'Other Fastball'
                WHEN t.pitch_type IN ('CH','FS','FO') AND t.pfx_z * 12.0 <= 2.0 THEN 'Low-IVB Changeup'
                WHEN t.pitch_type IN ('CH','FS','FO') THEN 'Standard Offspeed'
                WHEN t.pitch_type IN ('SL','ST','CU','KC','SV','CS') THEN 'Breaking'
                ELSE 'Other'
            END AS pitch_family
        FROM bunt_flagged t
        LEFT JOIN cutoffs c ON t.game_year = c.game_year AND t.batter = c.batter
        LEFT JOIN batter_lookup l ON t.batter = l.batter_id
    """)
    unmatched = con.execute(
        "SELECT COUNT(DISTINCT batter_id) FROM swings WHERE batter_name IS NULL"
    ).fetchone()[0]
    if unmatched:
        raise ValueError(f"{unmatched} batter(s) with tracked swings are missing from {LOOKUP_CSV.name}")


def build_changeups(con: duckdb.DuckDBPyConnection, source: str) -> None:
    con.execute(f"""
        CREATE TEMP TABLE changeups AS
        WITH t AS (
            SELECT {typed(RAW_CHANGEUP_COLUMNS)} FROM {source} WHERE pitch_type IN ('CH', 'FS')
        )
        SELECT
            game_pk, game_date, game_year, pitcher AS pitcher_id, batter AS batter_id,
            pitch_type, release_speed, release_spin_rate, pfx_z, pfx_z * 12.0 AS ivb_in,
            description, bb_type, launch_speed,
            estimated_woba_using_speedangle AS estimated_woba,
            CASE WHEN description IN {SWINGS} THEN 1 ELSE 0 END AS is_swing,
            CASE WHEN description IN {WHIFFS} THEN 1 ELSE 0 END AS is_whiff,
            CASE WHEN description = 'hit_into_play' THEN 1 ELSE 0 END AS is_bip,
            CASE WHEN description = 'hit_into_play' AND bb_type = 'ground_ball'
                 THEN 1 ELSE 0 END AS is_gb
        FROM t
        ORDER BY game_date, game_pk, at_bat_number, pitch_number
    """)


def build_batter_seasons(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE TEMP TABLE batter_seasons AS
        SELECT
            game_year, batter_id, batter_name, bat_side,
            COUNT(*) AS n_comp_swings,
            CAST(SUM(is_bip) AS BIGINT) AS n_bip,
            COUNT(*) FILTER (WHERE is_bip = 1 AND launch_speed IS NOT NULL) AS n_bip_ev,
            AVG(bat_speed) AS avg_bat_speed,
            100.0 * AVG(is_fast_swing) AS fast_swing_pct,
            AVG(swing_length) AS avg_swing_length,
            AVG(attack_angle) AS avg_attack_angle,
            STDDEV_SAMP(attack_angle) AS sd_attack_angle,
            100.0 * AVG(is_ideal_attack_angle) FILTER (WHERE attack_angle IS NOT NULL)
                AS ideal_attack_angle_pct,
            AVG(swing_path_tilt) AS avg_swing_path_tilt,
            AVG(attack_direction) AS avg_attack_direction,
            AVG(intercept_x) AS avg_intercept_x,
            AVG(intercept_y) AS avg_intercept_y,
            100.0 * AVG(is_whiff) AS whiff_pct,
            AVG(launch_speed) FILTER (WHERE is_bip = 1) AS avg_ev_bip,
            100.0 * SUM(is_hard_hit)
                / NULLIF(SUM(CASE WHEN is_bip = 1 AND launch_speed IS NOT NULL THEN 1 ELSE 0 END), 0)
                AS hard_hit_pct,
            100.0 * SUM(is_barrel) / NULLIF(SUM(is_bip), 0) AS barrel_pct,
            AVG(CASE WHEN is_bip = 1 THEN estimated_woba END) AS avg_xwobacon,
            AVG(launch_angle) FILTER (WHERE is_bip = 1) AS avg_launch_angle_bip
        FROM swings
        WHERE is_competitive = 1
        GROUP BY game_year, batter_id, batter_name, bat_side
    """)


def export_samples(con: duckdb.DuckDBPyConnection, source: str) -> None:
    priority = ", ".join(str(b) for b in SAMPLE_PRIORITY_BATTERS)
    con.execute(f"""
        COPY (
            WITH chosen AS (
                SELECT batter_id
                FROM batter_seasons
                GROUP BY batter_id
                HAVING COUNT(DISTINCT game_year) = {len(RAW_FILES)}
                   AND MIN(n_comp_swings) >= {QUALIFIED_COMP_SWINGS}
                ORDER BY (batter_id IN ({priority})) DESC, SUM(n_comp_swings) DESC, batter_id
                LIMIT {SAMPLE_N_BATTERS}
            )
            SELECT {", ".join("r." + c for c in RAW_SWING_COLUMNS)}
            FROM {source} r JOIN chosen c ON CAST(r.batter AS BIGINT) = c.batter_id
            WHERE r.bat_speed IS NOT NULL
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY r.batter, r.game_year
                ORDER BY md5(concat_ws('-', r.game_pk, r.at_bat_number, r.pitch_number))
            ) <= {SAMPLE_SWINGS_PER_BATTER_YEAR}
            ORDER BY r.game_date, CAST(r.game_pk AS BIGINT),
                     CAST(r.at_bat_number AS INTEGER), CAST(r.pitch_number AS INTEGER)
        ) TO {sql_str(SAMPLE_SWINGS_CSV.as_posix())} (HEADER, DELIMITER ',')
    """)
    limits = " ".join(f"WHEN '{p}' THEN {n}" for p, n in SAMPLE_CHANGEUPS_PER_YEAR.items())
    con.execute(f"""
        COPY (
            SELECT {", ".join(RAW_CHANGEUP_COLUMNS)}
            FROM {source}
            WHERE pitch_type IN ('CH', 'FS')
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY game_year, pitch_type
                ORDER BY md5(concat_ws('-', game_pk, at_bat_number, pitch_number))
            ) <= CASE pitch_type {limits} END
            ORDER BY game_date, CAST(game_pk AS BIGINT),
                     CAST(at_bat_number AS INTEGER), CAST(pitch_number AS INTEGER)
        ) TO {sql_str(SAMPLE_CHANGEUPS_CSV.as_posix())} (HEADER, DELIMITER ',')
    """)


def write_outputs(con: duckdb.DuckDBPyConnection, mode: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        COPY (SELECT * FROM swings ORDER BY game_date, game_pk, at_bat_number, pitch_number)
        TO {sql_str((out_dir / 'swings.parquet').as_posix())} (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY changeups TO {sql_str((out_dir / 'changeups.parquet').as_posix())} (FORMAT PARQUET)
    """)
    seasons = con.execute("SELECT * FROM batter_seasons ORDER BY game_year, batter_id").df()
    seasons.to_csv(out_dir / "batter_seasons.csv", index=False, encoding="utf-8-sig")

    raw_swings, comp_swings, tracked_batters, comp_batters = con.execute("""
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE is_competitive = 1),
               COUNT(DISTINCT batter_id),
               COUNT(DISTINCT batter_id) FILTER (WHERE is_competitive = 1)
        FROM swings""").fetchone()
    changeups, ch, fs = con.execute("""
        SELECT COUNT(*), COUNT(*) FILTER (WHERE pitch_type = 'CH'),
               COUNT(*) FILTER (WHERE pitch_type = 'FS') FROM changeups""").fetchone()
    years = [r[0] for r in con.execute(
        "SELECT DISTINCT game_year FROM swings ORDER BY game_year").fetchall()]
    summary = {
        "mode": mode,
        "raw_tracked_swings": raw_swings,
        "comp_swings": comp_swings,
        "distinct_tracked_batters": tracked_batters,
        "distinct_comp_batters": comp_batters,
        "changeup_rows": changeups,
        "ch_rows": ch,
        "fs_rows": fs,
        "batter_season_rows": len(seasons),
        "years": years,
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["full", "sample"], default="full")
    parser.add_argument("--raw-dir", type=Path, default=ROOT.parent)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--export-sample", action="store_true",
                        help="also write data/sample_*.csv (full mode only)")
    args = parser.parse_args()
    if args.export_sample and args.mode != "full":
        parser.error("--export-sample is only valid with --mode full")
    out_dir = args.out_dir or DATA_DIR / args.mode

    con = duckdb.connect()
    if args.mode == "full":
        load_raw(con, "raw_pitches", [args.raw_dir / f for f in RAW_FILES], RAW_SWING_COLUMNS,
                 "bat_speed IS NOT NULL OR pitch_type IN ('CH', 'FS')")
        swing_source = changeup_source = "raw_pitches"
    else:
        swing_source, changeup_source = "raw_swings", "raw_changeups"
        load_raw(con, swing_source, [SAMPLE_SWINGS_CSV], RAW_SWING_COLUMNS, "TRUE")
        load_raw(con, changeup_source, [SAMPLE_CHANGEUPS_CSV], RAW_CHANGEUP_COLUMNS, "TRUE")

    build_swings(con, swing_source)
    build_changeups(con, changeup_source)
    build_batter_seasons(con)
    summary = write_outputs(con, args.mode, out_dir)
    if args.export_sample:
        export_samples(con, swing_source)
        print(f"Exported {SAMPLE_SWINGS_CSV.name} and {SAMPLE_CHANGEUPS_CSV.name}")
    con.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
