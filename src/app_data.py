"""Pure data and metric helpers for the Streamlit app. Reads only the committed CSVs in results/."""
import unicodedata
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

TABLES = {
    "leaderboard": "batter_leaderboard_2026.csv",
    "seasons": "batter_seasons_qualified.csv",
    "repeatability": "rq1_repeatability.csv",
    "forecast": "rq2_incremental_forecast.csv",
    "changeup_trend": "rq3_changeup_trend.csv",
    "plane_matching": "rq3_plane_matching.csv",
    "height_attack": "rq3_height_attack_matrix.csv",
    "natural_experiment": "rq4_natural_experiment.csv",
    "swing_changers": "rq4_swing_changers_2026.csv",
}

SEASONS = [2024, 2025, 2026]
ALL_SIDES = "전체"
BAT_SIDES = [ALL_SIDES, "R", "L", "S"]
ZONE_ORDER = ["High (>0.67)", "Middle (0.33-0.67)", "Low (<0.33)"]
ATTACK_ANGLE_ORDER = [
    "1: Steep Down (<2°)",
    "2: Flat (2-8°)",
    "3: Ideal Low (8-14°)",
    "4: Ideal High (14-20°)",
    "5: Uppercut (>20°)",
]
PITCH_GROUPS = ["Fastball", "Low-IVB Changeup", "Breaking/Other"]
HEATMAP_METRICS = ["whiff_pct", "avg_xwobacon", "hard_hit_pct"]

DIRECTIONAL = "directional"
TRAIT = "trait"


class Metric(NamedTuple):
    label: str
    unit: str
    decimals: int
    kind: str
    higher_is_better: bool = True


METRICS = {
    "avg_bat_speed": Metric("배트 스피드", " mph", 1, DIRECTIONAL),
    "fast_swing_pct": Metric("패스트 스윙 비율", "%", 1, DIRECTIONAL),
    "avg_swing_length": Metric("스윙 길이", " ft", 2, TRAIT),
    "avg_attack_angle": Metric("어택 앵글", "°", 1, TRAIT),
    "ideal_attack_angle_pct": Metric("이상 어택 앵글 비율 (5–20°)", "%", 1, DIRECTIONAL),
    "avg_swing_path_tilt": Metric("스윙 궤적 기울기", "°", 1, TRAIT),
    "avg_ev_bip": Metric("평균 타구속도", " mph", 1, DIRECTIONAL),
    "hard_hit_pct": Metric("Hard-Hit%", "%", 1, DIRECTIONAL),
    "barrel_pct": Metric("Barrel%", "%", 1, DIRECTIONAL),
    "avg_xwobacon": Metric("xwOBACON", "", 3, DIRECTIONAL),
    "whiff_pct": Metric("헛스윙률 (Whiff%)", "%", 1, DIRECTIONAL, False),
}
LOWER_WHIFF_LABEL = "컨택 관리 (헛스윙률 낮을수록 상위)"


def load_tables(results_dir: Path = RESULTS_DIR) -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(Path(results_dir) / filename) for name, filename in TABLES.items()}


def normalize_name(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text))
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else (" " if ch == "-" else "") for ch in plain)
    return " ".join(cleaned.split())


def format_value(value: float, metric: str, signed: bool = False) -> str:
    if pd.isna(value):
        return "–"
    spec = METRICS[metric]
    text = f"{value:{'+' if signed else ''}.{spec.decimals}f}"
    if metric == "avg_xwobacon":
        text = text.replace("0.", ".", 1)
    return text + spec.unit


def filter_batters(
    frame: pd.DataFrame,
    search: str = "",
    bat_side: str = ALL_SIDES,
    min_swings: int = 0,
    bat_speed: tuple[float, float] | None = None,
    attack_angle: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Every search word must appear in the name; a blank search matches everyone."""
    mask = frame["n_comp_swings"] >= min_swings
    if bat_side != ALL_SIDES:
        mask &= frame["bat_side"] == bat_side
    if bat_speed is not None:
        mask &= frame["avg_bat_speed"].between(*bat_speed)
    if attack_angle is not None:
        mask &= frame["avg_attack_angle"].between(*attack_angle)
    raw_search = (search or "").strip()
    if raw_search:
        words = normalize_name(raw_search).split()
        if not words:
            return frame.iloc[0:0].reset_index(drop=True)
        names = frame["batter_name"].map(normalize_name)
        for word in words:
            mask &= names.str.contains(word, regex=False)
    return frame[mask].reset_index(drop=True)


def batter_labels(frame: pd.DataFrame) -> dict[int, str]:
    """Unique display label per batter_id; players sharing a name also show their id."""
    shared = frame["batter_name"].duplicated(keep=False)
    return {
        int(row.batter_id): f"{row.batter_name} ({row.bat_side})" + (f" · ID {row.batter_id}" if dup else "")
        for row, dup in zip(frame.itertuples(), shared)
    }


def league_percentiles(leaderboard: pd.DataFrame) -> pd.DataFrame:
    """0-100 rank within the qualified batters, indexed by batter_id.

    Trait metrics rank from low to high value only. whiff_pct is inverted: 100 is the lowest whiff rate.
    """
    values = leaderboard.set_index("batter_id")[list(METRICS)]
    ranks = pd.DataFrame({
        name: values[name].rank(method="average", ascending=spec.higher_is_better)
        for name, spec in METRICS.items()
    })
    return 100.0 * (ranks - 1) / (values.notna().sum() - 1)


def player_percentiles(leaderboard: pd.DataFrame, batter_id: int) -> pd.DataFrame:
    percentiles = league_percentiles(leaderboard).loc[batter_id]
    raw = leaderboard.set_index("batter_id").loc[batter_id]
    return pd.DataFrame([
        {
            "metric": name,
            "label": spec.label if spec.higher_is_better else LOWER_WHIFF_LABEL,
            "kind": spec.kind,
            "percentile": percentiles[name],
            "raw_value": raw[name],
            "raw_text": format_value(raw[name], name),
        }
        for name, spec in METRICS.items()
    ])


def season_history(seasons: pd.DataFrame, batter_id: int) -> pd.DataFrame:
    return seasons[seasons["batter_id"] == batter_id].sort_values("game_year").reset_index(drop=True)


def heatmap_pivot(matrix: pd.DataFrame, pitch_group: str, value: str) -> pd.DataFrame:
    """Strike-zone view: high pitches in the top row, attack angle rising left to right."""
    subset = matrix[matrix["pitch_group_broad"] == pitch_group]
    return subset.pivot(index="zone_height_bin", columns="attack_angle_bin", values=value).reindex(
        index=ZONE_ORDER, columns=ATTACK_ANGLE_ORDER
    )


def matrix_cell(matrix: pd.DataFrame, pitch_group: str, zone: str, angle: str) -> pd.Series:
    keys = ["pitch_group_broad", "zone_height_bin", "attack_angle_bin"]
    return matrix.set_index(keys).loc[(pitch_group, zone, angle)]


def experiment_effects(experiment: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Effects for one outcome with exact OLS 95% CI recovered from beta / t and df = n_pairs - 4."""
    out = experiment[experiment["outcome_delta"] == outcome].copy()
    t_crit = stats.t.ppf(0.975, out["n_pairs"] - 4)
    out["ci_half"] = t_crit * (out["adj_beta_per_sd"] / out["adj_t_stat"]).abs()
    out["strength"] = np.select(
        [out["adj_p"] < 1e-8, out["adj_p"] < 0.05], ["strong", "nominal"], default="none"
    )
    return out.sort_values("adj_beta_per_sd").reset_index(drop=True)
