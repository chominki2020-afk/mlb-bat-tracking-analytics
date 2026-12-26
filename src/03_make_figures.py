"""Render the four project figures from the validation CSVs in --results-dir."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
DPI = 240

BLUE, ORANGE, GREEN, VERMILION = "#0072B2", "#E69F00", "#009E73", "#D55E00"
INK, MUTED, GRID = "#222222", "#B8BDC4", "#E3E6EA"

GEOMETRY = "Swing geometry (released 2025)"
SPEED = "Bat speed / swing length (released 2024)"
OUTCOME = "Batted-ball / whiff outcomes"
GROUP_COLORS = {GEOMETRY: BLUE, SPEED: ORANGE, OUTCOME: GREEN}

METRICS = {
    "avg_bat_speed": ("Bat speed", SPEED),
    "fast_swing_pct": ("Fast-swing %", SPEED),
    "avg_swing_length": ("Swing length", SPEED),
    "avg_attack_angle": ("Attack angle", GEOMETRY),
    "sd_attack_angle": ("Attack-angle SD", GEOMETRY),
    "ideal_attack_angle_pct": ("Ideal attack-angle %", GEOMETRY),
    "ideal_aa_pct": ("Ideal attack-angle %", GEOMETRY),
    "avg_swing_path_tilt": ("Swing-path tilt", GEOMETRY),
    "avg_attack_direction": ("Attack direction", GEOMETRY),
    "avg_intercept_x": ("Intercept X", GEOMETRY),
    "avg_intercept_y": ("Intercept Y", GEOMETRY),
    "whiff_pct": ("Whiff %", OUTCOME),
    "avg_ev_bip": ("Exit velocity", OUTCOME),
    "hard_hit_pct": ("Hard-Hit %", OUTCOME),
    "barrel_pct": ("Barrel %", OUTCOME),
    "avg_xwobacon": ("xwOBACON", OUTCOME),
    "avg_launch_angle_bip": ("Launch angle", OUTCOME),
}

MODELS = [
    ("M0_baseline_prior", "M0\nPrior only", MUTED),
    ("M1_ev_batted_ball", "M1\n+ EV / batted ball", "#56B4E9"),
    ("M2_plus_bat_speed", "M2\n+ Bat speed", ORANGE),
    ("M3_plus_2025_swing_geom", "M3\n+ Swing geometry", BLUE),
]
VERDICT_COLORS = {
    "Adopted": GREEN,
    "Marginal": "#9A6A00",
    "Rejected": "#A33B00",
    "Baseline": "#5F6670",
}
OUTCOMES = [
    ("xwobacon", "xwOBACON", "xwOBA", 4),
    ("barrel_pct", "Barrel %", "percentage points", 2),
    ("hard_hit_pct", "Hard-Hit %", "percentage points", 2),
    ("whiff_pct", "Whiff %", "percentage points", 2),
]
ZONES = ["High (>0.67)", "Middle (0.33-0.67)", "Low (<0.33)"]


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10,
        "axes.edgecolor": "#8A9099",
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "text.color": INK,
        "legend.frameon": False,
    })


def metric_info(name):
    """Return (label, group) for a season metric or its delta_ form, with or without avg_."""
    name = name.removeprefix("delta_")
    return METRICS[name if name in METRICS else f"avg_{name}"]


def format_p(value):
    if pd.isna(value):
        return "p n/a"
    return "p<0.001" if value < 0.001 else f"p={value:.3f}"


def one_row(frame, **keys):
    match = frame
    for column, value in keys.items():
        match = match[match[column] == value]
    if len(match) != 1:
        raise ValueError(f"Expected exactly one row for {keys}, found {len(match)}")
    return match.iloc[0]


def save(fig, path):
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"Saved {path}")


def fig_repeatability(results_dir, path):
    data = pd.read_csv(results_dir / "rq1_repeatability.csv")
    recent = data[data["pair_window"] == "2025->2026"].sort_values("pearson_r", ascending=False)
    earlier = data[data["pair_window"] == "2024->2025"].set_index("metric")["pearson_r"]

    fig, ax = plt.subplots(figsize=(10.5, 7.6), constrained_layout=True)
    for y, row in enumerate(recent.itertuples()):
        color = GROUP_COLORS[metric_info(row.metric)[1]]
        ax.plot([row.ci_low_95, row.ci_high_95], [y, y], color=color, lw=2.4,
                solid_capstyle="round", zorder=2)
        ax.scatter(row.pearson_r, y, s=75, color=color, edgecolor="white", zorder=4)
        ax.scatter(earlier.get(row.metric, np.nan), y, s=42, marker="D", facecolor="none",
                   edgecolor="#6B727C", linewidth=1.1, zorder=3)
        ax.text(1.02, y, f"{row.pearson_r:.2f}", transform=ax.get_yaxis_transform(),
                va="center", fontweight="bold", color=color)
    ax.text(1.02, -0.9, "r", transform=ax.get_yaxis_transform(), va="center", fontweight="bold")
    ax.set_yticks(range(len(recent)), [metric_info(m)[0] for m in recent["metric"]])
    ax.set_ylim(len(recent) - 0.4, -0.6)
    ax.set_xlim(min(0, recent["ci_low_95"].min() - 0.05, earlier.min() - 0.05), 1.0)
    ax.axvline(0, color="#8A9099", lw=0.9)
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Year-over-year Pearson r (same batter, consecutive seasons)")
    counts = recent["n_batters"]
    batters = f"{counts.min():,}" if counts.min() == counts.max() else f"{counts.min():,}-{counts.max():,}"
    ax.set_title(f"Year-over-year repeatability of batter metrics, 2025 to 2026 (n = {batters} batters)", pad=22)
    handles = [Line2D([], [], marker="o", color=c, lw=2.4, markersize=8, label=g)
               for g, c in GROUP_COLORS.items()]
    handles.append(Line2D([], [], marker="D", ls="", markerfacecolor="none", color="#6B727C",
                          label="2024 to 2025 (same metric)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2,
               title="Filled point = 2025 to 2026 r; line = 95% CI")
    save(fig, path)


def fig_forecast(results_dir, path):
    data = pd.read_csv(results_dir / "rq2_incremental_forecast.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.14, w_pad=0.12)
    for ax, (key, title, unit, decimals) in zip(axes.flat, OUTCOMES):
        rows = [one_row(data, target=f"next_{key}", model_name=m) for m, _, _ in MODELS]
        rmse = [row["test_rmse"] for row in rows]
        bars = ax.bar(range(len(MODELS)), rmse, width=0.66, color=[c for _, _, c in MODELS])
        for bar, value in zip(bars, rmse):
            change = "" if bar is bars[0] else f"\n{100 * (value / rmse[0] - 1):+.1f}% vs M0"
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(rmse) * 0.02,
                    f"{value:.{decimals}f}{change}", ha="center", va="bottom", fontsize=9)
        m3 = rows[-1]
        delta = m3["test_rmse"] - rows[-2]["test_rmse"]
        color = VERDICT_COLORS[m3["verdict"]]
        ax.text(0.0, 1.03,
                f"M3 vs M2:  ΔRMSE {delta:+.{decimals + 1}f}   |   bootstrap {format_p(m3['bootstrap_p_vs_m2'])}",
                transform=ax.transAxes, va="bottom", fontsize=9.5)
        ax.text(0.99, 1.03, f"M3 {m3['verdict']}", transform=ax.transAxes, ha="right", va="bottom",
                color="white", fontweight="bold", fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor=color, edgecolor="none"))
        ax.set_title(f"Next-season {title}  (2026 holdout n = {int(m3['n_test']):,})", pad=30)
        ax.set_xticks(range(len(MODELS)), [label for _, label, _ in MODELS], fontsize=9)
        ax.set_ylim(0, max(rmse) * 1.18)
        ax.set_ylabel(f"Test RMSE ({unit})")
        ax.grid(axis="y")
        ax.tick_params(axis="x", length=0)
    fig.suptitle("2026 blind-holdout forecast error by feature set (lower is better)",
                 fontsize=14, fontweight="bold")
    save(fig, path)


def draw_heatmap(ax, matrix, group, bins, cmap, norm):
    cells = matrix[matrix["pitch_group_broad"] == group].set_index(["zone_height_bin", "attack_angle_bin"])
    for y, zone in enumerate(ZONES):
        for x, angle in enumerate(bins):
            cell = cells.loc[(zone, angle)] if (zone, angle) in cells.index else None
            value = np.nan if cell is None else cell["avg_xwobacon"]
            if pd.isna(value):
                face, ink = "#F1F2F4", "#5F6670"
            else:
                face = cmap(norm(value))
                luminance = np.dot(face[:3], (0.2126, 0.7152, 0.0722))
                ink = "white" if luminance < 0.5 else INK
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=face, edgecolor="white", lw=2,
                                   hatch="///" if cell is None else None))
            if cell is None:
                ax.text(x, y, "too few\nswings", ha="center", va="center", color=ink, fontsize=9,
                        bbox=dict(facecolor="#F1F2F4", edgecolor="none", pad=2))
                continue
            main = "n/a" if pd.isna(value) else f"{value:.3f}"
            whiff = "n/a" if pd.isna(cell["whiff_pct"]) else f"{cell['whiff_pct']:.1f}%"
            ax.text(x, y - 0.2, main, ha="center", va="center", color=ink, fontsize=12, fontweight="bold")
            ax.text(x, y + 0.08, f"Whiff {whiff}", ha="center", va="center", color=ink, fontsize=8.5)
            ax.text(x, y + 0.29, f"BIP n={int(cell['n_bip']):,}", ha="center", va="center", color=ink, fontsize=7.5)
    ax.set_xlim(-0.5, len(bins) - 0.5)
    ax.set_ylim(len(ZONES) - 0.5, -0.5)
    labels = [b.split(": ", 1)[-1].replace(" (", "\n(") for b in bins]
    ax.set_xticks(range(len(bins)), labels, fontsize=8.5)
    ax.set_yticks(range(len(ZONES)), [z.replace(" (", "\n(") for z in ZONES])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Attack angle at contact")


def separated_limits(values, upper):
    """Give each twin axis its own half so the two trend lines never cross."""
    low, high = values.min(), values.max()
    span = (high - low) or 1.0
    near, far = 0.45 * span, 1.7 * span
    return (low - far, high + near) if upper else (low - near, high + far)


def fig_plane_matching(results_dir, path):
    matrix = pd.read_csv(results_dir / "rq3_height_attack_matrix.csv")
    trend = pd.read_csv(results_dir / "rq3_changeup_trend.csv")
    trend = trend[trend["pitch_type"] == "CH"].sort_values("game_year")
    groups = {"Fastball": "Fastball",
              "Low-IVB Changeup": "Low-IVB changeup/splitter (IVB ≤ 2 in)"}
    shown = matrix[matrix["pitch_group_broad"].isin(groups)]
    bins = sorted(matrix["attack_angle_bin"].dropna().unique())
    norm = Normalize(shown["avg_xwobacon"].min(), shown["avg_xwobacon"].max())
    cmap = plt.get_cmap("cividis")

    fig = plt.figure(figsize=(16, 11), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.06, wspace=0.03)
    heat_axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    for ax, letter, (group, label) in zip(heat_axes, "AB", groups.items()):
        draw_heatmap(ax, matrix, group, bins, cmap, norm)
        ax.set_title(f"{letter}. {label}: 2026 xwOBACON", pad=10)
    heat_axes[0].set_ylabel("Pitch height within strike zone")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=heat_axes,
                 label="Average xwOBACON", shrink=0.85, pad=0.01)

    ax = fig.add_subplot(grid[1, :])
    twin = ax.twinx()
    years = trend["game_year"].to_numpy()
    series = [
        (ax, trend["avg_ivb_in"], BLUE, "o", "Average IVB (in)", "{:.2f} in", 13, True),
        (twin, trend["pct_low_ivb_le2"], VERMILION, "s", "Low-IVB share, IVB ≤ 2 in (%)", "{:.1f}%", -19, False),
    ]
    for axis, values, color, marker, label, template, offset, upper in series:
        axis.plot(years, values, color=color, marker=marker, lw=2.8, markersize=9)
        axis.set_ylim(*separated_limits(values, upper))
        axis.set_ylabel(label, color=color, fontweight="bold")
        axis.tick_params(axis="y", colors=color)
        for year, value in zip(years, values):
            axis.annotate(template.format(value), (year, value), xytext=(0, offset),
                          textcoords="offset points", ha="center", color=color, fontweight="bold")
    twin.spines["right"].set_visible(True)
    ax.set_xticks(years, [f"{y}\n(n = {n:,} CH)" for y, n in zip(years, trend["n_pitches"])])
    ax.set_xlim(years.min() - 0.3, years.max() + 0.3)
    ax.grid(axis="y")
    ax.set_title("C. Changeup (CH) induced vertical break and low-IVB share, 2024-2026", pad=10)
    save(fig, path)


def fig_natural_experiment(results_dir, path):
    data = pd.read_csv(results_dir / "rq4_natural_experiment.csv")
    mechanics = list(dict.fromkeys(data["mechanic_delta"]))
    labels = [f"Δ {metric_info(m)[0]}" for m in mechanics]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True, sharey=True)
    fig.get_layout_engine().set(h_pad=0.14, w_pad=0.12)
    for ax, (key, title, unit, decimals) in zip(axes.flat, OUTCOMES):
        rows = [one_row(data, mechanic_delta=m, outcome_delta=f"delta_{key}") for m in mechanics]
        limit = max(abs(row["adj_beta_per_sd"]) for row in rows) * 2.0
        for y, row in enumerate(rows):
            beta, significant = row["adj_beta_per_sd"], row["verdict"] == "Significant"
            ax.barh(y, beta, height=0.62, color=VERMILION if significant else MUTED)
            side = 1 if beta >= 0 else -1
            ax.text(beta + side * limit * 0.02, y, f"{beta:+.{decimals}f}  ({format_p(row['adj_p'])})",
                    ha="left" if side > 0 else "right", va="center", fontsize=9,
                    fontweight="bold" if significant else "normal")
        ax.axvline(0, color=INK, lw=1.1)
        ax.set_xlim(-limit, limit)
        ax.set_title(f"Δ {title}  (n = {int(rows[0]['n_pairs']):,} batter pairs)")
        ax.set_xlabel(f"Adjusted effect per +1 SD mechanic change ({unit})")
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    axes[0, 0].set_yticks(range(len(mechanics)), labels)
    axes[0, 0].invert_yaxis()
    fig.suptitle("Within-batter swing changes and outcome changes, adjusted for regression to the mean",
                 fontsize=14, fontweight="bold")
    fig.legend(handles=[Patch(color=VERMILION, label="Significant (p < 0.05)"),
                        Patch(color=MUTED, label="Non-significant")],
               loc="outside lower center", ncol=2)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    fig_repeatability(args.results_dir, args.figures_dir / "fig1_repeatability_ranking.png")
    fig_forecast(args.results_dir, args.figures_dir / "fig2_oos_forecast_comparison.png")
    fig_plane_matching(args.results_dir, args.figures_dir / "fig3_plane_matching_changeup.png")
    fig_natural_experiment(args.results_dir, args.figures_dir / "fig4_natural_experiment.png")
    print("FIGURES_OK")


if __name__ == "__main__":
    main()
