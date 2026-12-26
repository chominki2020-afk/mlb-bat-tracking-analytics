**Language:** [한국어](README.md) | **English** · **Live Web App:** [Open Streamlit Bat-Tracking Explorer](https://mlb-bat-tracking-analytics-hdduowmtinqg2vqjri7gj2.streamlit.app/)

# ⚾ MLB Bat Tracking & Pitch-Plane Analytics (2024–2026)

> A chronological out-of-sample research study on **978,970 tracked MLB Statcast swings (903 batters; 879,605 Baseball Savant competitive swings across 902 batters)** and **291,324 changeups/splitters (2024–2026)** evaluating Statcast's May 2025 swing-geometry metrics (`attack_angle`, `swing_path_tilt`, `attack_direction`, `intercept_x/y`) across repeatability, blind forecasting, pitch-swing plane matching, and within-batter swing adjustments.
> *(Source windows: `2024-04-01`–`09-30`, `2025-03-27`–`09-28`, `2026-03-25`–`09-27`, excluding early March games. 2026 ABS pitch-challenge modeling was intentionally excluded because raw Statcast `des` only retains PA-ending text, missing most mid-count challenges and creating severe selection bias.)*

## At a Glance

| Research Question | Verified Findings (2024–2026 Data · 2026 Blind Holdout) | Verdict |
| --- | --- | --- |
| **RQ1. Are 2025 swing-geometry metrics repeatable batter skills?** | `2025→2026` (`n = 293`): **Swing length `r = 0.944` · Bat speed `0.930` · Swing-path tilt `0.929` · Intercept X `0.914` · Intercept Y `0.874` · Attack angle `0.867` · Attack direction `0.854`**. All five continuous swing-geometry metrics exceed batted-ball outcomes (`Hard-Hit% 0.818`, `Barrel% 0.781`, `xwOBACON 0.754`); `ideal_attack_angle_pct` (`0.816`) is level with `Hard-Hit%`. | **Strong underlying traits** |
| **RQ2. Do 2025 swing metrics improve blind 2026 forecasts beyond bat speed & EV?** | Fit on `2024→2025` (`n = 298`), scored blind on `2025→2026` (`n = 293`), `M3 (+2025 Swing Geometry)` vs. `M2 (+Bat Speed)`, one-sided paired bootstrap: **`Barrel%` RMSE `2.89 → 2.82%p` (`p = 0.029`, Holm `0.116`, not significant after correction)**; **`xwOBACON` `0.0359 → 0.0351` (`p = 0.064`, Holm `0.192`)** marginal. **`Hard-Hit%` degraded (`5.65 → 5.74%p`, `p = 0.983`)**, and **`Whiff%` was best predicted by prior-year `Whiff%` alone (`M0 = 3.25%p`)**. | **Adopted on `Barrel%` (one-sided; not sig after Holm); Marginal on `xwOBACON`; Rejected on `Hard-Hit%`; Not adopted on `Whiff%`** |
| **RQ3. How does the 2024–2026 low-IVB changeup surge interact with swing planes?** | League `CH` (`n = 223,730`) average IVB dropped **`5.25 → 4.15 in`**, low-IVB (`≤ 2 in`) share jumped **`24.5% → 33.4%`**, and allowed `xwOBACON` fell **`.346 → .334`**. In 2026, **high-zone fastballs (`High > 0.67`)** favor upward swings (`14–20°`: `.390 xwOBACON`, `18.5%` whiff; all-height high-IVB 4-seamers: `.411`, `17.8%`), whereas **low-zone low-IVB changeups (`Low < 0.33`)** punish those exact planes (`37.3%` whiff at `14–20°`, **`65.0%` whiff & `.281 xwOBACON` at `>20°`**). | **Opposing vertical-plane synergy quantified** |
| **RQ4. Do real within-batter swing changes move outcomes?** | Pooled consecutive pairs (`n = 591`, controlling for baseline outcome & baseline mechanic): `+1 SD` **bat speed** yields **`+0.0122 xwOBACON`** (`p = 3.8e-17`), **`+1.07%p Barrel%`** (`p = 1.0e-20`), and **`+1.74%p Hard-Hit%`** with a non-significant whiff shift (`+0.26%p`, `p = 0.0503`). `+1 SD` **attack angle** gains `+1.03%p Barrel%` but triggers **`+1.51%p Whiff%`** (`p = 1.4e-30`). Longer swings add modest power (`+0.0041 xwOBACON`, `p = 0.009`) at a steep `+0.86%p Whiff%` cost (`p = 1.6e-10`). | **Power-vs-whiff tradeoff mapped** |

Full statistical notes and 2025→2026 player case studies (Miguel Vargas, Cam Smith, Alec Burleson, Daulton Varsho) are documented in [Findings Report (Korean)](docs/FINDINGS_REPORT.md).

---

## Key Figures

| Repeatability (`RQ1`) | 2026 Blind Forecast (`RQ2`) |
| --- | --- |
| ![Repeatability](figures/fig1_repeatability_ranking.png) | ![Forecast comparison](figures/fig2_oos_forecast_comparison.png) |

| Pitch-Swing Plane Matching & Changeup IVB Surge (`RQ3`) | Within-Batter Swing Changes (`RQ4`) |
| --- | --- |
| ![Plane matching](figures/fig3_plane_matching_changeup.png) | ![Natural experiment](figures/fig4_natural_experiment.png) |

---

## Methodological Standards & Limitations

- **Baseball Savant Competitive-Swing Filter**: Excludes bunt attempts (`foul_bunt`, `missed_bunt`, `bunt_foul_tip`, `swinging_pitchout`) and retains each batter-season's fastest 90% of non-bunt swings plus any remaining `60+ mph` non-bunt swing yielding a `90+ mph` ball in play (`879,605` of `978,970` tracked swings, `89.85%`, verified by automated tests).
- **Strict Batted-Ball Definitions**: `hard_hit_pct`, `barrel_pct` (official Statcast `launch_speed_angle = 6`), and `avg_xwobacon` restrict strictly to balls in play (`description = 'hit_into_play'`) so foul balls never contaminate denominators.
- **Zero Temporal Leakage & Multiplicity Transparency**: `StandardScaler` and `RidgeCV` in `RQ2` are fit exclusively on `2024→2025` pairs (`n = 298`) and scored blind on `2025→2026` pairs (`n = 293`). `bootstrap_p_vs_m2` is a **one-sided improvement test** (`P(RMSE_M3 >= RMSE_M2)`, 1,000 resamples, `seed = 42`), reported alongside 4-target Holm-adjusted `bootstrap_p_holm` (`Barrel%` raw `0.029`, Holm `0.116`; `xwOBACON` raw `0.064`, Holm `0.192`).
- **RQ4 Caveats**: `RQ4` evaluates observational within-batter changes rather than randomized interventions, and its 24 OLS regressions do not apply multiple-comparison correction or batter-clustered standard errors across the 232 batters appearing in both consecutive windows.

---

## Quick Start

Committed 3-season real samples (`data/sample_swings.csv` 29,400 swings, `data/sample_changeups.csv` 10,500 pitches, `data/batter_lookup.csv` 903 batters) and pre-aggregated tables in `results/` let anyone launch the 4-tab Streamlit web app (`app.py`) and run all automated tests without the 1.32 GB raw CSVs:

```bash
pip install -r requirements.txt

# 1) Launch the 4-tab interactive Streamlit web app (402 qualified 2026 batters & RQ1-RQ4)
streamlit run app.py

# 2) Run automated Streamlit AppTest and helper checks
python tests/test_app.py

# 3) Reproduce sample pipeline and run 61 automated verification checks
python src/01_prepare_data.py --mode sample
python src/02_validate_bat_tracking.py --mode sample
python tests/test_bat_tracking.py --mode sample

# 4) Reproduce full 979k-swing pipeline, 4 figures, and 69 full checks
python src/01_prepare_data.py --mode full --raw-dir /path/to/statcast_csvs
python src/02_validate_bat_tracking.py --mode full
python src/03_make_figures.py --results-dir results --figures-dir figures
python tests/test_bat_tracking.py --mode full --check-figures
```

