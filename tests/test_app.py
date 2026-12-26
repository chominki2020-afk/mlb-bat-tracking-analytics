"""Checks for the app data helpers and a headless run of the Streamlit app."""
import logging
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

from src import app_data as ad

EXPECTED_ROWS = {
    "leaderboard": 402, "seasons": 1193, "repeatability": 26, "forecast": 16, "changeup_trend": 6,
    "plane_matching": 25, "height_attack": 45, "natural_experiment": 24, "swing_changers": 25,
}
TAB_LABELS = [
    "2026 타자 스윙 탐색기", "스킬 재현성 & 2026 블라인드 예측",
    "투구 평면 상성 & 체인지업 추이", "스윙 변화 자연실험 & 선수 사례",
]


class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def capture_streamlit_logs() -> LogCapture:
    """Streamlit loggers do not propagate, so each one needs the handler."""
    capture = LogCapture()
    # AppTest itself runs without a browser session, which this logger always reports.
    logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)
    for name in list(logging.root.manager.loggerDict):
        if name.split(".")[0] == "streamlit":
            logging.getLogger(name).addHandler(capture)
    return capture


def test_tables(tables):
    assert {name: len(frame) for name, frame in tables.items()} == EXPECTED_ROWS
    assert tables["changeup_trend"]["n_pitches"].sum() == 291_324
    assert not tables["seasons"].duplicated(["batter_id", "game_year"]).any()


def test_filters(league):
    for query in ("Rodriguez", "RODRÍGUEZ", "julio rodriguez", "  rodriguez  "):
        assert "Julio Rodríguez" in ad.filter_batters(league, query)["batter_name"].tolist(), query
    for query in ("O'Neill", "O\u2019Neill", "oneill"):
        assert "Tyler O'Neill" in ad.filter_batters(league, query)["batter_name"].tolist(), query
    assert "J.P. Crawford" in ad.filter_batters(league, "jp crawford")["batter_name"].tolist()
    assert "Pete Crow-Armstrong" in ad.filter_batters(league, "crow armstrong")["batter_name"].tolist()
    assert len(ad.filter_batters(league, "   ")) == len(league)
    assert ad.filter_batters(league, "(.*").empty
    empty = ad.filter_batters(league, "no such batter")
    assert len(empty) == 0 and list(empty.columns) == list(league.columns)
    assert ad.filter_batters(league, bat_speed=(200, 210)).empty
    for side in ("R", "L", "S"):
        assert set(ad.filter_batters(league, bat_side=side)["bat_side"]) == {side}
    ranged = ad.filter_batters(league, min_swings=600, bat_speed=(72, 75), attack_angle=(5, 12))
    assert not ranged.empty and ranged["n_comp_swings"].min() >= 600
    assert ranged["avg_bat_speed"].between(72, 75).all() and ranged["avg_attack_angle"].between(5, 12).all()
    labels = ad.batter_labels(league)
    assert len(set(labels.values())) == len(league)


def test_percentiles(league):
    percentiles = ad.league_percentiles(league)
    assert percentiles.shape == (len(league), len(ad.METRICS))
    assert percentiles.notna().all().all() and percentiles.stack().between(0, 100).all()
    by_id = league.set_index("batter_id")
    assert percentiles.loc[by_id["avg_bat_speed"].idxmax(), "avg_bat_speed"] == 100
    assert percentiles.loc[by_id["whiff_pct"].idxmin(), "whiff_pct"] == 100
    batter = by_id["whiff_pct"].idxmax()
    profile = ad.player_percentiles(league, batter).set_index("metric")
    assert profile.loc["whiff_pct", "percentile"] == 0
    assert profile.loc["whiff_pct", "raw_value"] == by_id["whiff_pct"].max()
    assert profile.loc["whiff_pct", "label"] == ad.LOWER_WHIFF_LABEL
    traits = set(profile.index[profile["kind"] == ad.TRAIT])
    assert traits == {"avg_swing_length", "avg_attack_angle", "avg_swing_path_tilt"}


def test_history(seasons):
    counts = seasons.groupby("batter_id").size()
    shuffled = seasons.sample(frac=1, random_state=0)
    assert ad.season_history(shuffled, counts.idxmax())["game_year"].tolist() == ad.SEASONS
    assert len(ad.season_history(seasons, counts.idxmin())) == 1
    assert ad.season_history(seasons, -1).empty


def test_heatmap(matrix):
    for group in ad.PITCH_GROUPS:
        for metric in ad.HEATMAP_METRICS:
            pivot = ad.heatmap_pivot(matrix.sample(frac=1, random_state=0), group, metric)
            assert pivot.index.tolist() == ["High (>0.67)", "Middle (0.33-0.67)", "Low (<0.33)"]
            assert pivot.columns[0] == "1: Steep Down (<2°)" and pivot.columns[-1] == "5: Uppercut (>20°)"
            assert pivot.shape == (3, 5) and pivot.notna().all().all()
    whiff = ad.heatmap_pivot(matrix, "Low-IVB Changeup", "whiff_pct")
    assert round(whiff.loc["Low (<0.33)", "5: Uppercut (>20°)"], 1) == 65.0


def test_experiment_ci(experiment):
    effects = ad.experiment_effects(experiment, "delta_whiff_pct").set_index("mechanic_delta")
    speed = effects.loc["delta_bat_speed"]
    assert speed["adj_p"] > 0.05 and (speed["adj_beta_per_sd"] - speed["ci_half"]) < 0
    for outcome in experiment["outcome_delta"].unique():
        frame = ad.experiment_effects(experiment, outcome)
        sig = frame["adj_p"] < 0.05
        excludes_zero = (frame["adj_beta_per_sd"] - frame["ci_half"] > 0) | (frame["adj_beta_per_sd"] + frame["ci_half"] < 0)
        assert (sig == excludes_zero).all(), outcome


def check(at, context):
    assert not at.exception, f"{context}: {[e.value for e in at.exception]}"
    assert not at.error, f"{context}: {[e.value for e in at.error]}"
    assert not at.warning, f"{context}: {[e.value for e in at.warning]}"


def metric_value(at, label):
    return next(m.value for m in at.metric if m.label == label)


def markdown(at):
    return " ".join(m.value for m in at.markdown)


def set_radio(at, key, value):
    at.radio(key=key).set_value(value).run()
    check(at, f"{key}={value}")


def test_app(tables):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    check(at, "first run")
    assert [tab.label for tab in at.tabs] == TAB_LABELS
    chart_count = len(at.get("plotly_chart"))
    assert chart_count == 10, chart_count
    assert metric_value(at, "전체 트래킹 스윙") == "978,970"
    assert metric_value(at, "Savant 기준 경쟁 스윙") == "879,605"
    assert metric_value(at, "2026 규정 타자") == "402명"
    assert metric_value(at, "체인지업 + 스플리터") == "291,324구"

    at.text_input(key="search").set_value("rodriguez").run()
    check(at, "accent-insensitive search")
    assert any("Julio Rodríguez" in option for option in at.selectbox(key="player_id").options)
    at.text_input(key="search").set_value("no such batter").run()
    check(at, "no search result")
    assert any("조건에 맞는 타자가 없습니다" in info.value for info in at.info)
    assert len(at.get("plotly_chart")) == chart_count - 3
    at.text_input(key="search").set_value("").run()
    check(at, "cleared search")
    assert len(at.selectbox(key="player_id").options) == 402

    seasons, league = tables["seasons"], tables["leaderboard"]
    counts = seasons[seasons["batter_id"].isin(league["batter_id"])].groupby("batter_id").size()
    gap_years = seasons.groupby("batter_id")["game_year"].agg(tuple)
    players = {
        "one season": counts[counts == 1].index[0], "three seasons": counts[counts == 3].index[0],
        "gap season": gap_years[gap_years == (2024, 2026)].index[0],
    }
    names = league.set_index("batter_id")["batter_name"]
    for batter in league.loc[league["batter_name"].duplicated(keep=False), "batter_id"]:
        players[f"shared name {batter}"] = batter
    for context, batter in players.items():
        at.selectbox(key="player_id").set_value(int(batter)).run()
        check(at, context)
        assert at.selectbox(key="player_id").value == batter
        assert names[batter] in markdown(at)
        assert any("하나뿐" in info.value for info in at.info) == (counts[batter] == 1), context

    for side in ("R", "L", "S", ad.ALL_SIDES):
        at.selectbox(key="bat_side").set_value(side).run()
        check(at, f"side {side}")
    for option in ("whiff_pct", "avg_swing_length", "barrel_pct"):
        at.selectbox(key="color_metric").set_value(option).run()
        check(at, f"color {option}")
    at.slider(key="min_swings").set_value(1200).run()
    at.slider(key="angle_range").set_value((0, 0)).run()
    check(at, "empty slider range")
    assert any("조건에 맞는 타자가 없습니다" in info.value for info in at.info)

    for window in ("2024->2025", "2025->2026", "두 구간 나란히"):
        set_radio(at, "rq1_window", window)
    expected = {
        "next_barrel_pct": ("M3", "0.029", "0.116", "Holm 보정 후 비유의"),
        "next_xwobacon": ("M3", "0.064", "0.192", "경계"),
        "next_hard_hit_pct": ("M2", "0.983", "0.983", "판정: 기각"),
        "next_whiff_pct": ("M0", "0.269", "0.538", "M0 최우수"),
    }
    for target, (best, p, holm, verdict) in expected.items():
        set_radio(at, "rq2_target", target)
        assert metric_value(at, "최소 오차 모델") == best
        assert metric_value(at, "단측 p (M3 < M2)") == p
        assert metric_value(at, "Holm 보정 p") == holm
        assert verdict in markdown(at)

    for metric in ("pct_low_ivb_le2", "bip_xwobacon", "whiff_pct", "avg_ivb_in"):
        set_radio(at, "rq3_trend_metric", metric)
    for group in ad.PITCH_GROUPS:
        set_radio(at, "rq3_group", group)
        for metric in ad.HEATMAP_METRICS:
            set_radio(at, "rq3_metric", metric)
    for metric in ("whiff_pct", "hard_hit_pct", "barrel_pct", "avg_xwobacon"):
        set_radio(at, "rq3_curve_metric", metric)

    for outcome in ("delta_barrel_pct", "delta_hard_hit_pct", "delta_whiff_pct", "delta_xwobacon"):
        set_radio(at, "rq4_outcome", outcome)
    at.selectbox(key="changer_id").set_value(662139).run()
    check(at, "changer")
    assert metric_value(at, "배트 스피드 2026") == "72.9 mph"


def main():
    logs = capture_streamlit_logs()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tables = ad.load_tables()
        test_tables(tables)
        test_filters(tables["leaderboard"])
        test_percentiles(tables["leaderboard"])
        test_history(tables["seasons"])
        test_heatmap(tables["height_attack"])
        test_experiment_ci(tables["natural_experiment"])
        test_app(tables)
    assert not logs.messages, logs.messages
    print("APP_TESTS_OK")


if __name__ == "__main__":
    main()
