"""
MLB 배트 트래킹 & 투구 평면 분석 대시보드 (Streamlit)

실행:
  streamlit run app.py
"""
import html
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import app_data as ad

st.set_page_config(
    page_title="MLB 배트 트래킹 · 투구 평면 분석",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRACKED_SWINGS = 978_970
COMPETITIVE_SWINGS = 879_605
REPEATED_BATTERS = 232

NAVY, BLUE, SKY, RED, GREEN, AMBER, SLATE, LIGHT = (
    "#1E3A8A", "#2563EB", "#0284C7", "#DC2626", "#16A34A", "#D97706", "#64748B", "#CBD5E1",
)
FONT = "Pretendard, 'Noto Sans KR', 'Malgun Gothic', sans-serif"
SMALL_SAMPLE = 100

SIDE_LABELS = {ad.ALL_SIDES: "전체", "R": "우타 (R)", "L": "좌타 (L)", "S": "스위치 (S)"}
COLOR_METRICS = [
    "avg_xwobacon", "barrel_pct", "hard_hit_pct", "whiff_pct",
    "ideal_attack_angle_pct", "avg_swing_length", "avg_swing_path_tilt",
]

RQ1_GROUPS = {
    "2024 배트 트래킹": (BLUE, ["avg_bat_speed", "fast_swing_pct", "avg_swing_length"]),
    "2025 신규 스윙 기하": (GREEN, [
        "avg_swing_path_tilt", "avg_intercept_x", "avg_intercept_y",
        "avg_attack_angle", "avg_attack_direction", "ideal_attack_angle_pct",
    ]),
    "스윙·타구 결과": (AMBER, ["whiff_pct", "hard_hit_pct", "barrel_pct", "avg_xwobacon"]),
}
RQ1_LABELS = {name: spec.label for name, spec in ad.METRICS.items()} | {
    "avg_intercept_x": "컨택 X (몸-배트 거리)",
    "avg_intercept_y": "컨택 Y (컨택 깊이)",
    "avg_attack_direction": "타격 방향",
}
WINDOW_SIDE_BY_SIDE = "두 구간 나란히"
WINDOWS = {"2024->2025": "2024→2025", "2025->2026": "2025→2026"}

RQ2_TARGETS = {
    "next_barrel_pct": "barrel_pct",
    "next_xwobacon": "avg_xwobacon",
    "next_hard_hit_pct": "hard_hit_pct",
    "next_whiff_pct": "whiff_pct",
}
RQ2_MODELS = {
    "M0_baseline_prior": "M0 직전 성적",
    "M1_ev_batted_ball": "M1 +EV/타구",
    "M2_plus_bat_speed": "M2 +배트 스피드",
    "M3_plus_2025_swing_geom": "M3 +2025 스윙 기하",
}
RQ2_VERDICTS = {
    "next_barrel_pct": (
        "단측 채택 (Holm 보정 후 비유의)", "amber",
        "단측 검정에서는 2025 스윙 기하를 더한 M3의 오차가 줄었지만, 4개 타깃 Holm 보정 후에는 유의하지 않습니다. "
        "배럴은 빠른 타구속도와 이상적 발사각이 함께 필요해 각도 지표가 추가 신호를 줄 수 있다는 해석과 방향은 일치합니다.",
    ),
    "next_xwobacon": (
        "경계 (방향성 개선)", "amber",
        "M3의 오차가 가장 작지만 단측 p가 0.05를 넘고 Holm 보정 후에는 더 멀어집니다. "
        "개선 방향만 확인된 결과이며 확정적 근거로 쓰기 어렵습니다.",
    ),
    "next_hard_hit_pct": (
        "기각", "red",
        "스윙 기하를 더하면 오히려 오차가 커졌습니다. 95 mph 이상 타구는 타격 에너지가 지배하므로 "
        "배트 스피드까지만 넣은 M2가 최고였습니다.",
    ),
    "next_whiff_pct": (
        "미채택 (M0 최우수)", "slate",
        "직전 연도 헛스윙률만 쓴 M0가 전체 최고였습니다. M3는 M2보다 조금 낫지만 유의하지 않고 M0에도 미치지 못합니다.",
    ),
}

TREND_METRICS = {
    "avg_ivb_in": ("평균 IVB", "in", ".2f"),
    "pct_low_ivb_le2": ("저-IVB(≤ 2 in) 비중", "%", ".1f"),
    "bip_xwobacon": ("피 xwOBACON", "", ".3f"),
    "whiff_pct": ("헛스윙률 (Whiff%)", "%", ".1f"),
}
PITCH_NAMES = {"CH": ("체인지업 (CH)", GREEN), "FS": ("스플리터 (FS)", SKY)}
GROUP_LABELS = {
    "Fastball": "패스트볼",
    "Low-IVB Changeup": "저-IVB 체인지업",
    "Breaking/Other": "브레이킹·기타",
}
ANGLE_LABELS = dict(zip(ad.ATTACK_ANGLE_ORDER, [
    "2° 미만<br>다운", "2–8°<br>플랫", "8–14°<br>이상(낮음)", "14–20°<br>이상(높음)", "20° 초과<br>어퍼컷",
]))
ZONE_LABELS = dict(zip(ad.ZONE_ORDER, ["높은 존 (0.67 초과)", "가운데 (0.33–0.67)", "낮은 존 (0.33 미만)"]))
FAMILY_LABELS = {
    "High-IVB 4-Seam": ("하이-IVB 포심 (≥ 16 in, 전 존)", RED),
    "Other Fastball": ("기타 패스트볼", AMBER),
    "Low-IVB Changeup": ("저-IVB 체인지업 (≤ 2 in)", GREEN),
    "Standard Offspeed": ("일반 오프스피드", SKY),
    "Breaking": ("브레이킹볼", "#7C3AED"),
}

RQ4_OUTCOMES = {
    "delta_xwobacon": "avg_xwobacon",
    "delta_barrel_pct": "barrel_pct",
    "delta_hard_hit_pct": "hard_hit_pct",
    "delta_whiff_pct": "whiff_pct",
}
RQ4_MECHANICS = {
    "delta_bat_speed": "배트 스피드",
    "delta_swing_length": "스윙 길이",
    "delta_attack_angle": "어택 앵글",
    "delta_ideal_aa_pct": "이상 어택 앵글 비율",
    "delta_swing_path_tilt": "스윙 궤적 기울기",
    "delta_intercept_y": "컨택 깊이 (Y)",
}
RQ4_STRENGTH = {
    "strong": ("p < 1e-8 (강한 신호)", NAVY),
    "nominal": ("p < 0.05 (미보정)", "#60A5FA"),
    "none": ("비유의 (p ≥ 0.05)", LIGHT),
}
CASE_NOTES = {
    678246: "배트 스피드 증속과 타구질 상승이 함께 나타난 사례입니다.",
    701358: "더 빠른 스윙과 어택 앵글 상승에도 헛스윙 증가는 작았습니다.",
    676475: "어택 앵글을 올리며 타구질이 올랐고, 헛스윙도 일부 늘었습니다.",
    662139: "감속·플랫화와 함께 헛스윙이 크게 줄고 타구질도 하락했습니다.",
}

CUSTOM_CSS = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

html, body, [class*="css"] {
    font-family: 'Pretendard', 'Noto Sans KR', 'Malgun Gothic', -apple-system, BlinkMacSystemFont, sans-serif;
}
.block-container { padding-top: 2.6rem; padding-bottom: 2.5rem; max-width: 1380px; }

.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
    color: #FFFFFF;
    padding: 1.45rem 1.8rem;
    border-radius: 16px;
    margin-bottom: 0.6rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
}
.hero-banner h1 {
    margin: 0 0 0.35rem 0; padding: 0; font-size: 1.65rem; font-weight: 800;
    letter-spacing: -0.02em; color: #FFFFFF;
}
.hero-banner p { margin: 0 0 0.85rem 0; font-size: 0.93rem; line-height: 1.55; color: #CBD5E1; }
.hero-chips { display: flex; flex-wrap: wrap; gap: 0.45rem; }
.hero-chip {
    background: rgba(255, 255, 255, 0.13); border: 1px solid rgba(255, 255, 255, 0.22);
    color: #F8FAFC; padding: 0.25rem 0.7rem; border-radius: 999px; font-size: 0.79rem; font-weight: 600;
}

div[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    padding: 13px 16px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { font-size: 0.80rem !important; font-weight: 600 !important; color: #475569 !important; }
div[data-testid="stMetricValue"] { font-size: 1.44rem !important; font-weight: 800 !important; color: #0F172A !important; }

button[data-baseweb="tab"] { font-weight: 700 !important; font-size: 0.94rem !important; padding: 0.6rem 1.15rem !important; }

.player-head {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 0.95rem 1.25rem; margin: 0.3rem 0 0.8rem 0;
}
.player-head .name { font-size: 1.25rem; font-weight: 800; color: #0F172A; }
.player-head .meta { font-size: 0.86rem; color: #475569; margin-top: 0.15rem; }

.note { border-radius: 12px; padding: 0.85rem 1.1rem; margin: 0.35rem 0 0.9rem 0; font-size: 0.9rem; line-height: 1.6; }
.note b { display: block; margin-bottom: 0.15rem; font-size: 0.95rem; }
.note.blue { background: #EFF6FF; border: 1px solid #BFDBFE; color: #1E3A8A; }
.note.green { background: #F0FDF4; border: 1px solid #BBF7D0; color: #166534; }
.note.amber { background: #FFFBEB; border: 1px solid #FDE68A; color: #92400E; }
.note.red { background: #FEF2F2; border: 1px solid #FECACA; color: #991B1B; }
.note.slate { background: #F8FAFC; border: 1px solid #E2E8F0; color: #334155; }

.app-footer {
    margin-top: 2rem; padding: 1rem 1.25rem; border-radius: 12px; background: #F8FAFC;
    border: 1px solid #E2E8F0; color: #475569; font-size: 0.82rem; line-height: 1.7;
}
</style>
"""


@st.cache_data
def load_tables() -> dict[str, pd.DataFrame]:
    return ad.load_tables()


def note(title: str, body: str, tone: str = "blue") -> None:
    st.markdown(
        f'<div class="note {tone}"><b>{html.escape(title)}</b>{html.escape(body)}</div>',
        unsafe_allow_html=True,
    )


def show(fig: go.Figure, key: str, height: int, legend_y: float = 1.02) -> None:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=20, t=40, b=10),
        font=dict(family=FONT, size=13),
        legend=dict(orientation="h", yanchor="bottom" if legend_y > 0 else "top", y=legend_y, x=0, title_text=""),
    )
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def number_columns(columns: dict[str, tuple[str, str]]) -> dict:
    return {name: st.column_config.NumberColumn(label, format=fmt) for name, (label, fmt) in columns.items()}


def unit_diff(value: float, metric: str) -> str:
    """Signed change; percentages differ in points."""
    if metric == "avg_xwobacon":
        return f"{value:+.4f}"
    return f"{value:+.2f}%p"


def p_text(p: float) -> str:
    return f"{p:.1e}" if p < 0.001 else f"{p:.4f}"


def render_header(tables: dict[str, pd.DataFrame]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
          <h1>⚾ MLB 배트 트래킹 &amp; 투구 평면 분석 (2024–2026)</h1>
          <p>2025년 새로 공개된 스윙 기하 지표가 타자의 고유 스킬인지, 다음 시즌을 더 잘 예측하는지,
          어떤 투구 평면과 상성이 갈리는지를 시간 순서 검증으로 확인합니다.</p>
          <div class="hero-chips">
            <span class="hero-chip">2024–2026 정규시즌 Statcast</span>
            <span class="hero-chip">2026 블라인드 평가</span>
            <span class="hero-chip">Savant 기준 경쟁 스윙</span>
            <span class="hero-chip">기각 결과까지 공개</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cards = st.columns(4)
    cards[0].metric("전체 트래킹 스윙", f"{TRACKED_SWINGS:,}")
    cards[1].metric("Savant 기준 경쟁 스윙", f"{COMPETITIVE_SWINGS:,}")
    cards[2].metric("2026 규정 타자", f"{len(tables['leaderboard']):,}명", help="경쟁 스윙 250회 이상")
    cards[3].metric("체인지업 + 스플리터", f"{int(tables['changeup_trend']['n_pitches'].sum()):,}구")


def scatter_chart(shown: pd.DataFrame, league: pd.DataFrame, color: str, selected: int) -> go.Figure:
    spec = ad.METRICS[color]
    fig = go.Figure(go.Scatter(
        x=shown["avg_bat_speed"], y=shown["avg_attack_angle"], mode="markers", showlegend=False,
        marker=dict(
            size=10, color=shown[color], colorscale="Viridis", line=dict(width=0.6, color="#FFFFFF"),
            cmin=league[color].min(), cmax=league[color].max(),
            colorbar=dict(title=dict(text=spec.label, side="right"), thickness=12),
        ),
        text=shown["batter_name"].map(html.escape),
        customdata=[[ad.format_value(v, color), n] for v, n in zip(shown[color], shown["n_comp_swings"])],
        hovertemplate=(
            "<b>%{text}</b><br>배트 스피드 %{x:.1f} mph<br>어택 앵글 %{y:.1f}°<br>"
            + spec.label + " %{customdata[0]}<br>경쟁 스윙 %{customdata[1]:,}<extra></extra>"
        ),
    ))
    player = shown[shown["batter_id"] == selected]
    fig.add_trace(go.Scatter(
        x=player["avg_bat_speed"], y=player["avg_attack_angle"], mode="markers+text", showlegend=False,
        marker=dict(size=19, symbol="circle-open", color=RED, line=dict(width=3)),
        text=player["batter_name"].map(html.escape), textposition="top center",
        textfont=dict(color=RED, size=13), hoverinfo="skip",
    ))
    fig.add_hrect(
        y0=5, y1=20, fillcolor=GREEN, opacity=0.07, line_width=0,
        annotation_text="이상 어택 앵글 5–20°", annotation_position="top left",
    )
    fig.add_vline(
        x=league["avg_bat_speed"].median(), line=dict(dash="dash", width=1, color=SLATE),
        annotation_text="리그 중앙값", annotation_position="bottom right",
    )
    fig.add_hline(y=league["avg_attack_angle"].median(), line=dict(dash="dash", width=1, color=SLATE))
    fig.update_xaxes(title="평균 배트 스피드 (mph)")
    fig.update_yaxes(title="평균 어택 앵글 (°)")
    return fig


def percentile_chart(profile: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for kind, name, color in [
        (ad.DIRECTIONAL, "성과 방향 지표 (오른쪽일수록 우수)", BLUE),
        (ad.TRAIT, "스윙 성향 지표 (좋고 나쁨 아님)", "#94A3B8"),
    ]:
        rows = profile[profile["kind"] == kind]
        fig.add_trace(go.Bar(
            x=rows["percentile"], y=rows["label"], orientation="h", name=name, marker_color=color,
            text=[f"{p:.0f} · {raw}" for p, raw in zip(rows["percentile"], rows["raw_text"])],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{y}<br>%{text}<extra></extra>",
        ))
    fig.add_vline(x=50, line=dict(dash="dash", width=1, color=SLATE))
    fig.update_xaxes(title="2026 규정 타자 내 백분위", range=[0, 122], tickvals=[0, 25, 50, 75, 100])
    fig.update_yaxes(categoryorder="array", categoryarray=profile["label"][::-1].tolist())
    return fig


def history_chart(history: pd.DataFrame, seasons: pd.DataFrame) -> go.Figure:
    metrics = ["avg_bat_speed", "avg_attack_angle", "avg_xwobacon", "whiff_pct"]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[
        ad.METRICS[m].label + (f" ({ad.METRICS[m].unit.strip()})" if m == "avg_bat_speed" else "") for m in metrics
    ], vertical_spacing=0.2, horizontal_spacing=0.12)
    league = seasons.groupby("game_year")[metrics].median().reindex(ad.SEASONS)
    player = history.set_index("game_year")[metrics].reindex(ad.SEASONS)
    years = [str(y) for y in ad.SEASONS]
    for i, metric in enumerate(metrics):
        row, col = divmod(i, 2)
        for data, name, color, dash in [
            (league, "규정 타자 중앙값", "#94A3B8", "dot"), (player, "선수", BLUE, "solid"),
        ]:
            fig.add_trace(go.Scatter(
                x=years, y=data[metric], name=name, legendgroup=name, showlegend=i == 0,
                mode="lines+markers", connectgaps=False, line=dict(color=color, dash=dash, width=2.5),
                marker=dict(size=9 if name == "선수" else 5),
                text=[ad.format_value(v, metric) for v in data[metric]],
                hovertemplate="%{x} " + name + " %{text}<extra></extra>",
            ), row=row + 1, col=col + 1)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=years)
    return fig


def render_explorer(tables: dict[str, pd.DataFrame]) -> None:
    league, seasons = tables["leaderboard"], tables["seasons"]
    st.subheader("2026 규정 타자 스윙 탐색")

    speed_bounds = (math.floor(league["avg_bat_speed"].min()), math.ceil(league["avg_bat_speed"].max()))
    angle_bounds = (math.floor(league["avg_attack_angle"].min()), math.ceil(league["avg_attack_angle"].max()))
    top = st.columns([2, 2, 2])
    search = top[0].text_input("선수 검색 (영문)", placeholder="예: Rodriguez", key="search")
    side = top[1].selectbox("타석", ad.BAT_SIDES, format_func=SIDE_LABELS.get, key="bat_side")
    color = top[2].selectbox("색상 지표", COLOR_METRICS, format_func=lambda m: ad.METRICS[m].label, key="color_metric")
    bottom = st.columns(3)
    min_swings = bottom[0].slider("최소 경쟁 스윙", 250, 1200, 250, step=50, key="min_swings")
    speed = bottom[1].slider("배트 스피드 (mph)", *speed_bounds, speed_bounds, key="speed_range")
    angle = bottom[2].slider("어택 앵글 (°)", *angle_bounds, angle_bounds, key="angle_range")

    shown = ad.filter_batters(league, search, side, min_swings, speed, angle)
    shown = shown.sort_values("avg_bat_speed", ascending=False)
    if shown.empty:
        st.info("조건에 맞는 타자가 없습니다. 검색어나 필터 범위를 넓혀 주세요.")
        return
    st.caption(f"{len(league):,}명 중 {len(shown):,}명 표시 · 점선은 규정 타자 전체의 중앙값")

    chart_slot = st.container()
    labels = ad.batter_labels(league)
    selected = st.selectbox(
        "선수 상세 (기본 정렬: 배트 스피드 높은 순)", shown["batter_id"].tolist(),
        format_func=labels.get, key="player_id",
    )
    with chart_slot:
        show(scatter_chart(shown, league, color, selected), "scatter", 500)

    row = league.set_index("batter_id").loc[selected]
    st.markdown(
        f'<div class="player-head"><div class="name">{html.escape(row["batter_name"])}</div>'
        f'<div class="meta">{html.escape(SIDE_LABELS[row["bat_side"]])} · 2026 경쟁 스윙 '
        f'{row["n_comp_swings"]:,}회 · 인플레이 {row["n_bip"]:,}개</div></div>',
        unsafe_allow_html=True,
    )
    kpis = ["avg_bat_speed", "avg_attack_angle", "avg_swing_length", "avg_xwobacon", "barrel_pct", "whiff_pct"]
    for column, metric in zip(st.columns(len(kpis)), kpis):
        column.metric(ad.METRICS[metric].label, ad.format_value(row[metric], metric))

    left, right = st.columns(2)
    with left:
        st.markdown(f"**2026 리그 백분위** (규정 타자 {len(league):,}명)")
        show(percentile_chart(ad.player_percentiles(league, selected)), "percentiles", 500)
        st.caption(
            "막대 숫자는 백분위 · 실제 값입니다. 회색(스윙 길이·어택 앵글·스윙 궤적 기울기)은 성향이라 "
            "높다고 더 좋은 것이 아닙니다. 컨택 관리는 헛스윙률을 뒤집은 백분위이며 표시된 % 값은 원래 헛스윙률입니다."
        )
    history = ad.season_history(seasons, selected)
    with right:
        st.markdown("**2024–2026 시즌별 추이**")
        show(history_chart(history, seasons), "history", 500, legend_y=-0.1)
        years = ", ".join(str(y) for y in history["game_year"])
        if len(history) == 1:
            st.info(f"규정(경쟁 스윙 250회)을 채운 시즌이 {years}년 하나뿐이라 추이 대신 한 점만 표시합니다.")
        else:
            st.caption(f"규정 충족 시즌: {years}. 규정에 못 미친 시즌은 비워 둡니다.")

    st.markdown("**필터 결과 표** (열 제목을 누르면 정렬)")
    table_columns = ["batter_name", "bat_side", "n_comp_swings", "n_bip", *ad.METRICS]
    formats = {
        name: (spec.label + (f" ({spec.unit.strip()})" if spec.unit.strip() in ("mph", "ft", "°") else ""),
               f"%.{spec.decimals}f")
        for name, spec in ad.METRICS.items()
    }
    st.dataframe(
        shown[table_columns], hide_index=True, width="stretch", height=380, key="batter_table",
        column_config={
            "batter_name": "선수", "bat_side": "타석", "n_comp_swings": "경쟁 스윙", "n_bip": "인플레이",
            **number_columns(formats),
        },
    )
    st.download_button(
        "필터 결과 CSV 내려받기", shown.to_csv(index=False).encode("utf-8-sig"),
        file_name="batter_swings_2026_filtered.csv", mime="text/csv", key="download_batters",
    )


def repeatability_chart(data: pd.DataFrame, windows: list[str]) -> go.Figure:
    latest = data[data["pair_window"] == "2025->2026"].set_index("metric")["pearson_r"]
    order = [m for _, metrics in RQ1_GROUPS.values() for m in sorted(metrics, key=latest.get, reverse=True)]
    positions = {metric: len(order) - 1 - i for i, metric in enumerate(order)}
    fig = go.Figure()
    for group, (color, metrics) in RQ1_GROUPS.items():
        for window in windows:
            rows = data[(data["pair_window"] == window) & data["metric"].isin(metrics)]
            shift = 0 if len(windows) == 1 else (0.17 if window == "2025->2026" else -0.17)
            newest = window == "2025->2026"
            fig.add_trace(go.Scatter(
                x=rows["pearson_r"], y=rows["metric"].map(positions) + shift, mode="markers",
                name=f"{group} · {WINDOWS[window]}",
                marker=dict(size=11, color=color, symbol="circle" if newest else "circle-open", line=dict(width=2)),
                error_x=dict(
                    type="data", symmetric=False, thickness=1.6, width=4,
                    array=rows["ci_high_95"] - rows["pearson_r"], arrayminus=rows["pearson_r"] - rows["ci_low_95"],
                ),
                customdata=rows[["ci_low_95", "ci_high_95", "n_batters"]],
                text=rows["metric"].map(RQ1_LABELS),
                hovertemplate="%{text}<br>r = %{x:.3f} [%{customdata[0]:.3f}, %{customdata[1]:.3f}]"
                              "<br>n = %{customdata[2]}<extra>" + WINDOWS[window] + "</extra>",
            ))
    boundary = len(order) - 0.5
    for _, metrics in list(RQ1_GROUPS.values())[:-1]:
        boundary -= len(metrics)
        fig.add_hline(y=boundary, line=dict(width=1, color=LIGHT))
    fig.update_xaxes(title="연도 간 피어슨 r (95% 신뢰구간)", range=[0.6, 1.0])
    fig.update_yaxes(
        tickvals=list(positions.values()), ticktext=[RQ1_LABELS[m] for m in positions],
        range=[-0.6, len(order) - 0.4], zeroline=False,
    )
    return fig


def render_skill(tables: dict[str, pd.DataFrame]) -> None:
    rq1 = tables["repeatability"]
    st.subheader("RQ1. 새 스윙 기하 지표는 타자 고유 스킬인가?")
    choice = st.radio(
        "비교 구간", [WINDOW_SIDE_BY_SIDE, *WINDOWS], horizontal=True, key="rq1_window",
        format_func=lambda w: WINDOWS.get(w, w),
    )
    show(repeatability_chart(rq1, list(WINDOWS) if choice == WINDOW_SIDE_BY_SIDE else [choice]), "rq1", 560)
    latest = rq1[rq1["pair_window"] == "2025->2026"].set_index("metric")
    r = latest["pearson_r"]
    note(
        "강한 고유 스킬 확인",
        f"2025→2026(n = {latest['n_batters'].iloc[0]})에서 연속 스윙 기하 5개(기울기 {r['avg_swing_path_tilt']:.3f} · "
        f"컨택 X {r['avg_intercept_x']:.3f} · 컨택 Y {r['avg_intercept_y']:.3f} · 어택 앵글 {r['avg_attack_angle']:.3f} · "
        f"타격 방향 {r['avg_attack_direction']:.3f})는 모든 타구 결과(Hard-Hit% {r['hard_hit_pct']:.3f} · "
        f"Barrel% {r['barrel_pct']:.3f} · xwOBACON {r['avg_xwobacon']:.3f})보다 안정적입니다. "
        f"다만 이상 어택 앵글 비율({r['ideal_attack_angle_pct']:.3f})은 Hard-Hit%와 같은 수준이고, "
        f"헛스윙률({r['whiff_pct']:.3f})은 타구 결과가 아닌 스윙 결과로 따로 봅니다.",
        "green",
    )

    st.divider()
    st.subheader("RQ2. 새 지표가 2026 성적 예측을 개선하는가?")
    forecast = tables["forecast"]
    st.caption(
        f"2024→2025 쌍(n = {forecast['n_train'].iloc[0]})으로만 학습하고 "
        f"2025→2026 쌍(n = {forecast['n_test'].iloc[0]})을 블라인드 평가했습니다. RMSE가 작을수록 좋습니다."
    )
    target = st.radio(
        "예측 타깃 (2026)", list(RQ2_TARGETS), horizontal=True, key="rq2_target",
        format_func=lambda t: ad.METRICS[RQ2_TARGETS[t]].label,
    )
    metric = RQ2_TARGETS[target]
    rows = forecast[forecast["target"] == target].set_index("model_name").loc[list(RQ2_MODELS)]
    is_rate = metric != "avg_xwobacon"
    rmse_format, unit = (".3f", "%p") if is_rate else (".5f", "")
    m2, m3 = rows.loc["M2_plus_bat_speed"], rows.loc["M3_plus_2025_swing_geom"]
    best = rows["test_rmse"].idxmin()

    cards = st.columns(5)
    cards[0].metric("최소 오차 모델", RQ2_MODELS[best].split()[0], help=RQ2_MODELS[best])
    cards[1].metric(
        "M3 RMSE (M2 대비)", f"{m3['test_rmse']:{rmse_format}}{unit}",
        delta=f"{m3['rmse_delta_vs_m2']:+{rmse_format}}{unit}", delta_color="inverse",
    )
    cards[2].metric("M3 R² (M2 대비)", f"{m3['test_r2']:.3f}", delta=f"{m3['test_r2'] - m2['test_r2']:+.3f}")
    cards[3].metric("단측 p (M3 < M2)", f"{m3['bootstrap_p_vs_m2']:.3f}", help="1,000회 쌍 부트스트랩 단측 개선 검정")
    cards[4].metric("Holm 보정 p", f"{m3['bootstrap_p_holm']:.3f}", help="4개 타깃 다중비교 보정")

    left, right = st.columns([3, 2])
    with left:
        ordered = rows.iloc[::-1]
        fig = go.Figure(go.Scatter(
            x=ordered["test_rmse"], y=[RQ2_MODELS[m] for m in ordered.index], mode="markers+text",
            marker=dict(size=17, color=[GREEN if m == best else "#94A3B8" for m in ordered.index]),
            text=[f"{v:{rmse_format}}{unit}" for v in ordered["test_rmse"]], textposition="top center",
            customdata=ordered["test_r2"], cliponaxis=False,
            hovertemplate="%{y}<br>RMSE %{text}<br>R² %{customdata:.3f}<extra></extra>",
        ))
        spread = rows["test_rmse"].max() - rows["test_rmse"].min()
        fig.update_xaxes(
            title="2026 블라인드 RMSE (축이 0에서 시작하지 않음)",
            range=[rows["test_rmse"].min() - spread * 0.25, rows["test_rmse"].max() + spread * 0.25],
        )
        fig.update_yaxes(range=[-0.5, 3.6])
        show(fig, "rq2", 330)
    with right:
        table = rows.reset_index()[["model_name", "test_rmse", "test_r2", "test_mae"]]
        table["model_name"] = table["model_name"].map(RQ2_MODELS)
        st.dataframe(table, hide_index=True, width="stretch", key="rq2_table", column_config={
            "model_name": "모델",
            **number_columns({
                "test_rmse": ("RMSE", f"%{rmse_format}"), "test_r2": ("R²", "%.3f"),
                "test_mae": ("MAE", f"%{rmse_format}"),
            }),
        })
    verdict, tone, explanation = RQ2_VERDICTS[target]
    note(
        f"판정: {verdict}",
        f"단측 p = {m3['bootstrap_p_vs_m2']:.3f}, Holm p = {m3['bootstrap_p_holm']:.3f}. {explanation}", tone,
    )
    st.caption("한 시즌 블라인드 표본이라 검정력에 한계가 있습니다. 4개 타깃 중 Holm 보정 후 유의한 개선은 없습니다.")


def heatmap_chart(matrix: pd.DataFrame, group: str, metric: str) -> go.Figure:
    values = ad.heatmap_pivot(matrix, group, metric)
    sample = ad.heatmap_pivot(matrix, group, "n_swings" if metric == "whiff_pct" else "n_bip")
    text = [
        [f"<b>{ad.format_value(v, metric)}</b><br>n={n:,}{'*' if n < SMALL_SAMPLE else ''}" for v, n in zip(vs, ns)]
        for vs, ns in zip(values.to_numpy(), sample.to_numpy())
    ]
    fig = go.Figure(go.Heatmap(
        z=values.to_numpy(), x=[ANGLE_LABELS[c] for c in values.columns], y=[ZONE_LABELS[i] for i in values.index],
        text=text, texttemplate="%{text}", xgap=3, ygap=3,
        colorscale="Blues" if metric == "whiff_pct" else "OrRd",
        zmin=matrix[metric].min(), zmax=matrix[metric].max(),
        colorbar=dict(title=dict(text=ad.METRICS[metric].label, side="right"), thickness=12),
        hovertemplate="%{y}<br>%{text}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="타자 어택 앵글")
    return fig


def render_planes(tables: dict[str, pd.DataFrame]) -> None:
    trend, matrix, planes = tables["changeup_trend"], tables["height_attack"], tables["plane_matching"]
    st.subheader("RQ3. 체인지업은 더 떨어지고 있는가?")
    trend_metric = st.radio(
        "추이 지표", list(TREND_METRICS), horizontal=True, key="rq3_trend_metric",
        format_func=lambda m: TREND_METRICS[m][0],
    )
    label, unit, fmt = TREND_METRICS[trend_metric]
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        for pitch, (name, color) in PITCH_NAMES.items():
            rows = trend[trend["pitch_type"] == pitch].sort_values("game_year")
            fig.add_trace(go.Scatter(
                x=rows["game_year"].astype(str), y=rows[trend_metric], name=name, mode="lines+markers+text",
                line=dict(color=color, width=3), marker=dict(size=10), cliponaxis=False,
                text=[f"{v:{fmt}}{unit}" for v in rows[trend_metric]], textposition="top center",
                customdata=rows["n_pitches"],
                hovertemplate=name + " %{x}<br>" + label + " %{text}<br>n = %{customdata:,}구<extra></extra>",
            ))
        low, high = trend[trend_metric].min(), trend[trend_metric].max()
        fig.update_yaxes(
            title=label + (f" ({unit})" if unit else ""),
            range=[low - (high - low) * 0.15, high + (high - low) * 0.2],
        )
        fig.update_xaxes(type="category")
        show(fig, "rq3_trend", 360)
    with right:
        ch = trend[trend["pitch_type"] == "CH"].set_index("game_year")
        fs = trend[trend["pitch_type"] == "FS"].set_index("game_year")
        first, last = ch.loc[2024], ch.loc[2026]
        note(
            f"체인지업(CH, n = {ch['n_pitches'].sum():,})",
            f"평균 IVB {first['avg_ivb_in']:.2f} → {last['avg_ivb_in']:.2f} in, IVB 2 in 이하 비중 "
            f"{first['pct_low_ivb_le2']:.1f}% → {last['pct_low_ivb_le2']:.1f}%, 피 xwOBACON "
            f"{first['bip_xwobacon']:.3f} → {last['bip_xwobacon']:.3f}, 헛스윙률 "
            f"{first['whiff_pct']:.1f}% → {last['whiff_pct']:.1f}%.", "green",
        )
        note(
            f"스플리터(FS, n = {fs['n_pitches'].sum():,})",
            f"평균 IVB는 {fs.loc[2024, 'avg_ivb_in']:.2f} → {fs.loc[2025, 'avg_ivb_in']:.2f} → "
            f"{fs.loc[2026, 'avg_ivb_in']:.2f} in으로 체인지업처럼 일관되게 낮아지지 않았습니다. "
            "낙차 심화는 체인지업에서 나타난 추세입니다.", "slate",
        )
        st.caption("세로축은 0에서 시작하지 않습니다. IVB는 유도 수직 무브먼트로, 낮을수록 더 떨어집니다.")

    st.divider()
    st.subheader("투구 높이 × 어택 앵글 상성 (2026)")
    controls = st.columns(2)
    group = controls[0].radio(
        "구종 그룹", ad.PITCH_GROUPS, horizontal=True, key="rq3_group", format_func=GROUP_LABELS.get,
    )
    metric = controls[1].radio(
        "히트맵 지표", ad.HEATMAP_METRICS, horizontal=True, key="rq3_metric",
        format_func=lambda m: ad.METRICS[m].label,
    )
    show(heatmap_chart(matrix, group, metric), "rq3_heatmap", 400)
    st.caption(
        "위쪽 행이 높은 공입니다. 색 범위는 세 구종 그룹에 공통이라 그룹을 바꿔도 색을 그대로 비교할 수 있습니다. "
        f"n은 {'경쟁 스윙' if metric == 'whiff_pct' else '인플레이 타구'} 수이고, * 표시는 {SMALL_SAMPLE}개 미만의 작은 표본입니다. "
        "브레이킹·기타에는 일반 오프스피드도 포함됩니다."
    )

    ideal, uppercut = ad.ATTACK_ANGLE_ORDER[3], ad.ATTACK_ANGLE_ORDER[4]
    high_fb = ad.matrix_cell(matrix, "Fastball", ad.ZONE_ORDER[0], ideal)
    low_ch = ad.matrix_cell(matrix, "Low-IVB Changeup", ad.ZONE_ORDER[2], ideal)
    low_ch_up = ad.matrix_cell(matrix, "Low-IVB Changeup", ad.ZONE_ORDER[2], uppercut)
    high_ivb = planes.set_index(["pitch_family", "attack_angle_bin"]).loc[("High-IVB 4-Seam", ideal)]
    left, right = st.columns(2)
    with left:
        note(
            "높은 존 패스트볼은 상향 스윙이 유리",
            f"존 높이 0.67 초과 패스트볼은 14–20°에서 xwOBACON {high_fb['avg_xwobacon']:.3f}, 헛스윙 "
            f"{high_fb['whiff_pct']:.1f}%입니다. 별도 집계인 전 존 하이-IVB 포심(높이 구분 없음)은 같은 각도에서 "
            f"{high_ivb['avg_xwobacon']:.3f}, {high_ivb['whiff_pct']:.1f}%입니다.",
        )
    with right:
        note(
            "낮은 저-IVB 체인지업은 정반대",
            f"존 높이 0.33 미만에서 헛스윙은 14–20° {low_ch['whiff_pct']:.1f}%, 20° 초과 "
            f"{low_ch_up['whiff_pct']:.1f}%까지 오르고 20° 초과 xwOBACON은 {low_ch_up['avg_xwobacon']:.3f}에 그칩니다. "
            "두 공을 한 스윙 평면으로 함께 공략하기 어렵습니다.", "red",
        )

    st.subheader("5개 구종군별 어택 앵글 곡선 (2026 · 전 존)")
    curve_metric = st.radio(
        "곡선 지표", ["avg_xwobacon", "whiff_pct", "hard_hit_pct", "barrel_pct"], horizontal=True,
        key="rq3_curve_metric", format_func=lambda m: ad.METRICS[m].label,
    )
    fig = go.Figure()
    sample_column = "n_swings" if curve_metric == "whiff_pct" else "n_bip"
    for family, (name, color) in FAMILY_LABELS.items():
        rows = planes[planes["pitch_family"] == family].set_index("attack_angle_bin").loc[ad.ATTACK_ANGLE_ORDER]
        fig.add_trace(go.Scatter(
            x=[ANGLE_LABELS[a] for a in rows.index], y=rows[curve_metric], name=name, mode="lines+markers",
            line=dict(color=color, width=2.5), marker=dict(size=9), customdata=rows[sample_column],
            text=[ad.format_value(v, curve_metric) for v in rows[curve_metric]],
            hovertemplate="%{text} (n = %{customdata:,})<extra>" + name + "</extra>",
        ))
    fig.update_xaxes(title="타자 어택 앵글")
    fig.update_yaxes(title=ad.METRICS[curve_metric].label)
    show(fig, "rq3_curves", 430)


def effects_chart(effects: pd.DataFrame, metric: str) -> go.Figure:
    fig = go.Figure()
    for strength, (name, color) in RQ4_STRENGTH.items():
        rows = effects[effects["strength"] == strength]
        if rows.empty:
            continue
        fig.add_trace(go.Bar(
            x=rows["adj_beta_per_sd"], y=rows["mechanic_delta"].map(RQ4_MECHANICS), orientation="h",
            name=name, marker_color=color,
            error_x=dict(type="data", array=rows["ci_half"], color=SLATE, thickness=1.4, width=4),
            customdata=[[unit_diff(b, metric), p_text(p)] for b, p in zip(rows["adj_beta_per_sd"], rows["adj_p"])],
            hovertemplate="%{y} +1 SD<br>효과 %{customdata[0]}<br>p = %{customdata[1]}<extra></extra>",
        ))
    order = effects["mechanic_delta"].map(RQ4_MECHANICS).tolist()
    edge = (effects["adj_beta_per_sd"] + effects["ci_half"]).max()
    for row in effects.itertuples():
        fig.add_annotation(
            x=edge * 1.04, y=RQ4_MECHANICS[row.mechanic_delta], xanchor="left", showarrow=False,
            text=f"{unit_diff(row.adj_beta_per_sd, metric)} (p = {p_text(row.adj_p)})",
        )
    low = min(0, (effects["adj_beta_per_sd"] - effects["ci_half"]).min())
    fig.update_xaxes(title=f"메커닉 +1 SD 변화당 {ad.METRICS[metric].label} 변화 (95% CI)", range=[low * 1.1, edge * 1.5])
    fig.update_yaxes(categoryorder="array", categoryarray=order)
    return fig


def changers_chart(changers: pd.DataFrame, selected: int) -> go.Figure:
    limit = changers["delta_xwobacon"].abs().max()
    chosen = changers["batter_id"] == selected
    fig = go.Figure(go.Scatter(
        x=changers["delta_bat_speed"], y=changers["delta_attack_angle"], mode="markers+text", showlegend=False,
        text=changers["batter_name"].str.replace(r"^(\w)\S*", r"\1.", regex=True).map(html.escape),
        textposition="top center",
        textfont=dict(size=11), cliponaxis=False,
        marker=dict(
            size=[20 if c else 12 for c in chosen], color=changers["delta_xwobacon"], colorscale="RdBu_r",
            cmin=-limit, cmax=limit, line=dict(width=[3 if c else 0.8 for c in chosen], color=SLATE),
            colorbar=dict(title=dict(text="xwOBACON 변화", side="right"), thickness=12, tickformat="+.2f"),
        ),
        customdata=pd.DataFrame({
            "name": changers["batter_name"].map(html.escape), "xwobacon": changers["delta_xwobacon"],
            "whiff": changers["delta_whiff_pct"],
        }),
        hovertemplate="<b>%{customdata[0]}</b><br>배트 스피드 %{x:+.2f} mph<br>어택 앵글 %{y:+.1f}°<br>"
                      "xwOBACON %{customdata[1]:+.3f}<br>헛스윙률 %{customdata[2]:+.1f}%p<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(width=1, color=SLATE))
    fig.add_hline(y=0, line=dict(width=1, color=SLATE))
    for x, y, text, xanchor, yanchor in [
        (1, 1, "빠르게 · 올려치기", "right", "top"), (0, 1, "느리게 · 올려치기", "left", "top"),
        (1, 0, "빠르게 · 평평하게", "right", "bottom"), (0, 0, "느리게 · 평평하게", "left", "bottom"),
    ]:
        fig.add_annotation(
            xref="paper", yref="paper", x=x, y=y, text=text, showarrow=False,
            xanchor=xanchor, yanchor=yanchor, font=dict(color=SLATE, size=12),
        )
    fig.update_xaxes(title="배트 스피드 변화 (mph)", zeroline=False)
    fig.update_yaxes(title="어택 앵글 변화 (°)", zeroline=False)
    return fig


def render_changes(tables: dict[str, pd.DataFrame]) -> None:
    experiment, changers = tables["natural_experiment"], tables["swing_changers"]
    st.subheader("RQ4. 스윙을 바꾼 타자는 성적도 달라졌는가?")
    outcome = st.radio(
        "성적 지표", list(RQ4_OUTCOMES), horizontal=True, key="rq4_outcome",
        format_func=lambda o: ad.METRICS[RQ4_OUTCOMES[o]].label,
    )
    metric = RQ4_OUTCOMES[outcome]
    effects = ad.experiment_effects(experiment, outcome)
    show(effects_chart(effects, metric), "rq4_effects", 400)
    if metric == "whiff_pct":
        st.caption("헛스윙률은 오른쪽으로 갈수록 헛스윙이 늘어난 것이므로 타자에게 불리합니다.")
    by_key = experiment.set_index(["mechanic_delta", "outcome_delta"])
    speed_whiff = by_key.loc[("delta_bat_speed", "delta_whiff_pct")]
    angle_whiff = by_key.loc[("delta_attack_angle", "delta_whiff_pct")]
    note(
        "파워와 헛스윙의 맞교환",
        f"배트 스피드 +1 SD는 xwOBACON {by_key.loc[('delta_bat_speed', 'delta_xwobacon'), 'adj_beta_per_sd']:+.4f}, "
        f"Barrel% {by_key.loc[('delta_bat_speed', 'delta_barrel_pct'), 'adj_beta_per_sd']:+.2f}%p와 함께 나타났고 "
        f"헛스윙 증가는 비유의했습니다({speed_whiff['adj_beta_per_sd']:+.2f}%p, p = {speed_whiff['adj_p']:.4f}). "
        f"어택 앵글 +1 SD는 Barrel% {by_key.loc[('delta_attack_angle', 'delta_barrel_pct'), 'adj_beta_per_sd']:+.2f}%p 대신 "
        f"헛스윙이 {angle_whiff['adj_beta_per_sd']:+.2f}%p 늘었습니다.",
    )
    note(
        "해석 주의: 관측 데이터 분석이며 인과 실험이 아닙니다",
        f"연속 시즌 {experiment['n_pairs'].iloc[0]}쌍에서 기초 성적과 기초 메커닉을 통제한 연관성입니다. "
        f"OLS 회귀 {len(experiment)}개에 다중비교 보정을 하지 않았고, 두 구간에 모두 등장하는 타자 {REPEATED_BATTERS}명의 "
        "군집 표준오차도 적용하지 않았습니다. p = 0.01–0.05 경계값보다 p < 1e-8 수준의 신호에 무게를 두세요.", "amber",
    )

    st.divider()
    st.subheader(f"2025→2026 스윙 변화 상위 {len(changers)}명")
    ids = changers["batter_id"].tolist()
    chart_slot = st.container()
    selected = st.selectbox(
        "선수 비교", ids, index=ids.index(678246), key="changer_id", format_func=ad.batter_labels(changers).get,
    )
    with chart_slot:
        show(changers_chart(changers, selected), "rq4_changers", 560)
        st.caption("배트 스피드와 어택 앵글 변화폭(표준화 절댓값 합)으로 뽑았으며, 성적 변화는 선정 기준이 아닙니다.")
    row = changers.set_index("batter_id").loc[selected]
    comparisons = [
        ("배트 스피드", "bat_speed", "delta_bat_speed", ".1f", " mph", "normal"),
        ("어택 앵글", "attack_angle", "delta_attack_angle", ".1f", "°", "off"),
        ("컨택 깊이 (Y)", "intercept_y", "delta_intercept_y", ".1f", " in", "off"),
        ("xwOBACON", "xwobacon", "delta_xwobacon", ".3f", "", "normal"),
        ("헛스윙률", "whiff", "delta_whiff_pct", ".1f", "%", "inverse"),
    ]
    for column, (label, prefix, delta, fmt, unit, delta_color) in zip(st.columns(len(comparisons)), comparisons):
        delta_unit = "%p" if unit == "%" else unit
        column.metric(
            f"{label} 2026", f"{row[f'{prefix}_2026']:{fmt}}{unit}",
            delta=f"{row[delta]:+{fmt}}{delta_unit} (2025: {row[f'{prefix}_2025']:{fmt}})", delta_color=delta_color,
        )
    if selected in CASE_NOTES:
        note(row["batter_name"], CASE_NOTES[selected], "slate")

    table_columns = {
        "bat_speed_2025": ("배트 스피드 2025", "%.1f"), "bat_speed_2026": ("배트 스피드 2026", "%.1f"),
        "delta_bat_speed": ("변화 (mph)", "%+.2f"),
        "attack_angle_2025": ("어택 앵글 2025", "%.1f"), "attack_angle_2026": ("어택 앵글 2026", "%.1f"),
        "delta_attack_angle": ("변화 (°)", "%+.1f"),
        "delta_xwobacon": ("xwOBACON 변화", "%+.3f"), "delta_whiff_pct": ("헛스윙률 변화 (%p)", "%+.1f"),
    }
    st.dataframe(
        changers[["batter_name", "bat_side", *table_columns]], hide_index=True, width="stretch", key="changers_table",
        column_config={"batter_name": "선수", "bat_side": "타석", **number_columns(table_columns)},
    )


def render_footer() -> None:
    st.markdown(
        f"""
        <div class="app-footer">
        <b>데이터 기준</b><br>
        · <b>경쟁 스윙</b>: 번트를 뺀 뒤 타자-시즌별 배트 스피드 상위 90%와, 그 아래라도 배트 스피드 60 mph 이상이면서
        인플레이 타구속도 90 mph 이상인 스윙({COMPETITIVE_SWINGS:,}회, 전체의 {COMPETITIVE_SWINGS / TRACKED_SWINGS:.2%}).<br>
        · <b>인플레이 정의</b>: Hard-Hit%, Barrel%, xwOBACON은 인플레이 타구(hit_into_play)만 집계하고 파울은 제외합니다.<br>
        · <b>시간 누수 차단</b>: 예측 모델의 학습과 정규화는 2024→2025 쌍에서만 하고 2025→2026은 평가에만 썼습니다.<br>
        · <b>ABS 챌린지 제외</b>: 원본에 타석 종료 투구의 설명만 남아 카운트 중간 요청이 대거 누락되는 표본 편향 때문입니다.<br>
        · 출처: MLB Statcast / Baseball Savant. 이 앱은 저장소의 집계 결과 CSV만 사용합니다.
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    tables = load_tables()
    render_header(tables)
    renderers = {
        "2026 타자 스윙 탐색기": render_explorer,
        "스킬 재현성 & 2026 블라인드 예측": render_skill,
        "투구 평면 상성 & 체인지업 추이": render_planes,
        "스윙 변화 자연실험 & 선수 사례": render_changes,
    }
    for tab, render in zip(st.tabs(list(renderers)), renderers.values()):
        with tab:
            render(tables)
    render_footer()


main()
