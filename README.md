**언어:** **한국어** | [English](README_EN.md) · **라이브 웹 앱:** [Streamlit 배트 트래킹 탐색기 열기](https://mlb-bat-tracking-analytics-hdduowmtinqg2vqjri7gj2.streamlit.app/)

# ⚾ MLB Bat Tracking & Pitch-Plane Analytics (2024–2026)

> 2024–2026 MLB Statcast 정규시즌 **978,970 스윙(903명; Baseball Savant 기준 경쟁 스윙 879,605회 · 902명)** 과 **체인지업·스플리터 291,324구**를 바탕으로, 2025년 신규 공개된 배트 트래킹 지표(`attack_angle`, `swing_path_tilt`, `attack_direction`, `intercept_x/y`)의 **재현성 · 블라인드 예측력 · 투구 평면 상성 · 스윙 변화 자연실험**을 시간 순서 검증으로 평가한 연구 프로젝트입니다.
> *(데이터 구간: 2024-04-01~09-30 · 2025-03-27~09-28 · 2026-03-25~09-27, 3월 조기 개막전 제외. 2026 ABS 챌린지는 원본 텍스트에 타석 종료 투구만 남아 카운트 중간 요청이 대거 누락되는 표본 편향이 확인되어 의도적으로 제외했습니다.)*

## 핵심 결과 한눈에 보기

| 연구 질문 | 핵심 검증 결과 (2024–2026 실측 · 2026 블라인드 평가) | 판정 |
| --- | --- | --- |
| **RQ1. 2025 신규 스윙 기하 지표는 타자 고유 스킬인가?** | `2025→2026`(`n = 293`): **스윙 길이 `r = 0.944` · 배트 스피드 `0.930` · 스윙 궤적 기울기 `0.929` · 컨택 X `0.914` · 컨택 Y `0.874` · 어택 앵글 `0.867` · 타격 방향 `0.854`**. `ideal_attack_angle_pct`(`0.816`, `Hard-Hit% 0.818`과 동급)를 제외한 5개 연속 스윙 기하 지표가 모든 타구 결과(`Hard-Hit% 0.818`, `Barrel% 0.781`, `xwOBACON 0.754`)보다 안정적 | **강한 고유 스킬 확인** |
| **RQ2. 2025 신규 지표가 2026 블라인드 성적 예측을 개선하는가?** | `2024→2025` 학습(`n = 298`) → `2025→2026` 블라인드(`n = 293`), `M2(+배트 스피드)` 대비 `M3(+2025 스윙 기하)` 단측 부트스트랩: **`Barrel%` RMSE `2.89 → 2.82%p` (`p = 0.029`, Holm `0.116` 비유의)**, **`xwOBACON` `0.0359 → 0.0351` (`p = 0.064`, Holm `0.192`)**. **`Hard-Hit%`는 악화(`5.65 → 5.74%p`, `p = 0.983`)**, **`Whiff%`는 단순 직전 연도 모델(`M0 3.25%p`)이 전체 최고** | **`Barrel%` 단측 채택(Holm 보정 후 비유의) / `xwOBACON` 경계 / `Hard-Hit%` 기각 / `Whiff%` 미채택** |
| **RQ3. 낙차형 체인지업 급증과 투구-스윙 평면 상성은?** | 2024→2026 체인지업(`CH`, `n = 223,730`) 평균 `IVB` **`5.25 → 4.15 in`**, `IVB ≤ 2 in` 비중 **`24.5% → 33.4%`**, 피 `xwOBACON` **`.346 → .334`**. 2026년 **높은 존 패스트볼(`High > 0.67`)** 은 `14–20°`에서 `.390 xwOBACON`·`18.5%` 헛스윙(전 존 하이-IVB 포심은 `.411`·`17.8%`)으로 상향 스윙이 강하지만, **낮은 존 로우-IVB 체인지업(`Low < 0.33`)** 은 `14–20°` 헛스윙 `37.3%`, `>20°` 헛스윙 **`65.0%`**·`.281 xwOBACON`으로 정반대 상성 | **높은 패스트볼 + 낮은 로우-IVB 체인지업 평면 상충 실증** |
| **RQ4. 실제 스윙을 바꾼 타자는 성적이 달라졌는가?** | 연속 시즌 591쌍(기초 성적·기초 메커닉 평균회귀 통제): `+1 SD` **배트 스피드 증가**는 `xwOBACON +0.0122`(`p = 3.8e-17`), `Barrel% +1.07%p`(`p = 1.0e-20`), `Hard-Hit% +1.74%p` 상승에 헛스윙 페널티는 비유의(`+0.26%p`, `p = 0.0503`). 반면 `+1 SD` **어택 앵글 증가**는 `Barrel% +1.03%p` 대가로 **헛스윙 `+1.51%p`(`p = 1.4e-30`)** 급증, **스윙 길이 연장**은 소폭 장타(`xwOBACON +0.0041`, `p = 0.009`) 대가로 헛스윙 `+0.86%p`(`p = 1.6e-10`) 증가 | **파워-헛스윙 트레이드오프 규명** |

자세한 통계 해석과 2025→2026 실제 스윙 조정 선수 사례(Miguel Vargas · Cam Smith · Alec Burleson · Daulton Varsho)는 [상세 연구 리포트](docs/FINDINGS_REPORT.md)에 정리했습니다.

---

## 주요 시각화 결과

### 1. 연도 간 스킬 재현성 순위 (`RQ1`)
![Year-over-year repeatability ranking](figures/fig1_repeatability_ranking.png)

### 2. 2026 블라인드 외표본 예측 오차 비교 (`RQ2`)
![2026 blind holdout forecast comparison](figures/fig2_oos_forecast_comparison.png)

### 3. 투구 높이 × 어택 앵글 평면 상성 & 체인지업 낙차 급증 (`RQ3`)
![Pitch-swing plane matching and changeup IVB trend](figures/fig3_plane_matching_changeup.png)

### 4. 타자 내 스윙 변화 자연실험 — 평균회귀 통제 부분 효과 (`RQ4`)
![Within-batter natural experiment](figures/fig4_natural_experiment.png)

---

## 방법론 원칙

- **경쟁 스윙 필터 (Baseball Savant 기준 구현)**: 번트(`foul_bunt`, `missed_bunt`, `bunt_foul_tip`, `swinging_pitchout`)를 제외한 뒤, 타자-시즌별 배트 스피드 **상위 90% 스윙**과 그 아래에 있더라도 **배트 스피드 `≥ 60 mph`이면서 인플레이 타구속도 `≥ 90 mph`** 를 기록한 스윙(`879,605회`, 전체의 `89.85%`)을 경쟁 스윙으로 집계했습니다.
- **인플레이 타구질 엄격 분리**: `hard_hit_pct`, `barrel_pct`(Statcast 공식 `launch_speed_angle = 6`), `avg_xwobacon`은 모두 `description = 'hit_into_play'`만 분모·분자에 사용해 파울 타구 오염을 원천 차단했습니다.
- **시간 누수 차단 및 다중비교 투명 공개**: `RQ2`의 `StandardScaler`와 `RidgeCV`는 오직 `2024→2025` 쌍(`n = 298`)에서만 학습하고 `2025→2026` 쌍(`n = 293`)을 블라인드 평가했습니다. `RQ2`의 `bootstrap_p_vs_m2`는 **단측 개선 검정**(`P(RMSE_M3 >= RMSE_M2)`)이며, 4개 타깃에 대한 **Holm 보정 `bootstrap_p_holm`** 을 함께 저장했습니다(`Barrel%` 단측 `p = 0.029`, Holm 보정 후 `0.116`으로 다중비교 기준 비유의).
- **RQ4 한계 명시**: `RQ4`는 관측 데이터 내 타자 변화 분석으로 무작위 인과 실험이 아니며, 24개 회귀에 다중비교 보정이나 두 연속 구간에 모두 등장하는 타자(232명)의 군집 표준오차를 별도 적용하지 않았습니다.

---

## 빠른 실행 (Quick Start)

저장소에 포함된 **실제 3시즌 경량 샘플**(`data/sample_swings.csv` 29,400스윙 · `data/sample_changeups.csv` 10,500구 · `data/batter_lookup.csv` 903명)과 사전 집계 결과표(`results/`)만으로 대용량 원본 CSV 없이 스트림릿 웹 앱, 전체 파이프라인, 자동 테스트를 즉시 실행할 수 있습니다.

```bash
pip install -r requirements.txt

# 1) 인터랙티브 스트림릿 웹 앱 실행 (2026 타자 402명 탐색 · RQ1~RQ4 탐색기)
streamlit run app.py

# 2) 스트림릿 자동 화면 테스트 실행
python tests/test_app.py

# 3) 경량 샘플로 전처리·검증·자동 테스트(61개 항목) 실행
python src/01_prepare_data.py --mode sample
python src/02_validate_bat_tracking.py --mode sample
python tests/test_bat_tracking.py --mode sample

# 4) 원본 3시즌 Statcast CSV(212만 구) 보유 시 전체 파이프라인·차트·69개 전체 테스트 실행
python src/01_prepare_data.py --mode full --raw-dir /path/to/statcast_csvs
python src/02_validate_bat_tracking.py --mode full
python src/03_make_figures.py --results-dir results --figures-dir figures
python tests/test_bat_tracking.py --mode full --check-figures
```

## 프로젝트 구조

- `app.py` — 4개 탭(2026 타자 스윙 탐색기 · RQ1/RQ2 재현성과 블라인드 예측 · RQ3 투구 평면 상성 · RQ4 스윙 변화 자연실험) 스트림릿 웹 앱
- `src/app_data.py` — 스트림릿 웹 앱용 데이터 로더, 2026 리그 백분위 계산, 악센트 무시 검색 및 스트라이크존 히트맵 피벗 모듈
- `src/01_prepare_data.py` — DuckDB 기반 3시즌 스윙·체인지업 정제, Baseball Savant 상위 90% 경쟁 스윙 필터, 타자-시즌 집계 및 경량 샘플 추출
- `src/02_validate_bat_tracking.py` — RQ1(재현성) · RQ2(시간 순서 블라인드 RidgeCV + 단측 부트스트랩 + Holm 보정) · RQ3(체인지업 추이 및 평면 상성) · RQ4(평균회귀 통제 자연실험) 및 3시즌 규정 타자 표 생성
- `src/03_make_figures.py` — 검증 차트 4종(`figures/fig1~fig4.png`) 자동 생성
- `tests/test_bat_tracking.py` — 데이터 무결성, Savant 경쟁 스윙 불변식, 번트/파울 배제, 물리 범위, 결과 스키마, 차트 유효성 자동 검증(전체 69항목 · 샘플 61항목)
- `tests/test_app.py` — 웹 앱 데이터 헬퍼 단위 테스트 및 Streamlit `AppTest` 4개 탭 자동 화면·경고 검증
- `results/` — RQ1~RQ4 전체 검증표, 2026 규정 타자 402명 리더보드(`batter_leaderboard_2026.csv`), 2024–2026 규정 타자 3시즌 추이(`batter_seasons_qualified.csv`, 1,193행)
- `docs/FINDINGS_REPORT.md` — 통계 해석, 2026 스윙 변화 선수 사례, 현장 적용과 한계 보고서

