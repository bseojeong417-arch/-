from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import streamlit as st

st.set_page_config(page_title="안전거리 내비게이션 시뮬레이터", layout="wide")


def configure_korean_font():
    nanum_dir = Path("/usr/share/fonts/truetype/nanum")
    if nanum_dir.is_dir():
        for font_path in nanum_dir.glob("NanumGothic*.ttf"):
            fm.fontManager.addfont(str(font_path))

    candidates = [
        "NanumGothic",
        "NanumBarunGothic",
        "Malgun Gothic",
        "AppleGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "UnDotum",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    selected_font = None
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            selected_font = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    if selected_font is None:
        st.warning("한글 폰트를 찾지 못했습니다. 배포 로그에서 fonts-nanum 설치 여부를 확인해 주세요.")


configure_korean_font()

ROAD_DECEL = {
    "마른 노면": 7.0,
    "젖은 노면": 4.2,
}

SCENARIOS = {
    "직접 조건 설정": None,
    "시나리오 1: 도심 정체 진입": [
        ("1구간: 도심 순항", 50, "마른 노면", 45, False),
        ("2구간: 전방 신호 급감속", 40, "마른 노면", 24, True),
        ("3구간: 정체 구간 서행", 25, "마른 노면", 16, True),
    ],
    "시나리오 2: 고속도로 빗길 급감속": [
        ("1구간: 고속도로 주행", 100, "마른 노면", 95, False),
        ("2구간: 빗길 구간 진입", 100, "젖은 노면", 90, False),
        ("3구간: 전방 급정거 발생", 90, "젖은 노면", 65, True),
    ],
    "시나리오 3: 120km/h 주행 중 위험": [
        ("1구간: 고속 주행", 120, "마른 노면", 110, False),
        ("2구간: 전방 급감속 감지", 120, "마른 노면", 75, True),
        ("3구간: 젖은 노면 합류부", 110, "젖은 노면", 80, True),
    ],
}


def compute_physics(speed_kmh: float, reaction_sec: float, road_state: str):
    v0 = speed_kmh / 3.6
    a = ROAD_DECEL[road_state]
    d_react = v0 * reaction_sec
    d_brake = (v0 ** 2) / (2.0 * a)
    d_stop = d_react + d_brake
    return v0, a, d_react, d_brake, d_stop


def build_series(
    speed_kmh: float,
    reaction_sec: float,
    road_state: str,
    init_gap_m: float,
    lead_braking: bool,
    n_points: int = 200,
):
    v0, a, _, _, d_stop = compute_physics(speed_kmh, reaction_sec, road_state)
    t_brake = v0 / a
    total_t = max(1.0 + reaction_sec + t_brake + 0.5, 3.5)
    t = np.linspace(0.0, total_t, n_points)
    dt = t[1] - t[0]

    if lead_braking:
        lead_v = np.where(t < 1.0, v0, np.maximum(0.0, v0 - a * (t - 1.0)))
    else:
        lead_v = np.full_like(t, v0)

    ego_start = 1.0 + reaction_sec
    if lead_braking:
        ego_v = np.where(t < ego_start, v0, np.maximum(0.0, v0 - a * (t - ego_start)))
    else:
        ego_v = np.full_like(t, v0)

    lead_x = init_gap_m + np.concatenate([[0.0], np.cumsum(0.5 * (lead_v[:-1] + lead_v[1:]) * dt)])
    ego_x = np.concatenate([[0.0], np.cumsum(0.5 * (ego_v[:-1] + ego_v[1:]) * dt)])
    gap_series = (lead_x - ego_x) - 4.5

    return {
        "t": t,
        "lead_v": lead_v,
        "ego_v": ego_v,
        "gap_series": gap_series,
        "min_gap": float(np.min(gap_series)),
        "d_stop": d_stop,
    }


st.title("안전거리 내비게이션 탐구 시뮬레이터")
st.caption("주행 속도·반응 시간·노면 상태에 따른 정지거리 및 가상 내비게이션 안전거리 분석")

left_col, right_col = st.columns([1.55, 1.0])

with right_col:
    st.subheader("주행 조건 및 내비 설정")
    mode = st.selectbox("주행 모드 / 시나리오", list(SCENARIOS.keys()), index=2)

    if SCENARIOS[mode] is None:
        seg_label = "직접 설정 조건"
        speed_kmh = st.slider("주행 속도 (km/h)", 20, 140, 80, step=5)
        road_state = st.radio("도로 상태", ["마른 노면", "젖은 노면"], horizontal=True)
        init_gap_m = st.slider("초기 차간거리 (m)", 15, 120, 60, step=5)
        lead_braking = st.checkbox("전방 급감속 상황 포함", value=True)
    else:
        steps = SCENARIOS[mode]
        step_idx = st.slider("구간 선택", 0, len(steps) - 1, min(2, len(steps) - 1))
        seg_label, speed_kmh, road_state, init_gap_m, lead_braking = steps[step_idx]
        st.info(f"**{seg_label}** | 속도: {speed_kmh} km/h | 노면: {road_state} | 초기 간격: {init_gap_m} m")

    base_reaction = st.slider("기본 운전자 반응 시간 (초)", 0.5, 2.5, 1.5, step=0.1)
    nav_alert = st.checkbox("내비게이션 사전경고 적용 (반응시간 -0.5초)", value=True)
    eff_reaction = max(0.3, base_reaction - (0.5 if nav_alert else 0.0))

    v0, a, d_react, d_brake, d_stop = compute_physics(speed_kmh, eff_reaction, road_state)
    _, _, _, _, base_stop = compute_physics(speed_kmh, base_reaction, road_state)

    st.divider()
    st.subheader("가상 내비게이션 안전거리 판정")
    m1, m2 = st.columns(2)
    m1.metric("권장 안전거리", f"{d_stop:.1f} m", delta=f"{d_stop - base_stop:.1f} m" if nav_alert else None)
    m2.metric("초기 차간거리", f"{init_gap_m:.1f} m")

    st.write(f"- 초속 환산: **{v0:.2f} m/s** | 감속도: **{a:.1f} m/s²**")
    st.write(f"- 반응거리: **{d_react:.1f} m** + 제동거리: **{d_brake:.1f} m**")

    if init_gap_m < d_stop * 0.75:
        st.error("경고: 현재 차간거리가 매우 짧습니다. 감속 및 안전거리 확보가 필요합니다.")
    elif init_gap_m < d_stop:
        st.warning("주의: 권장 안전거리보다 현재 차간거리가 짧습니다.")
    else:
        st.success("안전: 권장 안전거리가 확보되었습니다.")

series_eff = build_series(speed_kmh, eff_reaction, road_state, init_gap_m, lead_braking)
series_base = build_series(speed_kmh, base_reaction, road_state, init_gap_m, lead_braking)

with left_col:
    st.subheader("미적분1 탐구 그래프")

    fig_v, ax_v = plt.subplots(figsize=(8.0, 3.3))
    ax_v.plot(series_eff["t"], series_eff["ego_v"], label="내 차 속도 v(t) (사전경고 적용)")
    ax_v.plot(series_eff["t"], series_eff["lead_v"], linestyle="--", label="앞 차 속도 v(t)")
    ax_v.fill_between(series_eff["t"], series_eff["ego_v"], alpha=0.2, label="적분 넓이 = 이동거리")
    ax_v.set_title(f"{seg_label} - 시간에 따른 속도 변화")
    ax_v.set_xlabel("시간 (초)")
    ax_v.set_ylabel("속도 (m/s)")
    ax_v.legend(fontsize=8)
    ax_v.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_v, clear_figure=True)
    plt.close(fig_v)

    g1, g2 = st.columns(2)

    with g1:
        fig_g, ax_g = plt.subplots(figsize=(5.5, 3.2))
        ax_g.plot(series_base["t"], series_base["gap_series"], linestyle="--", label="사전경고 미적용")
        ax_g.plot(series_eff["t"], series_eff["gap_series"], label="사전경고 적용")
        ax_g.axhline(0.0, color="tab:red", linestyle=":", label="0m 기준선")
        ax_g.set_title("시간에 따른 예상 차간거리 변화")
        ax_g.set_xlabel("시간 (초)")
        ax_g.set_ylabel("차간거리 (m)")
        ax_g.legend(fontsize=8)
        ax_g.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_g, clear_figure=True)
        plt.close(fig_g)

    with g2:
        fig_s, ax_s = plt.subplots(figsize=(5.5, 3.2))
        grid_kmh = np.linspace(20, 140, 100)
        grid_v = grid_kmh / 3.6
        curve_base = grid_v * base_reaction + (grid_v ** 2) / (2.0 * a)
        curve_eff = grid_v * eff_reaction + (grid_v ** 2) / (2.0 * a)
        ax_s.plot(grid_kmh, curve_base, linestyle="--", label=f"기본 반응 ({base_reaction:.1f}초)")
        ax_s.plot(grid_kmh, curve_eff, label=f"적용 반응 ({eff_reaction:.1f}초)")
        ax_s.scatter([speed_kmh], [d_stop], zorder=5, label="현재 선택 조건")
        ax_s.set_title("속도에 따른 예상 정지거리 곡선")
        ax_s.set_xlabel("주행 속도 (km/h)")
        ax_s.set_ylabel("정지거리 (m)")
        ax_s.legend(fontsize=8)
        ax_s.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_s, clear_figure=True)
        plt.close(fig_s)
