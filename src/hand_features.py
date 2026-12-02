"""손 관절 좌표 → 프레임별 40차원 손 형태 피처.

SSIM으로 프레임을 축약했기 때문에 운동량(속도) 피처 대신 공간적 손 형태 피처만 사용한다.
거리 피처는 모두 손목–중지 MCP 거리(손바닥 길이)로 나눠 카메라 거리·작업자 체형 차이를 상쇄한다.

| 피처 종류        | 개수 | 내용 |
|------------------|-----:|------|
| 관절 간 거리      | 14 | 손목–어깨(같은 쪽·반대쪽), 아래팔, 손목–어깨 중점, 엄지–검지 끝(손당 5 × 2) + 양손 간 거리 4 |
| 관절 각도        | 12 | 팔꿈치 굽힘 2 + 손가락 굽힘(MCP–PIP–DIP) 10 |
| 손 펼침 지수      |  2 | 손가락 끝 x좌표 범위 |
| 손바닥 크기       |  2 | 손목–중지 MCP 거리(어깨 폭 대비) |
| 손가락 뻗음 거리   | 10 | 각 손가락 끝–손목 거리 |
"""
import numpy as np
import pandas as pd

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
SIDES = ("left", "right")
EPS = 1e-9


def _xy(df, kp):
    return df[[f"{kp}_x", f"{kp}_y"]].to_numpy(float)


def _dist(a, b):
    return np.linalg.norm(a - b, axis=1)


def _angle(a, b, c):
    ba, bc = a - b, c - b
    cos = (ba * bc).sum(1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + EPS)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def palm_length(wide: pd.DataFrame, side: str) -> np.ndarray:
    """정규화 기준: 손목–중지 MCP 거리."""
    return _dist(_xy(wide, f"{side}_middle_1"), _xy(wide, f"{side}_hand_wrist")) + EPS


def build_hand_features(wide: pd.DataFrame) -> pd.DataFrame:
    """wide-format 관절 좌표(컬럼 `<관절>_x`, `<관절>_y`) → 40차원 피처. 결측은 앞뒤 보간."""
    sh = {s: _xy(wide, f"{s}_shoulder") for s in SIDES}
    sh_mid = (sh["left"] + sh["right"]) / 2
    sh_w = _dist(sh["left"], sh["right"]) + EPS
    palm = {s: palm_length(wide, s) for s in SIDES}
    wrist = {s: _xy(wide, f"{s}_hand_wrist") for s in SIDES}
    tip = {s: {f: _xy(wide, f"{s}_{f}_4_tip") for f in FINGERS} for s in SIDES}

    dist, angle, spread, palm_size, ext = {}, {}, {}, {}, {}
    for s in SIDES:
        o = "right" if s == "left" else "left"
        p, w = palm[s], wrist[s]
        elbow = _xy(wide, f"{s}_elbow")

        # 관절 간 거리 (손당 5)
        dist[f"{s}_wrist_shoulder"] = _dist(w, sh[s]) / p
        dist[f"{s}_wrist_opp_shoulder"] = _dist(w, sh[o]) / p
        dist[f"{s}_forearm"] = _dist(w, elbow) / p
        dist[f"{s}_wrist_shoulder_mid"] = _dist(w, sh_mid) / p
        dist[f"{s}_thumb_index_tip"] = _dist(tip[s]["thumb"], tip[s]["index"]) / p

        # 관절 각도: 팔꿈치 1 + 손가락 5
        angle[f"{s}_elbow_bend"] = _angle(sh[s], elbow, w)
        for f in FINGERS:
            angle[f"{s}_{f}_bend"] = _angle(_xy(wide, f"{s}_{f}_1"), _xy(wide, f"{s}_{f}_2"),
                                            _xy(wide, f"{s}_{f}_3"))

        # 손 펼침 지수: 손가락 끝 x좌표 범위
        xs = np.stack([tip[s][f][:, 0] for f in FINGERS], axis=1)
        spread[f"{s}_spread"] = (xs.max(1) - xs.min(1)) / p

        # 손바닥 크기 (자기 자신으로 나누면 상수가 되므로 어깨 폭 대비)
        palm_size[f"{s}_palm_size"] = p / sh_w

        # 손가락 뻗음 거리
        for f in FINGERS:
            ext[f"{s}_{f}_extension"] = _dist(tip[s][f], w) / p

    # 양손 간 거리 4 (두 손바닥 길이의 평균으로 정규화)
    p2 = (palm["left"] + palm["right"]) / 2
    dist["hands_wrist"] = _dist(wrist["left"], wrist["right"]) / p2
    dist["hands_middle_mcp"] = _dist(_xy(wide, "left_middle_1"), _xy(wide, "right_middle_1")) / p2
    dist["hands_thumb_tip"] = _dist(tip["left"]["thumb"], tip["right"]["thumb"]) / p2
    dist["hands_index_tip"] = _dist(tip["left"]["index"], tip["right"]["index"]) / p2

    feats = pd.DataFrame({**dist, **angle, **spread, **palm_size, **ext}, index=wide.index)
    return feats.interpolate(limit_direction="both").fillna(0.0)
