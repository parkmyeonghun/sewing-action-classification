"""손 관절 좌표 → 프레임별 40차원 손 형태 피처.

정규화: 손목을 원점으로 옮기고, 손목–중지 MCP 거리(손바닥 길이)로 나눠 카메라 거리·각도 차이를 줄인다.
손 하나당 20차원 × 양손 = 40차원
  - 손끝–손목 거리 5
  - 손가락 굽힘 각도(MCP–PIP–DIP) 5
  - 인접 손끝 간 벌어짐 4
  - 손목 위치(어깨 중점 기준, 어깨 폭 정규화) 2
  - 손목 속도 2
  - 손바닥 방향(손목→중지 MCP 단위벡터) 2
"""
import numpy as np
import pandas as pd

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


def _xy(df, kp):
    return df[[f"{kp}_x", f"{kp}_y"]].to_numpy(float)


def _angle(a, b, c):
    ba, bc = a - b, c - b
    cos = (ba * bc).sum(1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def hand_block(wide: pd.DataFrame, side: str) -> pd.DataFrame:
    wrist = _xy(wide, f"{side}_hand_wrist")
    mcp = _xy(wide, f"{side}_middle_1")
    palm = np.linalg.norm(mcp - wrist, axis=1, keepdims=True) + 1e-9
    sh_l, sh_r = _xy(wide, "left_shoulder"), _xy(wide, "right_shoulder")
    sh_mid = (sh_l + sh_r) / 2
    sh_w = np.linalg.norm(sh_l - sh_r, axis=1, keepdims=True) + 1e-9

    f = {}
    tips = []
    for name in FINGERS:
        tip = (_xy(wide, f"{side}_{name}_4_tip") - wrist) / palm
        tips.append(tip)
        f[f"{side}_{name}_tip_dist"] = np.linalg.norm(tip, axis=1)
        f[f"{side}_{name}_bend"] = _angle(_xy(wide, f"{side}_{name}_1"), _xy(wide, f"{side}_{name}_2"),
                                          _xy(wide, f"{side}_{name}_3"))
    for i in range(4):
        f[f"{side}_spread_{FINGERS[i]}_{FINGERS[i + 1]}"] = np.linalg.norm(tips[i] - tips[i + 1], axis=1)
    pos = (wrist - sh_mid) / sh_w
    f[f"{side}_wrist_x"], f[f"{side}_wrist_y"] = pos[:, 0], pos[:, 1]
    vel = np.vstack([np.zeros((1, 2)), np.diff(pos, axis=0)])
    f[f"{side}_wrist_vx"], f[f"{side}_wrist_vy"] = vel[:, 0], vel[:, 1]
    direction = (mcp - wrist) / palm
    f[f"{side}_palm_dx"], f[f"{side}_palm_dy"] = direction[:, 0], direction[:, 1]
    return pd.DataFrame(f, index=wide.index)


def build_hand_features(wide: pd.DataFrame) -> pd.DataFrame:
    """wide-format 관절 좌표(컬럼 `<관절>_x`, `<관절>_y`) → 40차원 피처. 결측은 앞뒤 보간."""
    feats = pd.concat([hand_block(wide, "left"), hand_block(wide, "right")], axis=1)
    return feats.interpolate(limit_direction="both").fillna(0.0)
