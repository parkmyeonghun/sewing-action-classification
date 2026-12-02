"""관절 검출률 개선을 위한 선명화 필터 4종과 비교 실험.

필터: 언샤프 마스크, 바이레터럴+샤프닝, 커널 합성곱, 색공간 분리(LAB L채널) 샤프닝
지표:
  - 검출률: 손 관절 신뢰도가 임곗값 이상인 비율
  - 떨림(jitter): 연속 프레임 간 관절 좌표 이동량의 중앙값 (낮을수록 안정)
  - 정답 오차: 수작업 라벨이 있는 프레임에서 예측 좌표와의 평균 거리
포즈 추정기는 `estimator(frame) -> (keypoints[K,2], scores[K])` 형태의 함수로 주입한다 (예: DWPose).
"""
from typing import Callable, Dict, Optional

import cv2
import numpy as np
import pandas as pd

SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)


def unsharp_mask(img, sigma=1.5, amount=1.0):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def bilateral_sharpen(img, d=9, sigma_color=75, sigma_space=75):
    smooth = cv2.bilateralFilter(img, d, sigma_color, sigma_space)
    return cv2.filter2D(smooth, -1, SHARPEN_KERNEL)


def kernel_sharpen(img):
    return cv2.filter2D(img, -1, SHARPEN_KERNEL)


def lab_sharpen(img, sigma=1.5, amount=1.0):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = unsharp_mask(l, sigma, amount)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


FILTERS: Dict[str, Callable] = {
    "original": lambda img: img,
    "unsharp_mask": unsharp_mask,
    "bilateral_sharpen": bilateral_sharpen,
    "kernel_sharpen": kernel_sharpen,
    "lab_sharpen": lab_sharpen,
}


def evaluate_filters(frames, estimator, conf_thresh=0.3, labels: Optional[Dict[int, np.ndarray]] = None):
    """필터별로 검출률·떨림·정답 오차를 계산한다.

    labels: {프레임 번호: 정답 관절 좌표 [K,2]} (NaN은 라벨 없음)
    """
    rows = []
    for name, fn in FILTERS.items():
        kps, scores = [], []
        for frame in frames:
            k, s = estimator(fn(frame))
            kps.append(np.asarray(k, float)); scores.append(np.asarray(s, float))
        kps, scores = np.stack(kps), np.stack(scores)
        valid = scores >= conf_thresh
        pts = np.where(valid[..., None], kps, np.nan)
        step = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
        row = {"filter": name,
               "detection_rate": float(valid.mean()),
               "jitter_median_px": float(np.nanmedian(step)) if np.isfinite(step).any() else np.nan}
        if labels:
            err = [np.nanmean(np.linalg.norm(pts[i] - gt, axis=-1)) for i, gt in labels.items()]
            row["label_error_px"] = float(np.nanmean(err))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("detection_rate", ascending=False).reset_index(drop=True)
