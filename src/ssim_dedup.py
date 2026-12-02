"""SSIM 기반 중복 프레임 제거.

연속 프레임의 구조적 유사도(SSIM)가 임곗값 이상이면 변화가 없는 프레임으로 보고 건너뛴다.
작업 영상은 같은 자세가 길게 유지되는 구간이 많아, 관절 추정 전에 프레임 수를 크게 줄일 수 있다.
"""
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from skimage.metrics import structural_similarity


@dataclass
class DedupResult:
    kept_indices: List[int]
    total_frames: int

    @property
    def reduction(self) -> float:
        return 1 - len(self.kept_indices) / max(self.total_frames, 1)


def _prep(frame: np.ndarray, size: int) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def select_frames(frames, threshold: float = 0.95, size: int = 128) -> DedupResult:
    """마지막으로 남긴 프레임과의 SSIM이 threshold 미만일 때만 새 프레임을 남긴다."""
    kept, ref, total = [], None, 0
    for idx, frame in enumerate(frames):
        total += 1
        cur = _prep(frame, size)
        if ref is None or structural_similarity(ref, cur, data_range=255) < threshold:
            kept.append(idx)
            ref = cur
    return DedupResult(kept, total)


def iter_video(path: str):
    cap = cv2.VideoCapture(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def dedup_video(path: str, threshold: float = 0.95, size: int = 128) -> DedupResult:
    return select_frames(iter_video(path), threshold, size)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--threshold", type=float, default=0.95)
    a = ap.parse_args()
    r = dedup_video(a.video, a.threshold)
    print(f"{r.total_frames} → {len(r.kept_indices)} frames ({r.reduction:.1%} 감축)")
