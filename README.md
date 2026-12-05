# 봉제 작업 영상 분류

![tests](https://github.com/parkmyeonghun/sewing-action-classification/actions/workflows/tests.yml/badge.svg)

| 구분 | 내용 |
|---|---|
| 논문 | *Sewing Action Classification Using SSIM-Based Preprocessing and Landmark Time-Series Data* |
| 형태 | 건국대학교 산업공학과 졸업논문 · 4인 공동저자 |
| 역할 | 영상 전처리 실험 설계(선명화 필터 4종), 모델 비교 실험 |

> 논문 작업에 쓴 코드를 공개용으로 모듈화·정리해 2026.12에 올렸습니다.

가방 제조사 3개 공장의 봉제 작업 영상(3클래스: Assembly / Binding / Computer(컴퓨터 장식 봉제), 180개)을 자동으로 분류하는 파이프라인입니다.
작업과 무관한 동작, 영상마다 다른 촬영 각도, 작업자별 습관 차이, 잦은 손 가림이 함께 있는 실제 현장 데이터를 다뤘습니다.

## 결과

| 지표 | 값 |
|---|---|
| 분류 정확도 | **99.4%** (BiLSTM, 5-Fold) |
| SSIM 중복 프레임 감축 | 평균 **81%**, 처리 속도 약 **5배** |
| 엣지 추론 | 라즈베리파이 4에서 영상당 **1초 미만** |

## 파이프라인

```
영상 → SSIM 중복 프레임 제거 → DWPose 관절 좌표 추출 → 좌표 정규화 · 40차원 손 형태 피처 → BiLSTM
```

- 인접 프레임 SSIM이 0.9 이상이면 중복으로 보고 제거 (논문 기준값)
- 파일(영상) 단위로 Train/Test를 분리해 같은 영상의 프레임이 학습·평가에 섞이지 않도록 설계
- 피처 선택(VarianceThreshold)과 딥러닝 윈도우 생성도 학습 데이터 안에서만 수행해 정보 누수 차단

## 전처리 실험 (담당)

관절 검출률을 높이기 위해 선명화 필터 4종(언샤프 마스크, 바이레터럴+샤프닝, 커널 합성곱, 색공간 분리)을 설계하고 검출률·좌표 떨림을 비교했습니다.
자동 지표에서는 바이레터럴+샤프닝이 검출률 61.72%로 원본(57.54%)보다 높았지만, 수작업 정답 라벨로 교차 검증한 결과 원본 영상이 가장 정확했습니다.
이 결과를 근거로 팀은 화질 개선 대신 **시간축 중복 프레임 제거(SSIM)**로 전처리 방향을 정했고, 이것이 최종 파이프라인의 속도 개선으로 이어졌습니다.

## 모델 비교 (베이스라인 단계)

![model comparison](assets/model_comparison.png)
<sub>DWPose 손 관절 피처 기반 ML 8종·DL 8종 비교(단일 분할). 이후 SSIM 전처리와 5-Fold 검증을 적용한 최종 파이프라인에서 BiLSTM 99.4%를 달성</sub>

## 코드 구성

```
src/
├── ssim_dedup.py       SSIM 기반 중복 프레임 제거 (영상 → 남길 프레임 번호, 감축률)
├── sharpen_filters.py  선명화 필터 4종 + 필터별 관절 검출률·떨림·정답 오차 비교
├── hand_features.py    관절 좌표 → 프레임별 40차원 손 형태 피처 (거리 14·각도 12·펼침 2·손바닥 2·손가락 뻗음 10, 손바닥 길이 정규화)
└── train_bilstm.py     영상 단위 5-Fold BiLSTM 분류, 학습 폴드 기준 정규화
tests/                  전처리·피처 단위 테스트
```

```bash
pip install -r requirements.txt
python src/ssim_dedup.py video.mp4 --threshold 0.9
python src/train_bilstm.py --features_dir features/
pytest -q
```

`src/`는 논문 파이프라인을 단계별로 재사용할 수 있도록 모듈로 정리한 코드입니다.

## 노트북

| 파일 | 내용 |
|---|---|
| `ssim_dwpose_baseline.ipynb` | DWPose CSV 3가지 포맷 통합, 좌표 정규화, ML·DL 모델 비교 |
| `model_comparison_extended.ipynb` | 피처 엔지니어링 데이터로 ML 8종 + DL 8종(LSTM·BiLSTM·GRU·TCN·Transformer 등) 확장 비교 |

## 데이터

작업 영상과 관절 좌표 데이터는 제조 현장 데이터라 포함하지 않았습니다. 노트북은 Kaggle Notebook(GPU)에서 실행했습니다.

## 기술 스택

Python · OpenCV · DWPose · scikit-learn · XGBoost · LightGBM · TensorFlow(Keras)
