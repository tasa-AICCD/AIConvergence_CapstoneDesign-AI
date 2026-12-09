# AI 기반 교통사고 모사 데이터 분석 및 대응 안내 서비스 — AI

## 2026-12-10 추가 데이터 준비 — 한국 평가 자료 수신 대기

공식 RDD2022 일본 사진 10,505장을 점검해 기존 6,791장과 함께 **고유 학습 후보 17,296장** 목록을 준비했다. 원본 박스 너비가 0인 사진 1장은 제외했다. 가로 균열 정답 박스는 **315 → 4,294개**로 늘었다. 반복 노출을 새 사진 수로 계산하지 않았다.

일본 자료는 학습용에만 배정했다. 기존 개발 검증 1,261장은 유지하며, 새 한국 최종 평가 자료는 아직 0장이다. 이번 준비 목록으로 모델을 다시 학습하거나 웹 가중치를 교체하지 않았다.

다른 AIHub 균열 묶음의 위치 메타데이터 40,480개 중 39,984개가 기존 확보 자료 위치의 1km 안에 있어, 파일 묶음 변경만으로 독립 평가라고 볼 수 없다. 제공 좌표의 정확도와 실제 도로 일치는 별도 확인이 필요하다.

한국 차량 도메인은 AIHub 부산 71554의 **VL_Vehicle.zip(약 43.4 MiB)**과 경량 샘플부터 확인한다. 로그인 후 실제 파일 확보가 필요하다. 공개 예시의 bbox·주석 영역·클래스 구성이 기존 4종과 달라 자동으로 합치지 않는다.

[준비 결과](docs/DATA_EXPANSION.txt) · [한국 자료 요청](docs/KOREAN_DATA_REQUEST.txt) · [데이터 규모](docs/data_expansion_summary.json) · [무결성 집계](docs/expanded_dataset_integrity.json)

사진·원본 주석·데이터 확보/전처리 담당 코드·가중치는 공개 백업에서 계속 제외한다. 아래는 앞선 추가 학습과 현재 웹 배포 기록이다.

## 현재 데이터 추가 학습 결과 — 서비스 모델 유지

분할 점검에서 교차 분할 유사 장면 후보 68쌍을 발견했다. 이전 평가 수치도 독립 도로 성능으로 해석하면 안 된다. 후보·인접 번호를 제외한 학습 6,791장(반복 노출 포함 7,799항목)·검증 1,261장으로 추가 학습했다. 기존 초기 가중치의 과거 노출과 발견되지 않은 유사 장면 가능성은 남는다.

최대 30에포크·patience 5로 실행해 **11에포크에서 조기 종료**, 검증 mAP50-95 기준 **6에포크 best.pt**를 보존했다. 낮은 학습률 0.0003과 warmup bias 학습률 0.0을 적용했다. 기존 모델과 같은 검증 사진·점수 0.2에서 비교했다.

| 개발 검증 지표 | 기존 모델 | 추가 학습 후보 |
| --- | ---: | ---: |
| mAP50 | 0.3156 | 0.3016 |
| mAP50-95 | 0.1090 | 0.1180 |
| 정밀도 | 44.16% | 41.94% |
| 재현율 | 31.88% | 32.27% |
| F1 (micro) | 0.3703 | 0.3647 |

후반 학습 손실 감소와 검증 손실 증가가 함께 나타났다. 최적 시점 보존·조기 종료는 과적합이 없다는 보장이 아니다. 전체 개선으로 채택하지 않아 아래 Docker 기본 가중치와 웹 배포는 기존 모델을 유지한다. 최종 평가셋 성능은 이번에 다시 측정하지 않았다.

[추가 학습 결과](docs/CONTINUATION.txt) · [분할·오류 점검](docs/CONTINUATION_AUDIT.txt) · [집계 지표](docs/continuation_result.json) · [학습 이력](docs/continuation_learning_history.csv)

후보 가중치 별도 경로: `models/improvement/rdd_guarded_continuation_v3_lowbias/weights/best.pt`. 가중치·원본·라벨·전처리 담당 코드는 Git에 포함하지 않는다. 초기 워밍업 설정 시험은 1에포크 후 중지했으며 최종 비교 후보와 구분했다.

아래는 앞선 웹 배포 구성과 기록이다.

팀 yANUs · 한서현, 권민주, 최보영

일반 도로 사진에서 도로파임·세로·가로·그물형 균열을 탐지하는 YOLO11n API다. 2026-12-09 추가 학습·평가와 Docker 웹 연결을 확인했다. 오탐·미탐이 많은 시범 모델이며 정상 도로 판정·파손 심각도·사고 위험도를 확정하지 않는다.

## 모델과 평가

- 일반 사진: 4종 모델, 표시 점수 0.2. 검증셋 평균 F1을 기준으로 선택한 뒤 최종 평가 전에 고정.
- 기존 검은 촬영 마스크 조건에 맞는 사진: 기존 도로파임 전용 모델, 점수 0.25 유지. 사진 모서리 형태를 이용한 휴리스틱이므로 잘못 분기할 수 있다.
- RDD2022 India·Czech 고유 사진: 학습 7,337장 / 검증 1,442장 / 최종 평가 1,284장. 가로 균열 반복 노출 목록은 에포크당 8,473개이며 고유 사진 증가가 아니다. 번호 그룹 분할은 실제 도로·GPS 독립성을 보장하지 않는다.
- 일반 모델 최종 mAP50 0.2757, mAP50-95 0.1094. 실제 분기 적용 구성의 정밀도 43.9%, 재현율 29.1% (IoU 0.5, 일반 표시 점수 0.2).
- 같은 평가 사진·도로파임 클래스·점수 0.25에서 기존 TP 0개 → 새 구성 91개, 재현율 0% → 19.4%. 유형과 데이터가 다른 전체 mAP를 직접 비교하지 않는다.
- 이번 최종 평가를 이후 모델 선택에 재사용하면 개발용 평가가 된다. 다음 독립 성능 주장에는 새 보류 자료가 필요하다.

[집계 결과](docs/improvement_metrics.json) · [결과와 한계](docs/IMPROVEMENT.txt) · [API 연결 규격](docs/API.md)

## 실행 준비

데이터 확보·전처리 담당 코드, 사진·라벨·분할 목록, 모델 가중치, 프론트 사본, 개인 설정은 이 저장소에서 제외했다. 집계 결과만 포함한다. 실행 전 아래 두 가중치를 별도로 준비한다.

| 용도 | 기본 경로 |
| --- | --- |
| 일반 사진 4종 | `models/improvement/rdd_damage_balanced_v2_b8/weights/best.pt` |
| 기존 특수 촬영 도로파임 | `models/pothole_spatial/baseline_serial/weights/best.pt` |

일반 모델 SHA-256: `bd46cebf64246079c233c828799efc5dc7db1b0171ab3284f6b5c67326f6cc5b`.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-detection.txt
.venv/Scripts/python scripts/run_api.py --host 0.0.0.0 --port 8770
```

`GET /api/health` 상태 조회, `POST /api/detect` 사진 분석. 상세 규격은 `docs/API.md`, 대화형 문서는 `http://localhost:8770/docs`.

Docker CPU 추론:

```powershell
docker compose -f compose.api.yaml up --build -d
```

[별도 프론트](https://github.com/tasa-AICCD/AIConvergence_CapstoneDesign-FE/tree/feat/ai-integration)를 로컬 `frontend/`에 준비한 경우:

```powershell
git clone --branch feat/ai-integration https://github.com/tasa-AICCD/AIConvergence_CapstoneDesign-FE.git frontend
docker compose -f compose.api.yaml -f compose.frontend.yaml up --build -d
```

웹은 `http://localhost:3000`, 같은 네트워크 PC에서는 `http://<서버PC의 LAN IP>:3000`. 서버 PC·Docker가 켜져 있어야 하며 학교 네트워크의 기기 간 접속 허용이 필요하다. 강의실 PC 자체의 접속은 아직 확인하지 않았다.

Docker의 `AI_MODEL_WEIGHTS`, `AI_SPECIALIST_WEIGHTS`로 빌드 가중치를 지정할 수 있다. `PHOTO_CONFIDENCE`는 일반 모델 기준만 변경한다. 실행 코드의 한국어 주석은 간략한 기능 설명 형식이다.

## 검증과 추가 학습

```powershell
.venv/Scripts/python -m pip install -r requirements-test.txt
.venv/Scripts/python -m unittest discover -s tests -p 'test_detection*.py' -v
.venv/Scripts/python scripts/train_pothole_improvement.py --help
.venv/Scripts/python scripts/evaluate_damage_improvement.py --help
```

14개 단위시험, 실제 Docker CPU 추론, 사진 업로드·탐지 박스, 데스크톱·모바일 화면을 확인했다. 재학습에는 별도 준비한 YOLO 이미지·라벨·분할 YAML과 학습용 의존성·GPU가 필요하다. 데이터 준비 코드는 별도 담당자가 관리한다.

`analysis_basis`는 학습 대상·선택 프로파일·점수 기준·실제 탐지 박스와 점수·미탐지 해석을 제공한다. 점수는 보정된 파손 확률이 아니다. 기존 프론트의 라벨·점수·박스 표시는 유지되며 신규 근거 메타데이터의 세부 표시 연결은 프론트 담당자 작업으로 남아 있다.

## 백업 이력

`feat/ai-integration`은 개선 전 기준 백업, `feat/model-improvement`는 이번 개선 코드와 결과다. 기존 YOLO11n/RT-DETR-L 비교 스크립트는 과거 기준 실험 기록이며 이번 4종 모델과 새로 공정 비교한 결과가 아니다. 원본 데이터·가중치·전처리 코드는 공개 Git에 추가하지 않는다.

추가 데이터 출처: [RDD2022 공식 Figshare](https://figshare.com/articles/dataset/21431547), DOI 10.6084/m9.figshare.21431547.v1. 이용 조건은 원 출처에서 확인한다.
