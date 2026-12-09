# AI 기반 교통사고 모사 데이터 분석 및 대응 안내 서비스 — AI

팀 yANUs · 한서현, 권민주, 최보영

현재 구현은 도로 사진에서 **아스팔트 도로파임 1종을 탐지하는 YOLO11n API**다. CNN 계열 YOLO11n과 CNN backbone·Transformer를 결합한 RT-DETR-L 비교 실험 코드, 사진 검증·추론 API와 Docker 연결 구성을 보관한다. 일반 도로 사진 성능 개선 전의 기준 백업이며, 모든 도로 파손을 판단하거나 사고 위험도를 산출하는 완성 서비스는 아니다.

## 백업 범위

- 포함: 이미지 AI 학습·평가·오류 분석·API·업로드 검사·Docker 구성·API 시험.
- 제외: 데이터 담당자의 확보·전처리 코드와 전달 자료, 원본·변환 데이터, 가중치, 과거 표형 모사 실험, 프론트 소스, 로컬 설정과 실행 결과 파일.
- 프론트는 [별도 저장소](https://github.com/tasa-AICCD/AIConvergence_CapstoneDesign-FE/tree/feat/ai-integration)에서 관리.

## 폴더 구조

```text
src/traffic_data/       사진 전처리·탐지·API
scripts/               YOLO·RT-DETR 학습, 비교 평가, 오류 분석, API 실행
tests/                 사진 업로드·회전·CORS 시험
docs/API.md            요청·응답과 박스 좌표 규격
docs/baseline_metrics.json  성능 개선 전 기존 시험 지표와 모델 해시
Dockerfile.api         CPU 추론 이미지
compose.api.yaml       AI 서버 배포
compose.frontend.yaml  별도 프론트와 연결
```

## API 실행

Python 3.12 기준으로 가상환경을 준비하고 의존성을 설치한다. GPU 학습용 PyTorch는 실제 GPU·드라이버와 맞는 배포본을 사용한다. Docker는 CPU 추론을 사용한다.

```powershell
py -3.12 -m venv .venv
& .venv/Scripts/python.exe -m pip install -r requirements-detection.txt
& .venv/Scripts/python.exe scripts/run_api.py --port 8770
```

학습된 가중치를 별도로 `models/pothole_spatial/baseline_serial/weights/best.pt`에 놓아야 사진 분석이 동작한다. 이 저장소만 clone하면 모델 파일이 없으므로 학습 모델을 별도 인수하거나 재학습해야 한다. 모델이 없어도 서버와 가중치 상태를 `/api/health`에서 확인할 수 있다. `/docs`는 API 명세, `POST /api/detect`는 JPG·PNG 원본 바이트를 받는다. 상세 형식은 [API 규격](docs/API.md)을 따른다.

## Docker 연결

같은 가중치 경로가 준비돼 있어야 Docker COPY와 빌드도 성공한다.

```powershell
# AI만 실행.
docker compose -f compose.api.yaml up --build -d

# 별도 프론트 저장소의 지정 브랜치를 내려받은 뒤 함께 실행.
git clone --single-branch --branch feat/ai-integration https://github.com/tasa-AICCD/AIConvergence_CapstoneDesign-FE.git frontend
docker compose -f compose.api.yaml -f compose.frontend.yaml up --build -d
```

프론트 웹 주소는 `http://localhost:3000`이다. 프론트 서비스에 `AI_API_UPSTREAM=http://traffic-ai:8770`을 지정하고 같은 Compose 네트워크로 연결해 `/api/`를 프록시한다. 다른 PC는 서버 PC의 실제 LAN IP와 3000 포트로 접속한다. 학교 네트워크·방화벽의 PC 간 접근 검증은 별도다.

## 학습과 비교 재현에 필요한 별도 입력

데이터 담당자가 생성·검증한 `data/road_images/pothole_spatial/dataset.yaml`, 이미지·YOLO 라벨·train/val/test 목록과 `reports/road_images/spatial_training/preparation.json`이 필요하다. 분할 목록의 경로는 해당 실행 PC에서 생성해야 한다. 데이터 전처리 스크립트는 이 브랜치에 포함하지 않았다.

초기 사전학습 가중치는 각각 `models/pothole_pilot/yolo11n.pt`, `models/rtdetr/rtdetr-l.pt` 경로에 별도 준비한다. GPU 학습은 다음 순서로 실행한다. 기존 실행 디렉터리나 최종 평가 기록이 있으면 덮어쓰기 전에 확인해야 한다.

```powershell
& .venv/Scripts/python.exe scripts/train_pothole_spatial.py
& .venv/Scripts/python.exe scripts/train_rtdetr_comparison.py --train
& .venv/Scripts/python.exe scripts/evaluate_detector_comparison.py
```

두 모델은 같은 공간 분할로 10에포크 학습하고 검증 최적 모델을 선택했다. 최종 평가 2,126장에서 YOLO11n mAP50 약 0.487·재현율 약 0.480, RT-DETR-L mAP50 약 0.173이었다. 두 모델의 규모가 다르고 학습 수렴을 확인한 실험은 아니므로 CNN과 Transformer 전체의 우열을 뜻하지 않는다. 현재 API는 YOLO11n을 사용한다.

## 시험과 한계

```powershell
& .venv/Scripts/python.exe -m pip install -r requirements-test.txt
& .venv/Scripts/python.exe -m unittest discover -s tests -p test_detection.py -v
```

API 단위시험은 실제 가중치 없이 입력 제한·이미지 회전·요청 전달·CORS를 검사한다. 실제 추론 검증은 별도 가중치가 필요하다. 배포 환경에서는 실제 사진 업로드와 박스·안내 표시를 확인했다.

학습 데이터는 특수 촬영 시야의 도로 사진이며 일반 사진에서 미탐지 사례가 있다. 균열 등 다른 파손은 학습 범위 밖이다. 탐지 0개는 정상 도로 판정이 아니며, 탐지 점수도 보정된 실제 파손 확률을 뜻하지 않는다. 위치는 사용자가 입력한 문자열이며 지도·실제 도로 구간 연결은 아직 구현하지 않았다.

향후 개선과 커밋 방법은 [개발 이력 안내](docs/DEVELOPMENT.md)를 참고한다.
