# 사진 AI API 연결 규격

일반 사진은 4종 YOLO11n·점수 0.2, 검은 촬영 마스크 조건에 맞는 기존 사진은 도로파임 전용 YOLO11n·점수 0.25로 분석한다. 두 가중치는 별도로 필요하다. 현재 Docker 웹과 연결·실제 추론을 확인했으며 시범 모델로 오탐과 미탐이 남아 있다.

## 실행 파일

| 파일 | 기능 |
| --- | --- |
| `scripts/run_api.py` | AI 전용 서버 실행 |
| `src/traffic_data/api.py` | 서버 구성·상태 조회·허용 프론트 주소 설정 |
| `src/traffic_data/photo_api.py` | 사진 요청 수신·용량 검사·추론 작업 전달 |
| `src/traffic_data/detection.py` | 사진 전처리·YOLO11n 추론·응답 생성 |
| `models/improvement/rdd_damage_balanced_v2_b8/weights/best.pt` | 일반 사진 4종 가중치 |
| `models/pothole_spatial/baseline_serial/weights/best.pt` | 기존 특수 촬영 도로파임 전용 가중치 |
| `src/traffic_data/photo_profile.py` | 보수적인 검은 촬영 마스크 형태 확인 |
| `requirements-detection.txt` | API·추론 패키지 목록 |

AI 서버는 기존 모사 사례 파일 없이 실행한다. 두 모델 가중치는 별도로 필요하다.

## 실행 방법

프로젝트 루트 PowerShell에서 실행한다. 아래 프론트 주소는 예시이며 실제 담당자의 개발 서버 주소로 바꾼다.

```powershell
& .venv/Scripts/python.exe scripts/run_api.py --port 8770 --frontend-origin http://localhost:5173
```

- API 주소 `http://127.0.0.1:8770`
- 서버 상태 `GET /api/health`
- API 명세 화면 `/docs`
- 사진 분석 `POST /api/detect`

`localhost`와 `127.0.0.1`은 브라우저 출처가 다르다. 프론트 주소가 둘 다 필요하면 `--frontend-origin`을 반복 지정한다. 주소를 생략하면 별도 CORS 허용 목록 없이 같은 출처 요청으로 사용한다. 다른 PC에서 연결할 때는 AI 실행 PC의 주소를 사용하고 `--host 0.0.0.0`을 명시한다. 기본값은 해당 PC에서만 접근 가능한 `127.0.0.1`이다.

## 요청 규격

- 요청 본문은 JPG·PNG 파일의 원본 바이트.
- `Content-Type`은 `image/jpeg` 또는 `image/png`.
- 선택 쿼리 `location`은 최대 100자.
- 용량 제한 10MB, 해상도 제한 2,400만 화소.
- 현재 인터페이스는 FormData·멀티파트가 아닌 파일 바이트 전송 방식.

```javascript
// file은 파일 입력에서 선택한 File 객체.
const query = new URLSearchParams({ location: locationText.trim() });
const response = await fetch(`http://127.0.0.1:8770/api/detect?${query}`, {
  method: 'POST',
  headers: { 'Content-Type': file.type || 'application/octet-stream' },
  body: file,
});
const result = await response.json();
if (!response.ok) {
  throw new Error(typeof result.detail === 'string' ? result.detail : '입력값 확인 필요');
}
```

## 응답 규격

| 필드 | 내용 |
| --- | --- |
| `model` | `YOLO11n` |
| `threshold` | 실제 선택 모델의 표시 점수: 일반 0.2, 특수 촬영 0.25 |
| `model_profile` | `general_photo` 또는 `masked_capture_pothole` |
| `image_data_url` | 회전·크기 보정 후 JPEG 이미지의 data URL |
| `width`, `height` | 응답 이미지의 픽셀 크기 |
| `detections` | 탐지 객체 배열, 미탐지 시 빈 배열 |
| `detections[].label` | 선택 모델의 예측 유형: 도로파임·세로·가로·그물형 균열 등 |
| `detections[].score` | 0~1 탐지 점수 |
| `detections[].box` | `[x1, y1, x2, y2]` 픽셀 좌표 |
| `location`, `location_status` | 사용자 입력 위치와 상태 |
| `summary` | 탐지 결과 요약 |
| `driver_guidance` | 운전자 확인 안내 |
| `inspection_guidance` | 현장 점검 후보 안내 |
| `interpretation` | 모델 적용 범위와 점수 해석 |
| `analysis_basis` | 학습 대상·표시 기준·모델 입력 크기·탐지 근거·미탐지 해석 |

성능 개선 코드의 `analysis_basis`에는 `supported_types`, `score_threshold`, `model_input_size`, `detected_count`, `evidence`, `decision`, `limitations`가 포함된다. `evidence`는 실제 탐지 라벨·박스·점수이며 파손 원인이나 심각도 설명은 아니다. 미탐지 때도 학습 대상과 표시 기준, 정상 판정이 아니라는 해석을 표시할 수 있다. 현재 프론트의 판단 근거 영역은 이 신규 필드를 아직 읽지 않으므로 담당자가 표시를 연결해야 한다. 현재 API에 배포됐으며 `model_profile`과 `profile_notice`로 사진 형태에 따른 분기 근거도 제공한다. 촬영 장비를 확정하는 모델은 아니다.

서버 환경 변수 `PHOTO_MODEL_PATH`는 별도 모델 경로, `PHOTO_CONFIDENCE`는 검증 후 선택한 표시 점수다. 생략하면 일반 4종 가중치와 0.2를 사용한다. `PHOTO_SPECIALIST_PATH`는 특수 촬영용 가중치이며 해당 프로파일의 점수는 0.25로 유지한다. Docker에서는 `AI_MODEL_WEIGHTS`와 `AI_SPECIALIST_WEIGHTS`로 두 가중치를 지정하고 내부 경로는 `models/service/best.pt`, `models/service/specialist.pt`를 사용한다. 모델 교체와 점수 변경은 검증 결과를 확인한 뒤 적용한다.

박스 좌표는 업로드 원본이 아닌 **응답의 `image_data_url` 이미지 기준**이다. EXIF 회전 후 긴 변을 최대 2048픽셀로 줄여 이미지와 좌표를 함께 반환한다. 프론트 캔버스의 내부 크기를 `width`·`height`에 맞추고 해당 이미지 위에 박스를 그리면 된다. 화면만 축소할 때는 CSS 크기를 조정한다. 점수는 화면에서 필요에 따라 100을 곱해 표시한다.

## 예외와 적용 범위

| 응답 코드 | 상황 |
| --- | --- |
| 200 | 분석 완료, 탐지 0개도 정상 응답 |
| 413 | 파일 용량 또는 사진 해상도 초과 |
| 422 | 빈 본문·해독 불가능한 사진·잘못된 쿼리 |
| 503 | 모델 파일 없음 또는 추론 실행 오류 |

위치는 사용자 입력을 그대로 연결하는 단계다. 지도 조회와 좌표 변환은 별도 연결 대상이다. 일반 사진용 모델은 도로파임·세로·가로·그물형 균열 4종을 지원하고, 특수 촬영용은 기존 도로파임 1종을 유지한다. 오탐·미탐이 많으며 탐지 0개는 정상 도로 판정이 아니다. 사진과 위치는 업로드 파일로 저장하지 않고 요청 단위로 처리한다. 모델은 첫 요청에서 로드하고 이후 재사용하며, 동시 추론은 잠금으로 순차 처리한다.

