"""YOLO11n 사진 전처리·추론·웹 응답 생성 기능."""
import base64
import io
import os
import threading
import warnings
from pathlib import Path

from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError
from traffic_data.photo_profile import has_capture_mask

BASE = Path(__file__).resolve().parents[2]
CHECKPOINT = BASE / os.getenv('PHOTO_MODEL_PATH', 'models/improvement/rdd_damage_balanced_v2_b8/weights/best.pt')
SPECIALIST_CHECKPOINT = BASE / os.getenv('PHOTO_SPECIALIST_PATH', 'models/pothole_spatial/baseline_serial/weights/best.pt')
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 요청 본문 최대 10MB.
MAX_PIXELS = 24_000_000
CONFIDENCE = float(os.getenv('PHOTO_CONFIDENCE', '0.2'))  # 검증 평균 F1로 선택한 후보 표시 점수 하한.
if not 0 < CONFIDENCE < 1:
    raise ValueError('PHOTO_CONFIDENCE must be between 0 and 1')
LABEL_KO = {'asphalt_pothole': '아스팔트 도로파임', 'pothole': '도로파임',
            'longitudinal_crack': '세로 균열', 'transverse_crack': '가로 균열',
            'alligator_crack': '그물형 균열'}
_model = None
_specialist_model = None
_lock = threading.Lock()  # 동시 요청의 모델 초기화·GPU 추론 직렬 처리.
# 모델 라이브러리의 전역 이미지 디코더 변경과 분리.
_open_photo = Image.open


def read_photo(content):
    """사진 형식·해상도 검사, EXIF 회전 반영, RGB·크기 변환 기능."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with _open_photo(io.BytesIO(content), formats=('JPEG', 'PNG')) as photo:
                if photo.format not in ('JPEG', 'PNG'):
                    raise HTTPException(415, 'JPG 또는 PNG 사진을 선택해 주세요.')
                if photo.width * photo.height > MAX_PIXELS:
                    raise HTTPException(413, '사진은 2,400만 화소 이하로 올려 주세요.')
                photo.load()
                image = ImageOps.exif_transpose(photo).convert('RGB')
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        raise HTTPException(413, '사진 해상도가 너무 큽니다.') from None
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(422, '사진을 읽을 수 없습니다. 정상적인 JPG 또는 PNG 파일을 선택해 주세요.') from None
    image.thumbnail((2048, 2048))
    return image


def detect_photo(content, location):
    """사진에서 도로파임을 탐지하고 박스·점수·안내를 반환하는 기능."""
    global _model, _specialist_model
    image = read_photo(content)
    # 촬영 마스크가 있는 기존 자료는 도로파임 전용 모델로 분기.
    specialized = has_capture_mask(image)
    checkpoint = SPECIALIST_CHECKPOINT if specialized else CHECKPOINT
    threshold = 0.25 if specialized else CONFIDENCE
    profile = 'masked_capture_pothole' if specialized else 'general_photo'
    with _lock:
        if not checkpoint.is_file():
            raise HTTPException(503, '학습 모델 파일을 찾을 수 없습니다.')
        try:
            os.environ.setdefault('YOLO_CONFIG_DIR', str(BASE / '.tools/ultralytics'))
            os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
            import torch
            from ultralytics import YOLO
            model = _specialist_model if specialized else _model
            if model is None:
                # 첫 요청에서 모델 로드 후 다음 요청에서 재사용.
                model = YOLO(str(checkpoint))
                if specialized:
                    _specialist_model = model
                else:
                    _model = model
            device = 0 if torch.cuda.is_available() else 'cpu'
            result = model.predict(source=image, imgsz=640, conf=threshold,
                                    iou=0.7, device=device, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            classes = result.boxes.cls.cpu().tolist()
            targets = [LABEL_KO.get(name, name) for name in result.names.values()]
        except Exception:
            raise HTTPException(503, '모델 분석을 완료하지 못했습니다. 잠시 후 다시 시도해 주세요.') from None
    detections = [{'label': LABEL_KO.get(result.names[int(category)], result.names[int(category)]),
                   'score': float(score), 'box': box}
                  for box, score, category in zip(boxes, scores, classes)]
    # 전처리된 이미지와 같은 좌표계로 박스·미리보기 전달.
    preview = io.BytesIO()
    image.save(preview, format='JPEG', quality=90)
    found = bool(detections)
    quality_notice = '해상도가 낮아 작은 파손을 놓칠 수 있습니다.' if min(image.size) < 320 else ''
    return {
        'model': 'YOLO11n', 'model_profile': profile, 'threshold': threshold, 'location': location,
        'location_status': '사용자 입력 위치 · 지도 연결 전' if location else '위치 미입력',
        'width': image.width, 'height': image.height,
        'image_data_url': 'data:image/jpeg;base64,' + base64.b64encode(preview.getvalue()).decode('ascii'),
        'detections': detections,
        'summary': f'노면 결함 후보 {len(detections)}개를 탐지했습니다.' if found else '학습 대상에서 설정한 점수 기준 이상의 결함 후보를 찾지 못했습니다. 정상 도로 판정은 아닙니다.',
        'driver_guidance': '표시된 위치의 노면 상태와 주변 상황을 함께 확인해 주세요.' if found else '사진의 밝기·촬영 각도·가려짐을 확인해 주세요. 탐지되지 않은 파손이 있을 수 있습니다.',
        'inspection_guidance': '도로 관리 담당자가 실제 위치, 파손 여부와 크기, 보수 필요성을 현장에서 확인할 후보입니다.' if found else '현장에서 파손이 의심되면 추가 사진과 위치를 확보해 확인해 주세요.',
        'interpretation': f'학습 대상: {", ".join(targets)}. 시범 모델의 검토 후보이며 오탐과 미탐이 남아 있습니다. 점수는 실제 파손 확률이나 사고 발생 확률로 보정된 값이 아닙니다.',
        # 관측 가능한 모델 출력만 제공. 파손 원인·깊이·심각도 설명을 생성하지 않는 구성.
        'analysis_basis': {'supported_types': targets, 'score_threshold': threshold,
                           'model_profile': profile,
                           'profile_notice': '검은 하단 양쪽 모서리 마스크 조건으로 선택한 도로파임 전용 모델. 촬영 장비 확정 판정은 아님.' if specialized else '특수 촬영 마스크 조건에 해당하지 않아 일반 사진용 모델 사용.',
                           'model_input_size': 640, 'detected_count': len(detections),
                           'input_quality_notice': quality_notice,
                           'evidence': detections,
                           'decision': '점수 기준 이상의 후보 박스 표시' if found else '점수 기준 이상 후보 없음; 파손 부재를 입증하지 않음',
                           'limitations': ['유형·위치·점수는 모델 예측 결과이며 인과적 설명이 아님',
                                           '학습 범위 밖 파손과 작은 저해상도 파손은 놓칠 수 있음']},
    }
