"""YOLO11n 사진 전처리·추론·웹 응답 생성 기능."""
import base64
import io
import os
import threading
import warnings
from pathlib import Path

from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError

BASE = Path(__file__).resolve().parents[2]
CHECKPOINT = BASE / 'models/pothole_spatial/baseline_serial/weights/best.pt'
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 요청 본문 최대 10MB.
MAX_PIXELS = 24_000_000
CONFIDENCE = 0.25  # 탐지 결과 표시 점수 하한.
_model = None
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
    global _model
    image = read_photo(content)
    with _lock:
        if not CHECKPOINT.is_file():
            raise HTTPException(503, '학습 모델 파일을 찾을 수 없습니다.')
        try:
            os.environ.setdefault('YOLO_CONFIG_DIR', str(BASE / '.tools/ultralytics'))
            os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
            import torch
            from ultralytics import YOLO
            if _model is None:
                # 첫 요청에서 모델 로드 후 다음 요청에서 재사용.
                _model = YOLO(str(CHECKPOINT))
            device = 0 if torch.cuda.is_available() else 'cpu'
            result = _model.predict(source=image, imgsz=640, conf=CONFIDENCE,
                                    iou=0.7, device=device, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
        except Exception:
            raise HTTPException(503, '모델 분석을 완료하지 못했습니다. 잠시 후 다시 시도해 주세요.') from None
    detections = [{'label': '아스팔트 도로파임', 'score': float(score), 'box': box}
                  for box, score in zip(boxes, scores)]
    # 전처리된 이미지와 같은 좌표계로 박스·미리보기 전달.
    preview = io.BytesIO()
    image.save(preview, format='JPEG', quality=90)
    found = bool(detections)
    return {
        'model': 'YOLO11n', 'threshold': CONFIDENCE, 'location': location,
        'location_status': '사용자 입력 위치 · 지도 연결 전' if location else '위치 미입력',
        'width': image.width, 'height': image.height,
        'image_data_url': 'data:image/jpeg;base64,' + base64.b64encode(preview.getvalue()).decode('ascii'),
        'detections': detections,
        'summary': f'도로파임 후보 {len(detections)}개를 탐지했습니다.' if found else '설정한 점수 기준에서 도로파임 후보를 찾지 못했습니다.',
        'driver_guidance': '표시된 위치의 노면 상태와 주변 상황을 함께 확인해 주세요.' if found else '사진의 밝기·촬영 각도·가려짐을 확인해 주세요. 탐지되지 않은 파손이 있을 수 있습니다.',
        'inspection_guidance': '도로 관리 담당자가 실제 위치, 파손 여부와 크기, 보수 필요성을 현장에서 확인할 후보입니다.' if found else '현장에서 파손이 의심되면 추가 사진과 위치를 확보해 확인해 주세요.',
        'interpretation': '현재 모델은 아스팔트 도로파임 1종을 탐지합니다. 점수는 모델의 탐지 점수이며 사고 발생 확률이 아닙니다.',
    }
