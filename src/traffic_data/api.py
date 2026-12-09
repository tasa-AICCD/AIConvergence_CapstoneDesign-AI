"""화면·모사 데이터에 의존하지 않는 AI 연결 전용 서버."""
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from traffic_data.detection import CHECKPOINT, SPECIALIST_CHECKPOINT
from traffic_data.photo_api import router


def create_app(frontend_origins=None):
    """명시한 프론트 주소의 교차 출처 요청을 허용하는 API 구성 기능."""
    if frontend_origins is None:
        frontend_origins = [value.strip() for value in os.getenv('PHOTO_API_CORS_ORIGINS', '').split(',') if value.strip()]
    app = FastAPI(title='도로노면 결함 AI API', version='1.1.0')
    if frontend_origins:
        app.add_middleware(CORSMiddleware, allow_origins=frontend_origins,
                           allow_methods=['GET', 'POST'], allow_headers=['Content-Type'])
    app.include_router(router)

    @app.get('/')
    def info():
        """AI API 경로와 연결 준비 상태 안내 기능."""
        return {'service': '도로노면 결함 AI API', 'docs': '/docs',
                'health': '/api/health', 'detection': '/api/detect'}

    @app.get('/api/health')
    def health():
        """서버 응답과 학습 모델 파일 존재 여부 확인 기능."""
        return {'status': 'ok', 'model': 'YOLO11n', 'model_available': CHECKPOINT.is_file() and SPECIALIST_CHECKPOINT.is_file(),
                'general_model_available': CHECKPOINT.is_file(), 'specialist_model_available': SPECIALIST_CHECKPOINT.is_file(),
                'target': os.getenv('PHOTO_MODEL_TARGET', '일반사진 4종 / 특수촬영 도로파임'), 'version': '1.1.0'}

    return app


# 실행 명령에서 불러오는 ASGI 애플리케이션.
app = create_app()
