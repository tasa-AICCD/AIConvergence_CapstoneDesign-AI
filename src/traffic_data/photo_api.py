"""프론트엔드 공용 사진 탐지 API 경로 정의."""
from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from traffic_data.detection import MAX_UPLOAD_BYTES, detect_photo

router = APIRouter()


@router.post('/api/detect', openapi_extra={
    'requestBody': {'required': True, 'content': {
        'image/jpeg': {'schema': {'type': 'string', 'format': 'binary'}},
        'image/png': {'schema': {'type': 'string', 'format': 'binary'}},
    }},
})
async def detect(request: Request, location: str = Query('', max_length=100)):
    """사진 바이트 수신, 용량 제한 검사, AI 추론 작업 전달 기능."""
    content = bytearray()
    # 파일 전체 수신 전에 10MB 초과 요청 차단.
    async for chunk in request.stream():
        if len(content) + len(chunk) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, '사진 파일은 10MB 이하로 올려 주세요.')
        content.extend(chunk)
    if not content:
        raise HTTPException(422, '분석할 사진을 선택해 주세요.')
    # 모델 추론을 별도 작업 스레드로 전달해 서버 이벤트 루프 유지.
    return await run_in_threadpool(detect_photo, bytes(content), location.strip())
