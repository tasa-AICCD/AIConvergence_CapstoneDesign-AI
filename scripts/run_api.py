"""AI 연결 전용 API 서버 실행 기능."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import uvicorn


def main():
    """서버 주소·포트·허용 프론트 주소를 지정해 API 실행."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--frontend-origin', action='append', default=[])
    args = parser.parse_args()
    # 프론트 개발 서버 주소가 지정된 경우에만 CORS 허용 목록 설정.
    if args.frontend_origin:
        os.environ['PHOTO_API_CORS_ORIGINS'] = ','.join(args.frontend_origin)
    uvicorn.run('traffic_data.api:app', host=args.host, port=args.port)


if __name__ == '__main__':
    main()
