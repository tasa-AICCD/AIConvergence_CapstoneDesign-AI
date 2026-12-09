"""공간 분할 학습·최종 평가 결과와 예측 예시를 보고서로 저장하는 기능."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
os.environ['YOLO_CONFIG_DIR'] = str(BASE / '.tools/ultralytics')
from ultralytics import YOLO


def main():
    """분할 수량·제외 내역·최종 지표·학습 한계 정리 기능."""
    report = BASE / 'reports/road_images/spatial_training'
    preparation = json.loads((report / 'preparation.json').read_text(encoding='utf-8'))
    result = json.loads((report / 'result.json').read_text(encoding='utf-8'))
    run = BASE / 'models/pothole_spatial/baseline_serial'
    with (run / 'results.csv').open(encoding='utf-8-sig') as handle:
        history = list(csv.DictReader(handle))
    best = max(history, key=lambda row: float(row['metrics/mAP50-95(B)']))
    counts = preparation['counts']
    reasons = Counter(r.get('reason', r.get('excluded')) for r in preparation['exclusions'])
    metrics = result['test_metrics']
    text = f'''# 도로파임 GPU 확장 학습 결과

## 데이터와 분할

다운로드한 19,510장에서 약 1km 공간 격자와 시드 42 해시로 학습·검증·최종 평가를 나눴다. 학습·검증과 후순위 평가 자료 사이에 100m 위치 제외 기준을 적용했다. 원본 제공기관 분할은 재구성했으며, 촬영 위치가 실제로 정확한지 독립 확인하지는 않았다. 동일 원본 이미지 바이트의 SHA-256이 분할 사이에 겹치지 않도록 검사했다.

| 분할 | 사진 | 도로파임 포함 사진 | 도로파임 박스 |
| --- | ---: | ---: | ---: |
| 학습 | {counts['train']['images']} | {counts['train']['positive_images']} | {counts['train']['boxes']} |
| 검증 | {counts['val']['images']} | {counts['val']['positive_images']} | {counts['val']['boxes']} |
| 최종 평가 | {counts['test']['images']} | {counts['test']['positive_images']} | {counts['test']['boxes']} |

제외 내역은 {dict(reasons)}이다. 이미지와 JSON 해상도 불일치 및 사진 해독 오류는 좌표를 추측하지 않고 제외했다. 범위 밖 박스는 경계로 자르는 규칙을 적용하고 원본은 보존했다. 사진은 최대 1024픽셀, 학습 입력은 640픽셀로 사용했다.

## 모델·학습

RTX 2060에서 원래 YOLO11n 사전학습 가중치를 시작점으로 사용했다. 이전 파일럿 체크포인트를 사용하지 않았다. 배치 8, AdamW 학습률 0.001, 최대 10에포크, 조기 종료 patience 5, 시드 42다. GPU 환경은 PyTorch 2.14.1+cu126과 torchvision 0.29.1+cu126이다. 실제 완료 에포크는 {len(history)}, 검증 CSV 기준 최적 에포크는 {best['epoch']}다. 상세 실행 인자는 `models/pothole_spatial/baseline_serial/args.yaml`에 있다. 최초 병렬 로더 실행은 첫 검증에서 작업 프로세스 종료로 실패했으며 workers=0으로 처음부터 재실행했다.

## 최종 평가

검증 성능으로 선택한 best.pt를 최종 평가 자료에서 한 번 평가했다. 아래 값은 검증셋 모델 선택 점수와 구분한다.

| 지표 | 최종 평가 값 |
| --- | ---: |
| Precision | {metrics['metrics/precision(B)']:.4f} |
| Recall | {metrics['metrics/recall(B)']:.4f} |
| mAP@0.5 | {metrics['metrics/mAP50(B)']:.4f} |
| mAP@0.5:0.95 | {metrics['metrics/mAP50-95(B)']:.4f} |

이전 파일럿은 표본 수, 양성 비율, 분할이 달라 수치 변화만으로 개선 폭을 계산하지 않는다. 공간 격자와 GPS 제외 기준은 실제 도로 구간별 독립성을 보장하지 않는다. 평가는 현재 확보한 특수 촬영 이미지의 아스팔트 도로파임 1종에 한정된다. 일반 휴대전화 사진·다른 결함 유형·실제 사고 위험도는 별도 검증이 필요하다. 사진 속 모델 점수는 실제 사고 발생 확률이 아니다.

## 파일과 다음 단계

- 학습 모델은 `models/pothole_spatial/baseline_serial/weights/best.pt`에 있다.
- 실행 설정과 최종 평가 수치는 `protocol.json`, `result.json`에 있다.
- 다음 단계는 오류 사례와 일반 촬영 사진 검토, 이미지 Transformer 비교 조건 확정, 사진 업로드 API 연결이다.
'''
    (report / 'GPU_확장학습_결과.md').write_text(text, encoding='utf-8')
    chosen = [r for r in preparation['selected'] if r['split'] == 'test' and r['target_boxes']][:4]
    model = YOLO(str(run / 'weights/best.pt'))
    predictions = model.predict(source=[str(BASE / 'data/road_images/pothole_spatial/images/test' / r['image']) for r in chosen],
                                imgsz=640, conf=0.25, device=0, verbose=False)
    for index, prediction in enumerate(predictions, 1):
        prediction.save(filename=str(report / f'test_prediction_{index}.jpg'))
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
