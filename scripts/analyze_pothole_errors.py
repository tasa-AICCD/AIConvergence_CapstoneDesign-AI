"""고정 점수·IoU 기준의 검증셋 오탐·미탐 분석 기능."""
import csv
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
os.environ['YOLO_CONFIG_DIR'] = str(BASE / '.tools/ultralytics')
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

OUT = BASE / 'reports/road_images/comparison'


def iou(box, boxes):
    """예측 박스와 정답 박스의 겹침 비율 계산 기능."""
    if not len(boxes):
        return np.empty(0)
    intersection = np.maximum(0, np.minimum(box[2:], boxes[:, 2:])-np.maximum(box[:2], boxes[:, :2])).prod(axis=1)
    area = np.prod(box[2:]-box[:2])
    areas = (boxes[:, 2:]-boxes[:, :2]).prod(axis=1)
    return intersection / np.maximum(area+areas-intersection, 1e-9)


def main():
    """박스 일대일 매칭, 사진별 TP·FP·FN 집계, 오류 예시 저장 기능."""
    OUT.mkdir(parents=True, exist_ok=True)
    data = BASE / 'data/road_images/pothole_spatial'
    files = (data / 'val.txt').read_text(encoding='utf-8').splitlines()
    model = YOLO(str(BASE / 'models/pothole_spatial/baseline_serial/weights/best.pt'))
    records = []
    predictions = model.predict(source=str(data / 'val.txt'), stream=True, batch=8, device=0,
                                imgsz=640, conf=0.25, iou=0.7, verbose=False)
    for result in predictions:
        height, width = result.orig_shape
        label = data / 'labels/val' / Path(result.path).with_suffix('.txt').name
        truth = []
        for line in label.read_text(encoding='utf-8').splitlines():
            _, x, y, w, h = map(float, line.split())
            truth.append([(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height])
        truth = np.asarray(truth).reshape(-1, 4)
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        matched = set()
        tp = 0
        for index in np.argsort(-scores):
            overlaps = iou(boxes[index], truth)
            for used in matched:
                overlaps[used] = -1
            if len(overlaps) and overlaps.max() >= 0.5:
                matched.add(int(overlaps.argmax()))
                tp += 1
        records.append({'image': Path(result.path).name, 'tp': tp, 'fp': len(boxes)-tp,
                        'fn': len(truth)-tp, 'gt_n': len(truth),
                        'gt_boxes': truth.tolist(), 'pred_boxes': boxes.tolist(), 'scores': scores.tolist()})
    totals = {key: sum(row[key] for row in records) for key in ('tp', 'fp', 'fn', 'gt_n')}
    summary = {'split': 'validation', 'images': len(records), 'confidence': 0.25, 'matching_iou': 0.5,
               'totals': totals, 'false_positive_images': sum(r['fp'] > 0 for r in records),
               'missed_object_images': sum(r['fn'] > 0 for r in records),
               'precision': totals['tp']/max(1, totals['tp']+totals['fp']),
               'recall': totals['tp']/max(1, totals['gt_n']),
               'note': 'Fixed confidence 0.25 greedy score-ordered matching; differs from AP-sweep or framework-selected F1 operating point.'}
    (OUT / 'validation_errors.json').write_text(json.dumps({'summary': summary, 'records': records}, indent=2), encoding='utf-8')
    with (OUT / 'validation_errors.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['image', 'tp', 'fp', 'fn', 'gt_n'])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in records)
    chosen = sorted([r for r in records if r['fp']], key=lambda r: (-r['fp'], r['image']))[:2]
    chosen += sorted([r for r in records if r['fn']], key=lambda r: (-r['fn'], r['image']))[:2]
    canvas = Image.new('RGB', (1280, 1360), 'white')
    for index, row in enumerate(chosen):
        photo = Image.open(data / 'images/val' / row['image']).convert('RGB')
        draw = ImageDraw.Draw(photo)
        for box in row['gt_boxes']:
            draw.rectangle(box, outline='#00CC55', width=4)
        for box in row['pred_boxes']:
            draw.rectangle(box, outline='#FF3344', width=4)
        photo.thumbnail((640, 640))
        x, y = (index % 2)*640, (index//2)*680
        canvas.paste(photo, (x, y+40))
        ImageDraw.Draw(canvas).text((x+10, y+12), f"GT green / prediction red   TP {row['tp']} FP {row['fp']} FN {row['fn']}", fill='black')
    canvas.save(OUT / 'validation_error_examples.jpg')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
