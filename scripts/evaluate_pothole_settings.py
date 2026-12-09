"""검증셋에서 입력 해상도·표시 점수별 미탐지와 오탐을 비교하는 기능."""
import argparse
import json
import os
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR', str(BASE / '.tools/ultralytics'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
import numpy as np


def label_path(dataset, split, image):
    """사진 목록이 외부 국가 폴더를 참조해도 대응 라벨을 찾는 기능."""
    image=Path(image)
    local=dataset/'labels'/split/(image.stem+'.txt')
    if local.is_file():
        return local
    return image.parents[2]/'labels'/split/(image.stem+'.txt')


def score_records(records, threshold):
    """점수 순서의 일대일 IoU 매칭과 고정 임계값 지표 집계 기능."""
    totals = {'tp':0,'fp':0,'fn':0,'negative_images':0,'false_positive_negative_images':0}
    for row in records:
        truth = np.asarray(row['truth'],dtype=float).reshape(-1,4)
        used = set()
        tp = fp = 0
        candidates = sorted(zip(row['scores'],row['boxes']),reverse=True)
        for score, box in candidates:
            if score < threshold:
                continue
            box = np.asarray(box)
            intersection = np.maximum(0,np.minimum(box[2:],truth[:,2:])-np.maximum(box[:2],truth[:,:2])).prod(axis=1)
            union = np.prod(box[2:]-box[:2])+np.prod(truth[:,2:]-truth[:,:2],axis=1)-intersection
            overlaps = intersection/np.maximum(union,1e-9)
            for index in used:
                overlaps[index] = -1
            if len(overlaps) and overlaps.max() >= 0.5:
                used.add(int(overlaps.argmax()))
                tp += 1
            else:
                fp += 1
        totals['tp'] += tp
        totals['fp'] += fp
        totals['fn'] += len(truth)-tp
        if not len(truth):
            totals['negative_images'] += 1
            totals['false_positive_negative_images'] += int(fp>0)
    p = totals['tp']/max(1,totals['tp']+totals['fp'])
    r = totals['tp']/max(1,totals['tp']+totals['fn'])
    return {'threshold':threshold,**totals,'precision':p,'recall':r,
            'f1':2*p*r/max(1e-12,p+r),'f2':5*p*r/max(1e-12,4*p+r)}


def evaluate(checkpoint, dataset, sizes, output, split='val', thresholds=(0.05,0.1,0.15,0.2,0.25,0.35,0.5)):
    """고정 검증 목록 추론과 해상도별 후보 저장 기능."""
    from ultralytics import YOLO
    output.mkdir(parents=True,exist_ok=True)
    model = YOLO(str(checkpoint))
    summaries = []
    for size in sizes:
        cache = output/f'{split}_predictions_{size}.json'
        if cache.exists():
            records = json.loads(cache.read_text(encoding='utf-8'))
            elapsed = None
        else:
            records = []
            started = time.perf_counter()
            for i,result in enumerate(model.predict(source=str(dataset/f'{split}.txt'),stream=True,
                    imgsz=size,batch=4,device=0,conf=0.01,iou=0.7,verbose=False),1):
                h,w = result.orig_shape
                truth = []
                label = label_path(dataset,split,result.path)
                for line in label.read_text(encoding='utf-8').splitlines():
                    category,x,y,bw,bh = map(float,line.split())
                    if category==0:
                        truth.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
                # 확장 모델에서도 도로파임 class 0만 같은 기준으로 비교.
                selected=result.boxes.cls==0
                records.append({'image':Path(result.path).name,'truth':truth,
                    'boxes':result.boxes.xyxy[selected].cpu().tolist(),'scores':result.boxes.conf[selected].cpu().tolist()})
                if i%500==0:
                    print(f'{size}px: {i} images',flush=True)
            elapsed = time.perf_counter()-started
            cache.write_text(json.dumps(records),encoding='utf-8')
        summaries.append({'imgsz':size,'images':len(records),'elapsed_seconds':elapsed,
                          'operating_points':[score_records(records,t) for t in thresholds]})
        (output/f'{split}_settings.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
        print(json.dumps(summaries[-1]),flush=True)
    return summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',default='models/pothole_spatial/baseline_serial/weights/best.pt')
    parser.add_argument('--dataset',default='data/road_images/pothole_spatial')
    parser.add_argument('--sizes',type=int,nargs='+',default=[640,960])
    parser.add_argument('--split',choices=['val','test'],default='val')
    parser.add_argument('--thresholds',type=float,nargs='+',default=[0.05,0.1,0.15,0.2,0.25,0.35,0.5])
    parser.add_argument('--output',default='reports/road_images/improvement/baseline_settings')
    args=parser.parse_args()
    evaluate(BASE/args.checkpoint,BASE/args.dataset,args.sizes,BASE/args.output,args.split,args.thresholds)
