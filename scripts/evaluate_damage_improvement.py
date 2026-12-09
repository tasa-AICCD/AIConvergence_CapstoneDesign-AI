"""4종 노면 결함의 검증 점수 선택과 고정 조건 최종 평가 기능."""
import argparse
import json
import os
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR',str(BASE/'.tools/ultralytics'))
os.environ.setdefault('YOLO_AUTOINSTALL','false')
from evaluate_pothole_settings import score_records, label_path

NAMES=['pothole','longitudinal_crack','transverse_crack','alligator_crack']


def score_classes(records,threshold):
    """클래스별 일대일 IoU 매칭과 전체 지표 집계 기능."""
    result={}
    for category,name in enumerate(NAMES):
        rows=[]
        for row in records:
            rows.append({'truth':[b for c,b in zip(row['truth_classes'],row['truth']) if c==category],
                         'boxes':[b for c,b in zip(row['classes'],row['boxes']) if c==category],
                         'scores':[s for c,s in zip(row['classes'],row['scores']) if c==category]})
        result[name]=score_records(rows,threshold)
    tp=sum(r['tp'] for r in result.values())
    fp=sum(r['fp'] for r in result.values())
    fn=sum(r['fn'] for r in result.values())
    p=tp/max(1,tp+fp)
    r=tp/max(1,tp+fn)
    return {'threshold':threshold,'classes':result,'micro_precision':p,'micro_recall':r,
            'macro_f1':sum(x['f1'] for x in result.values())/len(result),
            'micro_f1':2*p*r/max(1e-12,p+r)}


def main():
    """검증으로 표시 점수를 고정하고 테스트는 그 조건만 평가하는 기능."""
    from ultralytics import YOLO
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--dataset',default='data/road_images/rdd_india_damage')
    parser.add_argument('--output',required=True)
    parser.add_argument('--split',choices=['val','test'],default='val')
    parser.add_argument('--threshold',type=float)
    parser.add_argument('--with-ap',action='store_true')
    parser.add_argument('--min-precision',type=float)
    args=parser.parse_args()
    if args.split=='test' and args.threshold is None:
        raise ValueError('Freeze threshold on validation before test evaluation')
    data=BASE/args.dataset
    out=BASE/args.output
    out.mkdir(parents=True,exist_ok=True)
    result_file=out/f'{args.split}_summary.json'
    if result_file.exists():
        raise FileExistsError('Evaluation exists; inspect before repeating')
    model=YOLO(str(BASE/args.checkpoint))
    records=[]
    for index,result in enumerate(model.predict(source=str(data/f'{args.split}.txt'),
            imgsz=640,batch=4,device=0,conf=.01,iou=.7,stream=True,verbose=False),1):
        h,w=result.orig_shape
        truth=[]
        truth_classes=[]
        for line in label_path(data,args.split,result.path).read_text().splitlines():
            category,x,y,bw,bh=map(float,line.split())
            truth_classes.append(int(category))
            truth.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
        records.append({'image':Path(result.path).name,'truth':truth,'truth_classes':truth_classes,
                        'classes':[int(c) for c in result.boxes.cls.cpu().tolist()],
                        'boxes':result.boxes.xyxy.cpu().tolist(),'scores':result.boxes.conf.cpu().tolist()})
        if index%500==0:
            print('Evaluated',index,flush=True)
    (out/f'{args.split}_predictions.json').write_text(json.dumps(records),encoding='utf-8')
    thresholds=[args.threshold] if args.threshold is not None else [.1,.15,.2,.25,.3,.4,.5]
    points=[score_classes(records,t) for t in thresholds]
    eligible=points if args.min_precision is None else [r for r in points if r['micro_precision']>=args.min_precision]
    selected=max(eligible or points,key=lambda x:x['macro_f1'])
    receipt={'split':args.split,'images':len(records),'matching_iou':.5,'imgsz':640,
             'selection':('Validation maximum macro F1; precision/recall tradeoff retained' if args.min_precision is None else f'Validation macro F1 among micro precision >= {args.min_precision}; macro F1 fallback') if args.split=='val' else 'Frozen validation threshold; no test tuning',
             'operating_points':points,'selected':selected,'checkpoint':args.checkpoint}
    if args.with_ap:
        # AP와 고정 표시 점수 지표를 구분해 기록하는 구성.
        metrics=model.val(data=str(data/'dataset.yaml'),split=args.split,imgsz=640,batch=8,
                          device=0,workers=0,plots=False,conf=.001,
                          project=str(BASE/'models/improvement/evaluation'),
                          name=out.name+'_'+args.split,exist_ok=False,verbose=False)
        receipt['ap_metrics']={k:float(v) for k,v in metrics.results_dict.items()}
        receipt['per_class_map50']={NAMES[int(category)]:float(value)
                                    for category,value in zip(metrics.box.ap_class_index,metrics.box.ap50)}
        receipt['per_class_map50_95']={NAMES[i]:float(value) for i,value in enumerate(metrics.box.maps)}
    result_file.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps({'split':args.split,'selected':selected}),flush=True)


if __name__=='__main__':
    main()
