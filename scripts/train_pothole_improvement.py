"""일반 촬영 도로 사진으로 YOLO11n을 추가 학습하고 검증 기록을 남기는 기능."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR',str(BASE/'.tools/ultralytics'))
os.environ.setdefault('YOLO_AUTOINSTALL','false')
import torch
from ultralytics import YOLO, settings


def main():
    """기준 가중치 보존, 독립 실행 디렉터리 학습, 검증 최적 모델 저장 기능."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--checkpoint',default='models/pothole_spatial/baseline_serial/weights/best.pt')
    parser.add_argument('--name',required=True)
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--lr0',type=float,default=0.0005)
    parser.add_argument('--warmup-epochs',type=float,default=3.0)
    parser.add_argument('--patience',type=int,default=3)
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this training run')
    dataset=BASE/args.dataset
    checkpoint=BASE/args.checkpoint
    report=BASE/'reports/road_images/improvement'/args.name
    report.mkdir(parents=True,exist_ok=True)
    if (BASE/'models/improvement'/args.name).exists():
        raise FileExistsError('Training run exists; use a new name')
    settings.update({'sync':False,'tensorboard':False,'mlflow':False,'wandb':False,'clearml':False,'comet':False})
    protocol={'dataset':args.dataset,'initial_checkpoint':args.checkpoint,
              'dataset_yaml_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),
              'environment':{name:importlib.metadata.version(name) for name in ('torch','torchvision','ultralytics')},
              'initial_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'epochs':args.epochs,'imgsz':640,'batch':args.batch,'workers':0,'seed':42,
              'optimizer':'AdamW','lr0':args.lr0,'mosaic':0.2,'close_mosaic':2,
              'warmup_epochs':args.warmup_epochs,'patience':args.patience,
              'degrees':3.0,'translate':0.05,'scale':0.3,'perspective':0.0002,'fliplr':0.5,
              'selection':'Validation fitness checkpoint; no held-out test used for selection',
              'note':'Initial improvement experiment, not a claim of convergence or universal robustness.'}
    (report/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    model=YOLO(str(checkpoint))

    def record(trainer):
        """학습 진행과 검증 수치를 외부 조회용 JSON에 기록하는 기능."""
        status={'completed_epochs':min(trainer.epoch+1,args.epochs),'planned_epochs':args.epochs,
                'metrics':{k:float(v) for k,v in trainer.metrics.items()}}
        (report/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')

    model.add_callback('on_fit_epoch_end',record)
    model.train(data=str(dataset),epochs=args.epochs,patience=args.patience,imgsz=640,batch=args.batch,
        warmup_epochs=args.warmup_epochs,
        device=0,workers=0,seed=42,deterministic=True,optimizer='AdamW',lr0=args.lr0,
        mosaic=0.2,close_mosaic=2,degrees=3.0,translate=0.05,scale=0.3,perspective=0.0002,
        fliplr=0.5,amp=False,cache=False,plots=True,save=True,
        project=str(BASE/'models/improvement'),name=args.name,exist_ok=False,verbose=False)
    best=Path(model.trainer.best)
    result={'checkpoint':best.relative_to(BASE).as_posix(),
            'sha256':hashlib.sha256(best.read_bytes()).hexdigest(),'test_evaluated':False,
            'validation_metrics':{k:float(v) for k,v in model.trainer.metrics.items()}}
    (report/'training_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
