"""공간 분할 자료로 YOLO11n GPU 학습과 최종 평가를 실행하는 기능."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
os.environ['YOLO_CONFIG_DIR'] = str(BASE / '.tools/ultralytics')
import torch
from ultralytics import YOLO, settings


def main():
    """고정 설정 학습, 검증 최적 가중치 선택, 최종 평가 기록 기능."""
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for expanded training')
    settings.update({'sync': False, 'tensorboard': False, 'mlflow': False,
                     'wandb': False, 'clearml': False, 'comet': False})
    report = BASE / 'reports/road_images/spatial_training'
    preparation = json.loads((report / 'preparation.json').read_text(encoding='utf-8'))
    pretrained = BASE / 'models/pothole_pilot/yolo11n.pt'
    protocol = {'model': 'YOLO11n', 'initialization': 'Original pretrained weights, not pilot checkpoint',
                'pretrained_sha256': hashlib.sha256(pretrained.read_bytes()).hexdigest(),
                'preparation_sha256': hashlib.sha256((report / 'preparation.json').read_bytes()).hexdigest(),
                'epochs': 10, 'patience': 5, 'batch': 8, 'imgsz': 640, 'seed': 42, 'workers': 0,
                'gpu': torch.cuda.get_device_name(0), 'counts': preparation['counts'],
                'selection': 'Validation fitness checkpoint; test evaluated once after training',
                'environment': {p: importlib.metadata.version(p) for p in ('torch', 'torchvision', 'ultralytics')}}
    (report / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    run = BASE / 'models/pothole_spatial/baseline_serial'
    YOLO(str(pretrained)).train(data=str(BASE / 'data/road_images/pothole_spatial/dataset.yaml'),
        epochs=10, patience=5, imgsz=640, batch=8, device=0, workers=0, seed=42,
        deterministic=True, optimizer='AdamW', lr0=0.001, mosaic=0.0, close_mosaic=0,
        amp=False, cache=False, project=str(run.parent), name=run.name, exist_ok=False,
        plots=True, save=True, verbose=False)
    best = YOLO(str(run / 'weights/best.pt'))
    metrics = best.val(data=str(BASE / 'data/road_images/pothole_spatial/dataset.yaml'),
        split='test', imgsz=640, batch=8, device=0, workers=0, plots=True,
        project=str(run.parent), name='heldout_test', exist_ok=False)
    results = {'test_metrics': metrics.results_dict, 'checkpoint': str((run / 'weights/best.pt').relative_to(BASE)),
               'protocol': protocol}
    (report / 'result.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
