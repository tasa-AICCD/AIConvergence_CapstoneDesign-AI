"""RT-DETR-L GPU 연산 점검 및 --train 옵션의 전체 비교 학습 기능."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
os.environ['YOLO_CONFIG_DIR'] = str(BASE / '.tools/ultralytics')
import torch
from ultralytics import RTDETR, settings

OUT = BASE / 'reports/road_images/comparison'


class FeasibilityComplete(Exception):
    """두 배치 GPU 연산 점검의 정상 종료 신호."""
    pass


def main():
    """동일 공간 분할의 비교 설정 저장과 RT-DETR 실행 모드 선택 기능."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    settings.update({'sync': False, 'tensorboard': False, 'mlflow': False,
                     'wandb': False, 'clearml': False, 'comet': False})
    pretrained = BASE / 'models/rtdetr/rtdetr-l.pt'
    model = RTDETR(str(pretrained))
    model_path = BASE / 'data/road_images/pothole_spatial/dataset.yaml'
    source = BASE / 'reports/road_images/spatial_training/preparation.json'
    protocol = {'model': 'RT-DETR-L', 'design': 'CNN backbone + Transformer encoder/decoder detector',
                'pretrained_sha256': hashlib.sha256(pretrained.read_bytes()).hexdigest(),
                'dataset_preparation_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'counts': json.loads(source.read_text(encoding='utf-8'))['counts'],
                'seed': 42, 'imgsz': 640, 'epochs': 10, 'patience': 5,
                'optimizer': 'AdamW', 'lr0': 0.001, 'batch': 2, 'nominal_batch': 64,
                'workers': 0, 'amp': False, 'deterministic': False,
                'selection': 'Fixed settings before training; best validation mAP50-95 checkpoint',
                'test_policy': 'No test evaluation during feasibility or model configuration',
                'differences_from_yolo': ['Larger model capacity and pretrained architecture',
                    'Microbatch 2 instead of 8 due to 6 GiB VRAM; same nominal accumulation target 64',
                    'Deformable attention CUDA backward cannot guarantee determinism',
                    'Detection loss, query matching, model-specific augmentation and postprocessing differ'],
                'environment': {name: importlib.metadata.version(name) for name in ('torch', 'torchvision', 'ultralytics')}}
    (OUT / 'rtdetr_protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    options = dict(data=str(model_path), epochs=10, patience=5, imgsz=640, batch=2,
                   device=0, workers=0, seed=42, deterministic=False, optimizer='AdamW',
                   lr0=0.001, mosaic=0.0, close_mosaic=0, amp=False, cache=False,
                   plots=False, save=True, verbose=False, nbs=64,
                   project=str(BASE / 'models/rtdetr'))
    if args.train:
        def write_status(value):
            """진행 상태를 임시 파일 후 교체 방식으로 저장하는 기능."""
            value['updated_utc'] = datetime.now(timezone.utc).isoformat()
            temporary = OUT / 'rtdetr_training_status.tmp'
            temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(OUT / 'rtdetr_training_status.json')

        def record_epoch(trainer):
            """에포크 종료 시 검증 지표와 완료 수량 기록 기능."""
            write_status({'status': 'running', 'completed_epochs': trainer.epoch+1,
                          'max_epochs': trainer.epochs,
                          'validation_metrics': {key: float(value) for key, value in trainer.metrics.items()},
                          'run_directory': str(trainer.save_dir)})

        model.add_callback('on_fit_epoch_end', record_epoch)
        write_status({'status': 'starting', 'completed_epochs': 0, 'max_epochs': 10})
        try:
            model.train(**options, name='comparison_training', exist_ok=False)
            results = {}
            for name, directory in [('YOLO11n', BASE / 'models/pothole_spatial/baseline_serial'),
                                     ('RT-DETR-L', Path(model.trainer.save_dir))]:
                with (directory / 'results.csv').open(encoding='utf-8-sig') as handle:
                    history = list(csv.DictReader(handle))
                best = max(history, key=lambda row: float(row['metrics/mAP50-95(B)']))
                results[name] = {'best_validation_epoch': int(best['epoch']),
                    'completed_epochs': len(history), 'training_elapsed_seconds': float(history[-1]['time']),
                    'validation_metrics': {key: float(value) for key, value in best.items() if key.startswith('metrics/')},
                    'checkpoint': str(directory / 'weights/best.pt')}
            (OUT / 'validation_model_comparison.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
            write_status({'status': 'completed', 'completed_epochs': model.trainer.epoch+1,
                          'comparison': results, 'test_evaluated': False})
        except Exception as error:
            write_status({'status': 'failed', 'error': repr(error)})
            raise
        return

    # 학습 사진만 사용하는 두 배치 연산 점검, 성능 평가와 분리.
    preparation = json.loads(source.read_text(encoding='utf-8'))
    training = [row for row in preparation['selected'] if row['split'] == 'train']
    chosen = [row for row in training if row['target_boxes']][:8]
    chosen += [row for row in training if not row['target_boxes']][:8]
    listing = OUT / 'smoke_train.txt'
    listing.write_text('\n'.join((BASE / 'data/road_images/pothole_spatial/images/train' / row['image']).as_posix()
                                 for row in chosen), encoding='utf-8')
    dataset = OUT / 'smoke_dataset.yaml'
    dataset.write_text(f'path: {BASE.as_posix()}\ntrain: {listing.as_posix()}\nval: {listing.as_posix()}\nnames:\n  0: asphalt_pothole\n', encoding='utf-8')
    receipt = {'purpose': 'GPU forward/backward/optimizer feasibility only', 'completed_batches': 0,
               'training_image_n': len(chosen), 'test_evaluated': False, 'validation_evaluated': False}
    original = {}

    def remember(trainer):
        """가중치 갱신 확인을 위한 학습 전 매개변수 보관 기능."""
        parameter = next(p for p in trainer.model.parameters() if p.requires_grad)
        original['parameter'] = parameter.detach().clone()

    def finish(trainer):
        """손실 유효성·가중치 변화·GPU 메모리 확인 후 점검 종료 기능."""
        receipt['completed_batches'] += 1
        losses = trainer.loss_items
        if isinstance(losses, dict):
            losses = torch.cat([value.detach().reshape(-1) for value in losses.values()])
        receipt['last_losses'] = losses.detach().cpu().tolist()
        if receipt['completed_batches'] >= 2:
            parameter = next(p for p in trainer.model.parameters() if p.requires_grad)
            receipt['optimizer_changed_parameter'] = bool(torch.any(original['parameter'] != parameter.detach()).item())
            receipt['finite_loss'] = bool(torch.isfinite(losses).all().item())
            receipt['trainable_parameters'] = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
            receipt['gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            raise FeasibilityComplete()

    model.add_callback('on_train_start', remember)
    model.add_callback('on_train_batch_end', finish)
    options.update(data=str(dataset), epochs=1, nbs=2, warmup_epochs=0,
                   val=False, save=False, name='gpu_feasibility', exist_ok=True)
    try:
        model.train(**options)
    except FeasibilityComplete:
        receipt['status'] = 'completed'
    except Exception as error:
        receipt['status'] = 'failed'
        receipt['error'] = repr(error)
        raise
    finally:
        (OUT / 'rtdetr_feasibility.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
