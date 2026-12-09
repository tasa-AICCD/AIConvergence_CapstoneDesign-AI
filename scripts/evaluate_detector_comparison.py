"""RT-DETR 최종 평가와 두 탐지 모델의 동일 사진 처리 시간 비교 기능."""
import json
import os
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
os.environ['YOLO_CONFIG_DIR'] = str(BASE / '.tools/ultralytics')
import torch
from ultralytics import YOLO, RTDETR

OUT = BASE / 'reports/road_images/comparison'


def main():
    """평가 지표·매개변수 수·추론 시간을 모아 최종 비교 보고서 생성 기능."""
    checkpoints = {'YOLO11n': BASE / 'models/pothole_spatial/baseline_serial/weights/best.pt',
                   'RT-DETR-L': BASE / 'models/rtdetr/comparison_training/weights/best.pt'}
    result_path = OUT / 'final_detector_comparison.json'
    if result_path.exists():
        raise FileExistsError('Final comparison already exists; inspect before repeating held-out evaluation')
    validation = json.loads((OUT / 'validation_model_comparison.json').read_text(encoding='utf-8'))
    yolo_test = json.loads((BASE / 'reports/road_images/spatial_training/result.json').read_text(encoding='utf-8'))['test_metrics']
    model = RTDETR(str(checkpoints['RT-DETR-L']))
    metrics = model.val(data=str(BASE / 'data/road_images/pothole_spatial/dataset.yaml'), split='test',
                        imgsz=640, batch=8, device=0, workers=0, plots=True,
                        project=str(BASE / 'models/rtdetr'), name='heldout_test', exist_ok=False)
    result = {'validation': validation, 'test': {'YOLO11n': yolo_test, 'RT-DETR-L': metrics.results_dict},
              'test_protocol': {'images': 2126, 'imgsz': 640, 'batch': 8, 'workers': 0,
                                'model_selection': 'Best validation checkpoint fixed before this evaluation'},
              'latency_protocol': {'split': 'validation', 'images': 32, 'batch': 1, 'warmup': 5,
                                   'includes': 'Local file loading, preprocessing, GPU inference and postprocessing, CUDA synchronized',
                                   'conf': 0.25, 'imgsz': 640, 'device': 'RTX 2060'},
              'models': {}, 'latency': {}}
    # 처리 시간 측정 전 최종 평가 원자료 저장.
    (OUT / 'heldout_detector_metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    del model
    torch.cuda.empty_cache()
    files = (BASE / 'data/road_images/pothole_spatial/val.txt').read_text(encoding='utf-8').splitlines()[:32]
    for name, constructor in [('YOLO11n', YOLO), ('RT-DETR-L', RTDETR)]:
        model = constructor(str(checkpoints[name]))
        result['models'][name] = {'parameters_on_load': sum(p.numel() for p in model.model.parameters()),
                                  'checkpoint_bytes': checkpoints[name].stat().st_size}
        for _ in range(5):
            model.predict(source=files[0], imgsz=640, conf=0.25, device=0, verbose=False)
        durations = []
        for path in files:
            torch.cuda.synchronize()
            start = time.perf_counter()
            model.predict(source=path, imgsz=640, conf=0.25, device=0, verbose=False)
            torch.cuda.synchronize()
            durations.append((time.perf_counter()-start)*1000)
        ordered = sorted(durations)
        result['latency'][name] = {'mean_ms': sum(durations)/len(durations),
                                  'p95_nearest_rank_ms': ordered[30], 'samples_ms': durations,
                                  'images': [Path(p).name for p in files]}
        if name == 'RT-DETR-L':
            # 최종 평가 결과 대신 기존 검증 오류 목록에서 예시 선택.
            errors = json.loads((OUT / 'validation_errors.json').read_text(encoding='utf-8'))['records']
            chosen = sorted([r for r in errors if r['fn']], key=lambda r: (-r['fn'], r['image']))[:2]
            paths = [str(BASE / 'data/road_images/pothole_spatial/images/val' / r['image']) for r in chosen]
            for index, prediction in enumerate(model.predict(source=paths, imgsz=640, conf=0.25, device=0, verbose=False), 1):
                prediction.save(filename=str(OUT / f'rtdetr_validation_example_{index}.jpg'))
        del model
        torch.cuda.empty_cache()
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# 도로파임 탐지 모델 비교 결과', '',
             '학습 13,056장, 검증 3,965장, 최종 평가 2,126장의 동일 공간 분할을 사용했다. 입력 크기 640, 사전학습 가중치에서 최대 10에포크 학습했으며, 두 모델 모두 검증 기준 최적 시점은 10에포크였다.', '',
             '| 항목 | YOLO11n | RT-DETR-L |', '| --- | ---: | ---: |']
    for label, key in [('최종 평가 Precision', 'metrics/precision(B)'), ('최종 평가 Recall', 'metrics/recall(B)'),
                       ('최종 평가 mAP@0.5', 'metrics/mAP50(B)'), ('최종 평가 mAP@0.5:0.95', 'metrics/mAP50-95(B)')]:
        lines.append(f"| {label} | {result['test']['YOLO11n'][key]:.4f} | {result['test']['RT-DETR-L'][key]:.4f} |")
    lines += [f"| 학습 시간(분) | {validation['YOLO11n']['training_elapsed_seconds']/60:.1f} | {validation['RT-DETR-L']['training_elapsed_seconds']/60:.1f} |",
              f"| 체크포인트의 매개변수 수 | {result['models']['YOLO11n']['parameters_on_load']:,} | {result['models']['RT-DETR-L']['parameters_on_load']:,} |",
              f"| 사진 1장 처리 평균(ms) | {result['latency']['YOLO11n']['mean_ms']:.1f} | {result['latency']['RT-DETR-L']['mean_ms']:.1f} |", '',
              '이번 고정 예산 실험에서는 YOLO11n을 웹 연결용 기준 모델로 선택할 근거가 있다. RT-DETR-L은 더 큰 모델이며 배치 크기, 손실·매칭 방식과 사전학습 구조도 달라 CNN과 Transformer 전체의 우열로 일반화할 수 없다. 두 모델 모두 10에포크에서 최적값을 기록했으므로 충분히 수렴한 최적 성능을 비교했다고 주장하지 않는다.', '',
              '단일 시드 결과다. 좌표 기반 격자·100m 제외 기준은 실제 도로 구간 독립성을 완전히 보장하지 않는다. 일반 휴대전화 사진이나 다른 파손 유형은 별도 검증이 필요하다. 최종 평가 자료는 이후 모델 튜닝에 재사용하지 않는다.', '',
              '추론 시간은 같은 검증 사진 32장, 배치 1, 5회 예열 후 GPU 동기화 상태에서 측정했다. 로컬 파일 읽기·전처리·탐지 후처리를 포함하며 HTTP 응답시간이나 서비스 동시접속 성능은 아니다. 모델별 순차 실행과 OS 파일 캐시·GPU 상태의 영향이 있어 소규모 참고 측정으로 해석한다.', '',
              '최종 수치와 측정 원자료는 `final_detector_comparison.json`, RT-DETR 검증 예시는 `rtdetr_validation_example_*.jpg`에 있다. 다음 작업은 선택한 YOLO11n을 사진 업로드 API와 결과 화면에 연결하는 것이다.']
    (OUT / '이미지모델_최종비교_결과.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps({'test': result['test'], 'latency': {k: v['mean_ms'] for k, v in result['latency'].items()}}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
