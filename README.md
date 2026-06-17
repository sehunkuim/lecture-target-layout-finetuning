# Lecture-Target Layout Fine-tuning

문서 레이아웃 탐지기 **PP-DocLayout_plus-L** (RT-DETR-L) 를 **한국어 강의자료 도메인**에 파인튜닝한 프로젝트.
14k 페이지 강의 PDF에서 모델-보조 라벨링으로 COCO 데이터셋을 구축하고, 동일 검증셋에서 baseline 대비 성능을 측정·비교한다.

## TL;DR

| | Baseline | Fine-tuned | Δ |
|------|---------:|-----------:|---:|
| mAP@[.5:.95] | 0.745 | **0.754** | +0.009 |
| AP@.50 | 0.778 | **0.809** | **+0.031** |

슬라이드 특화 약한 클래스에서 뚜렷한 향상: `figure_title` **+0.177**, `doc_title` +0.120, `chart` +0.087, `algorithm` +0.070, `image` +0.045.
(동일 held-out val 39장, COCO 평가) → 자세한 분석/그래프/정성비교: **[report/README.md](report/README.md)**

## Results

| Overall metrics | Per-class AP (Δ) |
|---|---|
| ![overall](report/03_overall_metrics.png) | ![per-class](report/04_per_class_ap.png) |

| Training loss | Validation mAP |
|---|---|
| ![loss](report/01_training_loss.png) | ![val mAP](report/02_val_map_curve.png) |

### Before / After (좌: baseline · 우: fine-tuned)
가장 예측이 많이 바뀐 페이지들:

![sample1](report/before_after/sample_1_div45.png)
![sample2](report/before_after/sample_2_div36.png)

## 구성

```
source/
  build_dataset.py          # PDF → 페이지 렌더 + 사전라벨(Label Studio) 데이터셋
  serve_images.py           # 검토용 CORS 이미지 서버
  build_train_dataset.py    # 검토완료 라벨 → PaddleX/COCO 학습셋 (train/val)
  benchmark_baseline.py     # 현재 모델 baseline mAP 측정 (COCO)
  configs/rtdetr_finetune_v1.yml   # RT-DETR-L 파인튜닝 config (800입력, 20cls)
  train_layout.py           # PaddleX 학습 런처
  compare_models.py         # 원본 vs 파인튜닝 예측 비교(좌/우 합성)
  plot_report.py            # 학습 로그 → 리포트 그래프
report/                     # 그래프 + Before/After 정성비교 + 리포트
outputs/benchmark/          # GT split, baseline metrics (JSON)
TRAINING_AND_BENCHMARK.md   # 원본 학습방식 · loss/metric 정의 · baseline
REVIEW_GUIDE.md             # Label Studio 검토 가이드
```

## 모델 / 학습 요약

- RT-DETR-L (PPHGNetV2-L), 20 classes, 800×800, NMS-free (Hungarian matching)
- 사전학습 가중치 819/819 정확 로드 → 진짜 파인튜닝 (scratch 아님)
- AdamW lr 1e-4, 20 epochs, VariFocal+L1+GIoU(+aux+CDN) loss, RTX 5090

데이터셋(이미지/PDF), 모델 가중치(`*.pdparams`)는 용량 문제로 저장소에서 제외(.gitignore). 재현 절차는 [report/README.md](report/README.md#7-재현) 참고.

## License / Base model
Base model: PaddleOCR / PaddleX **PP-DocLayout_plus-L** (Apache-2.0). 본 저장소는 학습/평가 파이프라인 소스와 리포트만 포함.
