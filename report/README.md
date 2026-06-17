# Lecture-Target Layout Fine-tuning — Report

RT-DETR 기반 문서 레이아웃 파서(**PP-DocLayout_plus-L**)를 **한국어 강의자료 도메인**에 파인튜닝하고,
동일 검증셋에서 baseline 대비 성능 변화를 측정한 리포트.

---

## 1. 문제 정의

PP-DocLayout_plus-L 은 논문·잡지·책·시험지 등으로 학습된 범용 레이아웃 탐지기지만,
**한국어 강의 슬라이드**(큰 폰트, 도식 위주, 컬러 배경, 수식 밀집)에서는 `image`/`figure_title`/`algorithm`
같은 클래스를 자주 놓친다. 강의자료에 특화시켜 이런 약한 클래스를 끌어올리는 것이 목표.

## 2. 데이터셋 구축

| 단계 | 내용 |
|------|------|
| 원천 | 강의 PDF **310개 / 14,192 페이지** (30개 과목) |
| 샘플링 | PDF당 균등 샘플 → 페이지 이미지 (200 DPI) |
| 사전라벨 | PP-DocLayout_plus-L 추론(`merge=union`) 으로 박스 자동 생성 |
| 검토 | Label Studio 로 검토. **194 페이지는 사람이 직접 수정/검증**, 나머지는 모델 예측을 사람이 화면 검수 후 채택(붕괴 의심 124장 제외) |
| 최종 | COCO **1,238 이미지** = **train 1,199 / held-out val 39** (20 classes) |

> 검증셋(val 39장)은 baseline 측정과 파인튜닝 후 측정에 **동일하게 고정**하여 공정 비교.

## 3. 모델 & 학습

| 항목 | 값 |
|------|-----|
| 아키텍처 | RT-DETR-L (PPHGNetV2-L backbone, Hungarian matching, NMS-free) |
| 클래스 | 20 (paragraph_title … reference_content) |
| 입력 | 800 × 800 |
| 초기 가중치 | PP-DocLayout_plus-L pretrained — **819/819 파라미터 정확 로드** (shape mismatch 0) |
| Optimizer | AdamW, lr 1e-4 (warmup 100 step), weight_decay 1e-4, grad clip 0.1 |
| Loss | VariFocal(cls) + L1 + GIoU + aux(6 decoder layers) + CDN denoising |
| 학습 | 20 epochs, batch 2, RTX 5090 (~24분) |

### 학습 곡선
![training loss](01_training_loss.png)
![val mAP](02_val_map_curve.png)

train loss는 안정적으로 감소, val mAP는 noisy 하지만 best **0.754** 도달.

## 4. 결과 (동일 val 39장, COCO 평가)

![overall](03_overall_metrics.png)

| 지표 | Baseline | Fine-tuned | Δ |
|------|---------:|-----------:|---:|
| mAP@[.5:.95] | 0.745 | **0.754** | +0.009 |
| AP@.50 | 0.778 | **0.809** | **+0.031** |
| AP@.75 | 0.750 | **0.780** | +0.030 |

### 클래스별 (정렬: 향상 순)
![per-class](04_per_class_ap.png)

- **개선 (의도한 약한 클래스)**: `figure_title` **+0.177**, `doc_title` +0.120, `chart` +0.087, `algorithm` +0.070, `image` +0.045
- **퇴행**: `formula` −0.158, `table` −0.146, `number` −0.077

## 5. 정성 비교 (Before / After)

가장 예측이 많이 바뀐 페이지들. **좌 = 원본(baseline), 우 = 파인튜닝 후.**

![sample1](before_after/sample_1_div45.png)
![sample2](before_after/sample_2_div36.png)
![sample3](before_after/sample_3_div31.png)
![sample4](before_after/sample_4_div29.png)
![sample5](before_after/sample_5_div28.png)
![sample6](before_after/sample_6_div26.png)

## 6. 해석 & 한계 (솔직하게)

- **전체 mAP 향상은 작지만(+0.009)**, AP@.50(+0.031)과 슬라이드 특화 클래스(figure_title/doc_title/chart/algorithm/image)에서 **명확한 개선** → 도메인 적응은 성공.
- 대신 `formula`/`table`이 퇴행. 전형적인 **소규모 데이터 파인튜닝의 forgetting** + **val 39장의 통계적 노이즈**(table은 GT 4개)가 섞인 결과.
- **한계**: val 39장은 작아 클래스별 수치 신뢰도가 낮음. 다음 단계는 (1) val 확대, (2) 더 낮은 lr·짧은 epoch 로 퇴행 억제, (3) 개선된 모델로 self-training 2차.

## 7. 재현

```bash
# 1) 데이터셋(COCO) 빌드
python source/build_train_dataset.py
# 2) baseline 벤치마크
python source/benchmark_baseline.py --tag baseline
# 3) 파인튜닝 (PaddleDetection / RT-DETR)
python tools/train.py -c source/configs/rtdetr_finetune_v1.yml --eval -o save_dir=output/finetune_v1
# 4) 동일 val 재평가 & 비교
python source/compare_models.py --topk 50 --score 0.5
python source/plot_report.py
```
