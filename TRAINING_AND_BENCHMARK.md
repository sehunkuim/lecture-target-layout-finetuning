# PP-DocLayout_plus-L 파인튜닝: 학습 방식 · Loss/Metric · Baseline

강의자료 도메인으로 레이아웃 탐지 모델을 파인튜닝하기 위한 기준 문서.
"원본이 어떻게 학습됐나 → loss/metric 정의 → 예상효과 → baseline 측정"을 정리한다.

---

## 1. 원본 모델은 어떻게 학습되었나

| 항목 | 내용 | 출처 |
|------|------|------|
| 아키텍처 | **RT-DETR-L** (DETR 계열, end-to-end, NMS-free) | README, config.json `arch: DETR` |
| 클래스 | 20개 (paragraph_title … reference_content) | inference.yml `label_list` |
| 사전학습 가중치 | `PP-DocLayout_plus-L_pretrained.pdparams` | PaddleX 모듈 config |
| 학습 프레임워크 | PaddleX → PaddleDetection(ppdet) 플러그인 | repo_manager |
| epochs / lr | 100 / 1e-4 (AdamW), warmup 100 steps | 모듈 config `Train:` |
| batch | 1/GPU × 4 GPU | 모듈 config |
| 평가 metric | **COCO mAP** | config.json `metric: COCO` |
| 학습 데이터 | 자체 구축셋: 논문·잡지·신문·책·시험지·고서·연구보고서·**PPT** (중·영문) | README |
| 보고 성능 | 자체 평가셋에서 mAP(0.5) = **83.2%** | README |

**RT-DETR 구조 요약**: Backbone(HGNetV2) → Hybrid Encoder(멀티스케일 특징 융합) →
Transformer Decoder(object query 300개) → 각 query가 (클래스, bbox) 직접 예측.
Anchor·NMS가 없고 **Hungarian 이분매칭**으로 GT-예측을 1:1 배정해 학습.

> 주의: 원본 학습셋에 PPT(슬라이드)가 포함돼 있지만, **한국어 강의 슬라이드 특유의 스타일**
> (큰 폰트, 도식 위주, 컬러 배경)은 커버가 약하다 → 아래 baseline에서 image/figure_title 등이 낮음.

---

## 2. Loss 정의 (RT-DETR set-prediction loss)

예측 300개와 GT를 **Hungarian matching** 으로 배정한 뒤, 매칭쌍에 대해 손실 계산.

**매칭 비용 (cost)** = `λ_cls·focal_cost + λ_L1·‖b̂−b‖₁ + λ_giou·(1−GIoU)`

**최종 Loss** = 분류 + 박스회귀, 디코더 6개 레이어 전부에 보조손실(aux) 부여:

| 손실 | 함수 | 기본 가중치 | 역할 |
|------|------|-----------|------|
| 분류 | **VariFocal Loss (VFL)** | 1.0 | IoU-aware 클래스 분류 |
| 박스 L1 | L1 | 5.0 | 좌표 회귀 |
| 박스 GIoU | GIoU loss | 2.0 | 겹침/형태 정합 |

추가로 **CDN(Contrastive Denoising)**: GT에 노이즈를 준 보조 쿼리로 수렴 가속.
→ 파인튜닝 시 이 loss 구성은 **그대로 유지**(사전학습과 정렬). 우리가 바꾸는 건 데이터·lr·epochs 뿐.

---

## 3. Metric 정의

평가는 **COCO 프로토콜(pycocotools)** 로 통일. baseline·파인튜닝 후 동일하게 적용.

| 지표 | 의미 | 비고 |
|------|------|------|
| **mAP@[.5:.95]** | 주 지표. IoU 0.5~0.95(0.05 간격) 평균 AP | 헤드라인 |
| AP@.50 / AP@.75 | 느슨/엄격 IoU 기준 | 위치정밀도 분리 확인 |
| per-class AP | 클래스별 AP@[.5:.95] | 약한 클래스 진단 |
| AR@100 | 이미지당 최대 100예측 기준 recall | 누락 여부 |

**예측 설정(고정 프로토콜)**: `threshold=0.05`, `layout_nms=True`, `merge_mode=union`.
- `merge=union` 필수: `large`는 중첩된 작은 박스를 거대 `content`로 흡수해 슬라이드에서 text를 통째로 놓침
  (이 설정 실수로 baseline이 0.225까지 떨어졌다가, union으로 교정 후 0.696).

---

## 4. Baseline (파인튜닝 前 현재 모델)

- GT: 검토 완료된 **194장**(Label Studio 제출본) → image 단위 **8:2 분할** (seed=42)
  → train 155 / **val 39** (val GT 박스 ~250개)
- 측정: 현재 PP-DocLayout_plus-L 을 val 39장에 대해 위 프로토콜로 평가.

| 지표 | 값 |
|------|-----|
| **mAP@[.5:.95]** | **0.696** |
| AP@.50 | 0.740 |
| AP@.75 | 0.702 |
| AR@100 | 0.857 |

**per-class AP@[.5:.95] (gt_boxes)** — 약한 클래스가 파인튜닝 타깃:

| 클래스 | AP | GT수 | | 클래스 | AP | GT수 |
|--------|-----|----|---|--------|-----|----|
| footer | 1.000 | 21 | | text | 0.716 | 72 |
| number | 1.000 | 7 | | header | 0.771 | 30 |
| table | 0.956 | 4 | | doc_title | 0.785 | 7 |
| formula | 0.799 | 31 | | **image** | **0.347** | 18 |
| paragraph_title | 0.782 | 32 | | **algorithm** | **0.323** | 11 |
| chart | 0.745 | 3 | | **figure_title** | **0.127** | 3 |

→ **개선 여지가 큰 곳**: `image`(0.35), `algorithm`(0.32), `figure_title`(0.13).
강의 슬라이드의 그림/도식/캡션을 잘 못 잡는 것. 이게 파인튜닝의 핵심 타깃.

산출물: `outputs/benchmark/metrics_baseline.json`, `gt_all/train/val.json`, `split.json`.

---

## 5. 파인튜닝 예상효과 & 리스크

**기대**
- 약한 클래스(image/algorithm/figure_title) 위주로 도메인 적응 → mAP 상승.
- 현실적 목표: val mAP **0.70 → 0.78~0.85** 수준 (단, val 39장이라 노이즈 큼).

**리스크 / 대응**
- **소규모 데이터(train 155장)** → 과적합·기존지식 망각(catastrophic forgetting).
  - 낮은 lr(1e-4 이하), 짧은 epochs(20~50), backbone 동결 또는 작은 lr, 강한 augmentation.
  - 사전학습 가중치에서 시작(scratch 금지).
- **클래스 불균형**: figure_title·chart·table 등 GT 수 한 자리 → per-class AP 신뢰도 낮음.
  헤드라인 mAP 위주로 판단, 약한 클래스는 데이터 더 모으는 게 정답.
- **val이 작음(39장)**: 단일 숫자에 일희일비 금지. 가능하면 검토 데이터 늘려 val 확대.

**비교 방법(파인튜닝 후)**: 동일 val·동일 프로토콜로
```bash
python source/benchmark_baseline.py --reuse-split \
    --pred-model output/best_model/inference --tag finetuned
# metrics_baseline.json vs metrics_finetuned.json 비교
```

---

## 6. 다음 단계 (학습 실행 전 준비물)

1. **PaddleDetection 플러그인 설치** (현재 미설치): `paddlex --install PaddleDetection`
2. GT(COCO) → PaddleX 레이아웃 학습 디렉토리 포맷으로 변환 (train/val).
3. 학습 config 작성: 사전학습 가중치 로드, lr/epochs/aug 설정 (위 리스크 반영).
4. 학습 → `--reuse-split` 로 동일 val 평가 → baseline과 비교.

> 참고: 이미 검토한 194장은 GT로 확정. 남은 미검토분을 더 라벨링하려면 `build_dataset.py`
> (이제 `merge=union` 기본값)로 프리라벨 재생성하면 슬라이드 박스가 제대로 깔린다.
