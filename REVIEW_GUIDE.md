# 레이아웃 사전라벨 검토 가이드

PP-DocLayout_plus-L 로 강의자료 PDF를 사전라벨링한 데이터셋입니다.
Label Studio에서 박스를 눈으로 검토·수정한 뒤 COCO로 내보내 파인튜닝에 씁니다.

## 산출물 위치 (`outputs/`)
| 경로 | 내용 |
|------|------|
| `images/<카테고리>/<pdf>_pNNN.png` | 렌더링된 페이지 이미지 (200 DPI) |
| `label_studio/tasks.json` | Label Studio import 파일 (예측 박스 포함) |
| `label_studio/label_config.xml` | 라벨링 인터페이스 (클래스 20개 + 색상) |
| `coco/instances_prelabel.json` | COCO 포맷 사전라벨 (백업/학습용) |
| `manifest.csv` | 페이지별 박스 수 (검토 진행 추적) |

## 검토 순서

### 1) Label Studio 실행
```bash
cd /home/sehun/project/layout_finetuning
bash source/run_label_studio.sh
```
→ 브라우저에서 http://localhost:8080 접속, 첫 실행 시 계정 생성(로컬, 아무 이메일/비번).

### 2) 프로젝트 생성 + 라벨 설정
1. **Create Project** → 이름 입력 (예: `lecture-layout`)
2. **Labeling Setup** 탭 → **Code** 보기로 전환 → `outputs/label_studio/label_config.xml` 내용 붙여넣기 → Save

### 3) 이미지 서버 실행 (이미지 표시용 — 필수)
Label Studio의 `local-files` 서빙은 버전마다 까다로워서, CORS 켜진 작은 이미지 서버를 쓴다.
**별도 터미널**에서 띄워두고 검토 내내 켜둔다:
```bash
cd /home/sehun/project/layout_finetuning
python source/serve_images.py        # http://localhost:8081 에서 outputs/images 서빙
```

### 4) 사전라벨 임포트
- 프로젝트 → **Import** → `outputs/label_studio/tasks_http.json` 업로드
  (← `tasks.json` 아님. `_http` 버전이 위 이미지 서버 URL을 가리킴)
- 각 페이지에 모델 예측 박스가 **Prediction** 으로 미리 올라온다.

> 이미지가 안 보이면: 이미지 서버(8081)가 떠 있는지 `curl -I http://localhost:8081/` 로 확인.
> 이미 깨진 URL로 import한 프로젝트가 있으면 → 그 프로젝트의 **task 전체 삭제 후 `tasks_http.json` 재import** 하거나 새 프로젝트로 import.

### 4) 검토·수정
- 페이지를 열면 예측 박스가 보입니다. 박스를 **드래그로 위치·크기 수정**, 잘못된 클래스는 **라벨 변경**, 빠진 영역은 **새 박스 추가**, 잘못 잡힌 건 **삭제**.
- 단축키: `숫자키`=클래스 선택, `Del`=삭제, `Ctrl+Enter`=Submit(다음 페이지).
- `manifest.csv` 의 `num_boxes` 로 박스가 0개거나 비정상적으로 많은 페이지를 우선 점검하면 효율적입니다.

### 5) 내보내기 (검토 완료 후)
- 프로젝트 → **Export** → **COCO** 선택 → 다운로드
- 이게 최종 학습용 정답 라벨이 됩니다. (사전라벨 `instances_prelabel.json` 은 백업)

## 클래스 20개 (cls_id 순서 — 변경 금지)
0 paragraph_title · 1 image · 2 text · 3 number · 4 abstract · 5 content ·
6 figure_title · 7 formula · 8 table · 9 reference · 10 doc_title · 11 footnote ·
12 header · 13 algorithm · 14 footer · 15 seal · 16 chart · 17 formula_number ·
18 aside_text · 19 reference_content

> 순서는 사전학습 가중치(`inference.yml` label_list)와 정렬되어야 하므로 그대로 유지하세요.

## 다시 빌드 (샘플 수/대상 변경)
```bash
cd source
# PDF당 8장으로 늘려서 다시
python build_dataset.py --per-pdf 8 --dpi 200
# 특정 과목만
python build_dataset.py --pdf-glob "PDFs/딥러닝/**/*.pdf" --per-pdf 10
```
