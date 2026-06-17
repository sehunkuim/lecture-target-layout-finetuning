#!/usr/bin/env python
"""
강의자료 PDF -> PP-DocLayout_plus-L 사전라벨링 -> 검토용 데이터셋 빌더.

산출물 (outputs/ 아래):
  images/<카테고리>/<pdf>_pNNN.png   : 렌더링된 페이지 이미지
  coco/instances_prelabel.json        : COCO 포맷 사전라벨 (학습/백업용)
  label_studio/tasks.json             : Label Studio import (predictions 포함, 검토용)
  label_studio/label_config.xml       : Label Studio 라벨링 인터페이스
  manifest.csv                        : 페이지별 메타/박스수 (검토 진행 추적용)

사용:
  python build_dataset.py --per-pdf 5 --dpi 200
  python build_dataset.py --per-pdf 5 --pdf-glob "PDFs/딥러닝/**/*.pdf"   # 일부만
"""
from __future__ import annotations
import argparse, csv, glob, json, os, sys
from pathlib import Path

import pymupdf  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent          # layout_finetuning/
PDF_ROOT = ROOT / "PDFs"
OUT = ROOT / "outputs"
MODEL_NAME = "PP-DocLayout_plus-L"

# cls_id 순서 = inference.yml label_list (수정 금지: 사전학습 가중치와 정렬되어야 함)
LABELS = [
    "paragraph_title", "image", "text", "number", "abstract", "content",
    "figure_title", "formula", "table", "reference", "doc_title", "footnote",
    "header", "algorithm", "footer", "seal", "chart", "formula_number",
    "aside_text", "reference_content",
]

# 검토 가독성을 위한 클래스별 색 (Label Studio + viz 공용)
COLORS = [
    "#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
    "#f032e6", "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9A6324",
    "#fffac8", "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075",
    "#a9a9a9", "#e6beff",
]


def even_sample(n_pages: int, k: int) -> list[int]:
    """0..n_pages-1 에서 균등 간격으로 최대 k개 페이지 인덱스."""
    if n_pages <= k:
        return list(range(n_pages))
    # 균등 간격 (양 끝 포함)
    return sorted({round(i * (n_pages - 1) / (k - 1)) for i in range(k)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-pdf", type=int, default=5, help="PDF당 샘플 페이지 수")
    ap.add_argument("--dpi", type=int, default=200, help="렌더링 DPI")
    ap.add_argument("--pdf-glob", default=str(PDF_ROOT / "**" / "*.pdf"))
    ap.add_argument("--threshold", type=float, default=0.33)
    ap.add_argument("--device", default="gpu:0")
    ap.add_argument("--limit", type=int, default=0, help="디버그용 PDF 개수 제한(0=전체)")
    args = ap.parse_args()

    img_dir = OUT / "images"
    (OUT / "coco").mkdir(parents=True, exist_ok=True)
    (OUT / "label_studio").mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(glob.glob(args.pdf_glob, recursive=True))
    if args.limit:
        pdfs = pdfs[: args.limit]
    print(f"[1/4] PDF {len(pdfs)}개 → PDF당 최대 {args.per_pdf}장 @ {args.dpi}DPI 렌더링", flush=True)

    # ---- 1) 페이지 렌더링 + 샘플 목록 ----
    pages = []  # dict: img_path(rel), abs_path, width, height, category, pdf, page_index
    zoom = args.dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    for pi, f in enumerate(pdfs):
        rel_pdf = os.path.relpath(f, PDF_ROOT)
        category = rel_pdf.split(os.sep)[0] if os.sep in rel_pdf else "(root)"
        stem = Path(rel_pdf).with_suffix("")  # 카테고리/파일명
        try:
            doc = pymupdf.open(f)
        except Exception as e:
            print(f"  ! 열기 실패 {f}: {e}", flush=True)
            continue
        idxs = even_sample(doc.page_count, args.per_pdf)
        for idx in idxs:
            page = doc.load_page(idx)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            rel_png = f"{stem}_p{idx + 1:03d}.png"
            abs_png = img_dir / rel_png
            abs_png.parent.mkdir(parents=True, exist_ok=True)
            pix.save(abs_png)
            pages.append({
                "rel_png": rel_png, "abs_png": str(abs_png),
                "width": pix.width, "height": pix.height,
                "category": category, "pdf": rel_pdf, "page_index": idx + 1,
            })
        doc.close()
        if (pi + 1) % 25 == 0:
            print(f"  ... {pi + 1}/{len(pdfs)} PDF, 누적 {len(pages)}p", flush=True)
    print(f"  → 렌더링 완료: {len(pages)} 페이지", flush=True)

    # ---- 2) 레이아웃 모델 로드 + 예측 ----
    print(f"[2/4] {MODEL_NAME} 로드 ({args.device}) 후 예측", flush=True)
    from paddleocr import LayoutDetection
    # merge="union": 중첩 text/title 박스를 유지 (fine-grained 라벨용).
    # "large" 는 슬라이드에서 작은 박스들을 거대 content 로 흡수해 통째로 놓침 → 사용 금지.
    model = LayoutDetection(model_name=MODEL_NAME, device=args.device,
                            threshold=args.threshold, layout_nms=True,
                            layout_unclip_ratio=1.0, layout_merge_bboxes_mode="union")

    img_paths = [p["abs_png"] for p in pages]
    preds = []  # 각 페이지의 박스 리스트
    BATCH = 16
    done = 0
    for i in range(0, len(img_paths), BATCH):
        chunk = img_paths[i:i + BATCH]
        for res in model.predict(chunk, batch_size=len(chunk)):
            preds.append(res.get("boxes", []) or [])
        done += len(chunk)
        if done % 160 == 0 or done == len(img_paths):
            print(f"  ... 예측 {done}/{len(img_paths)}", flush=True)
    assert len(preds) == len(pages), f"예측수 {len(preds)} != 페이지수 {len(pages)}"

    # ---- 3) COCO + Label Studio 빌드 ----
    print("[3/4] COCO / Label Studio 산출물 생성", flush=True)
    categories = [{"id": i, "name": n, "supercategory": "layout"} for i, n in enumerate(LABELS)]
    coco = {"images": [], "annotations": [], "categories": categories}
    ls_tasks = []
    ann_id = 1
    manifest_rows = []

    for img_id, (p, boxes) in enumerate(zip(pages, preds), start=1):
        W, H = p["width"], p["height"]
        coco["images"].append({
            "id": img_id, "file_name": p["rel_png"],
            "width": W, "height": H,
            "category": p["category"], "pdf": p["pdf"], "page": p["page_index"],
        })
        ls_results = []
        for b in boxes:
            cls_id = int(b["cls_id"]); label = LABELS[cls_id]
            x0, y0, x1, y1 = [float(v) for v in b["coordinate"]]
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(W), x1), min(float(H), y1)
            bw, bh = max(0.0, x1 - x0), max(0.0, y1 - y0)
            if bw <= 1 or bh <= 1:
                continue
            score = float(b.get("score", 0.0))
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": cls_id,
                "bbox": [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2), "iscrowd": 0, "score": round(score, 4),
            })
            ann_id += 1
            ls_results.append({
                "id": f"p{img_id}_{ann_id}", "type": "rectanglelabels",
                "from_name": "label", "to_name": "image",
                "original_width": W, "original_height": H, "image_rotation": 0,
                "score": round(score, 4),
                "value": {
                    "x": round(x0 / W * 100, 3), "y": round(y0 / H * 100, 3),
                    "width": round(bw / W * 100, 3), "height": round(bh / H * 100, 3),
                    "rotation": 0, "rectanglelabels": [label],
                },
            })
        ls_tasks.append({
            "data": {
                "image": f"/data/local-files/?d={p['rel_png']}",
                "pdf": p["pdf"], "page": p["page_index"], "category": p["category"],
            },
            "predictions": [{
                "model_version": MODEL_NAME,
                "score": round(sum(r["score"] for r in ls_results) / len(ls_results), 4) if ls_results else 0.0,
                "result": ls_results,
            }],
        })
        manifest_rows.append([p["category"], p["pdf"], p["page_index"], p["rel_png"], len(ls_results)])

    with open(OUT / "coco" / "instances_prelabel.json", "w", encoding="utf-8") as fp:
        json.dump(coco, fp, ensure_ascii=False)
    with open(OUT / "label_studio" / "tasks.json", "w", encoding="utf-8") as fp:
        json.dump(ls_tasks, fp, ensure_ascii=False)

    # 라벨 설정 XML
    label_tags = "\n".join(
        f'    <Label value="{n}" background="{COLORS[i]}"/>' for i, n in enumerate(LABELS)
    )
    config = (
        '<View>\n'
        '  <Image name="image" value="$image" zoom="true" zoomControl="true" '
        'rotateControl="false"/>\n'
        '  <RectangleLabels name="label" toName="image" '
        'strokeWidth="2" opacity="0.25">\n'
        f'{label_tags}\n'
        '  </RectangleLabels>\n'
        '</View>\n'
    )
    with open(OUT / "label_studio" / "label_config.xml", "w", encoding="utf-8") as fp:
        fp.write(config)

    # manifest
    with open(OUT / "manifest.csv", "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["category", "pdf", "page", "image", "num_boxes"])
        w.writerows(manifest_rows)

    n_box = len(coco["annotations"])
    print("[4/4] 완료", flush=True)
    print(f"  페이지 {len(pages)} / 박스 {n_box} (평균 {n_box / max(1,len(pages)):.1f}/p)", flush=True)
    print(f"  COCO   : {OUT/'coco'/'instances_prelabel.json'}")
    print(f"  LS task: {OUT/'label_studio'/'tasks.json'}")
    print(f"  config : {OUT/'label_studio'/'label_config.xml'}")
    print(f"  manifest: {OUT/'manifest.csv'}")


if __name__ == "__main__":
    main()
