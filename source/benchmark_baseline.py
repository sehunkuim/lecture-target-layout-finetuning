#!/usr/bin/env python
"""
검토 완료된 라벨(Label Studio 제출본)을 GT로 삼아:
  1) COCO GT 추출 (project 3 submitted annotations)
  2) image 단위 8:2 train/val 분할 (고정 seed)
  3) 현재(파인튜닝 前) PP-DocLayout_plus-L 의 val 성능 측정 = baseline
산출물은 outputs/benchmark/ 아래.

파인튜닝 후 같은 val 셋으로 다시 돌려 비교한다 (--pred-model 로 교체).
"""
from __future__ import annotations
import json, os, sqlite3, urllib.parse, argparse, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
BENCH = OUT / "benchmark"
IMG_ROOT = OUT / "images"
DB = Path.home() / ".local/share/label-studio/label_studio.sqlite3"
PROJECT_ID = 3
SEED = 42

LABELS = [
    "paragraph_title", "image", "text", "number", "abstract", "content",
    "figure_title", "formula", "table", "reference", "doc_title", "footnote",
    "header", "algorithm", "footer", "seal", "chart", "formula_number",
    "aside_text", "reference_content",
]
NAME2ID = {n: i for i, n in enumerate(LABELS)}


def url_to_relpath(url: str) -> str:
    # http://localhost:8081/<quoted rel>  -> rel
    after = url.split(":8081/", 1)[1] if ":8081/" in url else url.split("?d=", 1)[-1]
    return urllib.parse.unquote(after)


def export_gt():
    con = sqlite3.connect(str(DB)); cur = con.cursor()
    cur.execute("PRAGMA wal_checkpoint(FULL)")
    rows = cur.execute("""
        select t.id, t.data, c.result
        from task_completion c join task t on c.task_id = t.id
        where t.project_id = ? and c.was_cancelled = 0
        order by t.id""", (PROJECT_ID,)).fetchall()
    con.close()

    images, annotations = [], []
    ann_id = 1
    missing = 0
    seen_task = set()
    for task_id, data_s, result_s in rows:
        if task_id in seen_task:   # task당 최신 1개만
            continue
        seen_task.add(task_id)
        data = json.loads(data_s)
        rel = url_to_relpath(data["image"])
        abs_img = IMG_ROOT / rel
        if not abs_img.is_file():
            missing += 1
            continue
        regions = json.loads(result_s) if result_s else []
        W = H = None
        for r in regions:
            if r.get("type") == "rectanglelabels":
                W, H = r.get("original_width"), r.get("original_height")
                break
        if W is None:
            from PIL import Image
            with Image.open(abs_img) as im:
                W, H = im.size
        img_id = len(images) + 1
        images.append({"id": img_id, "file_name": rel, "width": W, "height": H,
                       "pdf": data.get("pdf"), "page": data.get("page"),
                       "category_dir": data.get("category"), "abs_path": str(abs_img)})
        for r in regions:
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            label = v["rectanglelabels"][0]
            if label not in NAME2ID:
                continue
            x = v["x"] / 100.0 * W; y = v["y"] / 100.0 * H
            w = v["width"] / 100.0 * W; h = v["height"] / 100.0 * H
            if w <= 1 or h <= 1:
                continue
            annotations.append({"id": ann_id, "image_id": img_id,
                                "category_id": NAME2ID[label],
                                "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                                "area": round(w * h, 2), "iscrowd": 0})
            ann_id += 1
    cats = [{"id": i, "name": n, "supercategory": "layout"} for i, n in enumerate(LABELS)]
    coco = {"images": images, "annotations": annotations, "categories": cats}
    print(f"GT: 이미지 {len(images)}장, 박스 {len(annotations)}개 (이미지파일 없음 {missing}장 skip)")
    return coco


def split_8_2(coco):
    imgs = list(coco["images"])
    random.Random(SEED).shuffle(imgs)
    k = int(round(len(imgs) * 0.8))
    train_ids = {im["id"] for im in imgs[:k]}
    val_ids = {im["id"] for im in imgs[k:]}

    def subset(ids):
        return {"images": [im for im in coco["images"] if im["id"] in ids],
                "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
                "categories": coco["categories"]}
    train, val = subset(train_ids), subset(val_ids)
    print(f"split: train {len(train['images'])}장 / val {len(val['images'])}장")
    return train, val


def run_predictions(val_coco, model_name, device, threshold, merge_mode="union"):
    # fine-grained 레이아웃(중첩 text/title 유지) 평가를 위해 merge="union" 사용.
    # "large" 는 겹치는 작은 박스를 거대 content 로 흡수해버려 슬라이드에서 text 를 통째로 놓침.
    from paddleocr import LayoutDetection
    model = LayoutDetection(model_name=model_name, device=device, threshold=threshold,
                            layout_nms=True, layout_unclip_ratio=1.0,
                            layout_merge_bboxes_mode=merge_mode)
    id_by_file = {im["abs_path"]: im["id"] for im in val_coco["images"]}
    paths = [im["abs_path"] for im in val_coco["images"]]
    dets = []
    B = 16
    for i in range(0, len(paths), B):
        chunk = paths[i:i + B]
        for path, res in zip(chunk, model.predict(chunk, batch_size=len(chunk))):
            img_id = id_by_file[path]
            for b in res.get("boxes", []) or []:
                x0, y0, x1, y1 = [float(v) for v in b["coordinate"]]
                dets.append({"image_id": img_id, "category_id": int(b["cls_id"]),
                             "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                             "score": round(float(b.get("score", 0.0)), 4)})
    print(f"예측: val {len(paths)}장에서 박스 {len(dets)}개")
    return dets


def evaluate(val_coco, dets):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt_tmp = BENCH / "_val_gt_tmp.json"; dt_tmp = BENCH / "_val_dt_tmp.json"
    json.dump(val_coco, open(gt_tmp, "w"))
    json.dump(dets, open(dt_tmp, "w"))
    coco_gt = COCO(str(gt_tmp))
    coco_dt = coco_gt.loadRes(str(dt_tmp)) if dets else coco_gt.loadRes([])
    E = COCOeval(coco_gt, coco_dt, "bbox")
    E.evaluate(); E.accumulate(); E.summarize()
    stats = E.stats  # 12개 표준 지표
    # per-class AP@[.5:.95]
    prec = E.eval["precision"]  # [T,R,K,A,M]
    per_class = {}
    gt_count = {}
    for a in val_coco["annotations"]:
        gt_count[a["category_id"]] = gt_count.get(a["category_id"], 0) + 1
    for k, cat in enumerate(coco_gt.loadCats(coco_gt.getCatIds())):
        p = prec[:, :, k, 0, -1]
        p = p[p > -1]
        ap = float(p.mean()) if p.size else float("nan")
        per_class[cat["name"]] = {"AP": round(ap, 4), "gt_boxes": gt_count.get(cat["id"], 0)}
    gt_tmp.unlink(missing_ok=True); dt_tmp.unlink(missing_ok=True)
    return {
        "mAP@[.5:.95]": round(float(stats[0]), 4),
        "AP@.50": round(float(stats[1]), 4),
        "AP@.75": round(float(stats[2]), 4),
        "AP_small": round(float(stats[3]), 4),
        "AP_medium": round(float(stats[4]), 4),
        "AP_large": round(float(stats[5]), 4),
        "AR@100": round(float(stats[8]), 4),
        "per_class": per_class,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-model", default="PP-DocLayout_plus-L",
                    help="평가할 모델명/경로 (파인튜닝 후엔 새 모델로 교체)")
    ap.add_argument("--tag", default="baseline", help="결과 파일 태그")
    ap.add_argument("--device", default="gpu:0")
    ap.add_argument("--threshold", type=float, default=0.05, help="mAP용 낮은 임계값")
    ap.add_argument("--merge-mode", default="union", choices=["union", "large", "small"],
                    help="박스 병합 방식 (union=중첩 유지, fine-grained 평가용)")
    ap.add_argument("--reuse-split", action="store_true", help="기존 split 재사용")
    args = ap.parse_args()
    BENCH.mkdir(parents=True, exist_ok=True)

    if args.reuse_split and (BENCH / "gt_val.json").is_file():
        val = json.load(open(BENCH / "gt_val.json"))
        print(f"기존 split 재사용: val {len(val['images'])}장")
    else:
        coco = export_gt()
        json.dump(coco, open(BENCH / "gt_all.json", "w"), ensure_ascii=False)
        train, val = split_8_2(coco)
        json.dump(train, open(BENCH / "gt_train.json", "w"), ensure_ascii=False)
        json.dump(val, open(BENCH / "gt_val.json", "w"), ensure_ascii=False)
        json.dump({"train_files": [im["file_name"] for im in train["images"]],
                   "val_files": [im["file_name"] for im in val["images"]]},
                  open(BENCH / "split.json", "w"), ensure_ascii=False)

    dets = run_predictions(val, args.pred_model, args.device, args.threshold, args.merge_mode)
    metrics = evaluate(val, dets)
    metrics["_meta"] = {"model": args.pred_model, "tag": args.tag,
                        "threshold": args.threshold, "merge_mode": args.merge_mode,
                        "val_images": len(val["images"]),
                        "val_gt_boxes": len(val["annotations"])}
    out = BENCH / f"metrics_{args.tag}.json"
    json.dump(metrics, open(out, "w"), ensure_ascii=False, indent=2)

    print("\n==== 결과 (" + args.tag + ") ====")
    print(f"  mAP@[.5:.95] = {metrics['mAP@[.5:.95]']}")
    print(f"  AP@.50       = {metrics['AP@.50']}")
    print(f"  AP@.75       = {metrics['AP@.75']}")
    print(f"  AR@100       = {metrics['AR@100']}")
    print("  per-class AP@[.5:.95] (gt_boxes):")
    for n, d in sorted(metrics["per_class"].items(), key=lambda x: -x[1]["gt_boxes"]):
        if d["gt_boxes"] > 0:
            print(f"    {n:18s} {d['AP']:.3f}  ({d['gt_boxes']})")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
