#!/usr/bin/env python
"""PP-DocLayout_plus-L 파인튜닝 런처 (PaddleX Engine 직접 호출).
사용:
  python train_layout.py check     # 데이터셋 검증
  python train_layout.py train     # 학습
  python train_layout.py eval      # 평가
환경변수로 하이퍼파라미터 조절: EPOCHS, BS, LR, DEVICE, OUTPUT
"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SP = Path(os.path.expanduser("~/miniconda3/envs/ocr/lib/python3.12/site-packages"))
CONFIG = SP / "paddlex/configs/modules/layout_detection/PP-DocLayout_plus-L.yaml"
DATASET = ROOT / "dataset" / "layout_lecture"
OUTPUT = Path(os.environ.get("OUTPUT", ROOT / "output" / "finetune_v1"))

mode = sys.argv[1] if len(sys.argv) > 1 else "check"
EPOCHS = os.environ.get("EPOCHS", "20")
BS = os.environ.get("BS", "2")
LR = os.environ.get("LR", "0.0001")
DEVICE = os.environ.get("DEVICE", "gpu:0")

pmode = {"check": "check_dataset", "train": "train", "eval": "evaluate"}[mode]
argv = ["paddlex", "-c", str(CONFIG),
        "-o", f"Global.mode={pmode}",
        "-o", f"Global.dataset_dir={DATASET}",
        "-o", f"Global.device={DEVICE}",
        "-o", f"Global.output={OUTPUT}"]
if mode == "train":
    argv += ["-o", "Train.num_classes=20",
             "-o", f"Train.epochs_iters={EPOCHS}",
             "-o", f"Train.batch_size={BS}",
             "-o", f"Train.learning_rate={LR}",
             "-o", "Train.eval_interval=1"]
elif mode == "eval":
    argv += ["-o", "Evaluate.weight_path=" + str(OUTPUT / "best_model" / "best_model.pdparams")]

sys.argv = argv
print("[launcher]", " ".join(argv), flush=True)
from paddlex.engine import Engine
Engine().run()
