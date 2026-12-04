"""使用已审核、已划分的 YOLO dataset.yaml 训练 ROI 检测器。

数据导出与分组划分由 ROI 数据集及标注系统负责；本入口只读取静态数据集。
训练参数和权重位置写入 runs/train/<run_name>/train_metadata.json。
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from roi_augmentation import PROFILES, build_augmentation


TRAINING_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_TEST_REGISTRY = TRAINING_ROOT / "permanent_external_test_cabinets.json"

DEFAULTS = {
    "model": TRAINING_ROOT / "artifacts/weights/current_fused_rgb.pt",
    "project": TRAINING_ROOT / "runs/train",
    "name": "aoi_product_phone_v1",
    "seed": 20261102,
    "epochs": 50,
    "imgsz": 960,
    "batch": 4,
    "workers": 0,
    "device": "0",
    "patience": 15,
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "optimizer": "auto",
    "cos_lr": False,
    "close_mosaic": 10,
    "amp": True,
    # 4050M 首轮建议 False；RAM/DISK 缓存可能占用较多内存或磁盘。
    "cache": False,
}


def resolve_path(value: str | Path) -> Path:
    """将相对路径统一解析为绝对路径，便于记录和跨 WSL/Windows 排查。"""
    return Path(value).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="必填：位于 ROI 数据集目录的 dataset.yaml")
    parser.add_argument("--model", type=str, default=str(DEFAULTS["model"]),
                        help="Ultralytics 检测模型：本地 .pt/.yaml 路径，或官方模型名，如 yolo11m.pt、yolo26m.pt")
    parser.add_argument("--init-weights", type=Path,
                        help="仅配合 .yaml 架构使用：从兼容的本地 .pt 权重初始化；部分层匹配需人工核对日志")
    parser.add_argument("--project", type=Path, default=DEFAULTS["project"],
                        help="训练运行的父目录")
    parser.add_argument("--name", default=DEFAULTS["name"],
                        help="本次运行名；必须使用新名字，不能覆盖旧实验")
    parser.add_argument("--no-val", action="store_true", help="关闭训练期验证，不改变 dataset.yaml 的划分")
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"],
                        help="YOLO 训练随机种子")
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"],
                        help="训练轮数")
    parser.add_argument("--save-period", type=int, default=-1,
                        help="每 N 轮额外保存一个权重；-1 只保存 best/last")
    parser.add_argument("--save-completed-period", type=int, default=0,
                        help="按实际完成轮数保存 completed_epochN.pt；0 表示关闭")
    parser.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"],
                        help="YOLO 输入边长；越大越利于小目标但更耗显存")
    parser.add_argument("--batch", type=int, default=DEFAULTS["batch"],
                        help="批大小；显存不足时优先降低")
    parser.add_argument("--workers", type=int, default=DEFAULTS["workers"],
                        help="数据加载进程数；WSL/Windows 共享盘建议 0")
    parser.add_argument("--device", default=DEFAULTS["device"],
                        help="GPU 编号，例如 0；CPU 使用 cpu")
    parser.add_argument("--patience", type=int, default=DEFAULTS["patience"],
                        help="验证指标无提升时的早停轮数")
    parser.add_argument("--lr0", type=float, default=DEFAULTS["lr0"], help="初始学习率")
    parser.add_argument("--lrf", type=float, default=DEFAULTS["lrf"], help="最终学习率比例")
    parser.add_argument("--momentum", type=float, default=DEFAULTS["momentum"], help="SGD 动量")
    parser.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"], help="权重衰减")
    parser.add_argument("--warmup-epochs", type=float, default=DEFAULTS["warmup_epochs"], help="预热轮数")
    parser.add_argument("--optimizer", default=DEFAULTS["optimizer"], help="优化器，auto/SGD/AdamW 等")
    parser.add_argument("--cos-lr", action="store_true", default=DEFAULTS["cos_lr"], help="使用余弦学习率")
    parser.add_argument("--mosaic", type=float, default=None,
                        help="覆盖增强档的 Mosaic 概率，范围 0～1；0 表示完全关闭")
    parser.add_argument("--close-mosaic", type=int, default=None,
                        help="覆盖增强档的最后若干轮关闭 Mosaic 设置")
    parser.add_argument("--no-amp", action="store_false", dest="amp", default=DEFAULTS["amp"], help="关闭混合精度")
    parser.add_argument("--cache", choices=["none", "ram", "disk"],
                        default="ram" if DEFAULTS["cache"] == "ram" else "none")
    parser.add_argument("--aug-profile", choices=PROFILES, default="standard",
                        help="standard=原Ultralytics默认；handheld_v1=保留手持关系；mosaic10=10%%拼接消融")
    return parser


def load_summary(dataset: Path) -> dict:
    """读取导出摘要；使用已有 dataset.yaml 时摘要可能不存在。"""
    summary = dataset.parent / ("ablation_summary.json" if dataset.name == "ablation_dataset.yaml"
                                else "export_summary.json")
    if not summary.is_file():
        return {}
    return json.loads(summary.read_text(encoding="utf-8-sig"))


def audit_permanent_external_test(dataset: Path) -> None:
    """Reject registered unseen cabinets before loading a model or starting a run."""
    if not EXTERNAL_TEST_REGISTRY.is_file():
        raise FileNotFoundError(f"Permanent external-test registry is missing: {EXTERNAL_TEST_REGISTRY}")
    registry = json.loads(EXTERNAL_TEST_REGISTRY.read_text(encoding="utf-8-sig"))
    forbidden = set(registry["cabinets"])
    manifest = dataset.parent / "export_manifest.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if "cabinet_id" not in (rows.fieldnames or []):
                raise ValueError(f"Export manifest has no cabinet_id: {manifest}")
            leaked = {row["cabinet_id"] for row in rows if row["cabinet_id"] in forbidden}
        if leaked:
            raise ValueError(f"Permanent external-test cabinets in training dataset: {sorted(leaked)}")
    else:
        # Standard frame filenames begin with cabinet_id + '__'. This covers
        # hand-built datasets that did not retain an export manifest.
        for split in ("train", "val"):
            images = dataset.parent / "images" / split
            if images.is_dir():
                leaked = {path.name.split("__", 1)[0] for path in images.iterdir()
                          if path.is_file() and path.name.split("__", 1)[0] in forbidden}
                if leaked:
                    raise ValueError(f"Permanent external-test cabinets in {images}: {sorted(leaked)}")


def model_source(value: str) -> tuple[str, str]:
    """Resolve local files, while passing bare Ultralytics model names through for auto-download."""
    value = value.strip()
    if not value or Path(value).suffix.lower() not in {".pt", ".yaml", ".yml"}:
        raise ValueError("--model must be a .pt/.yaml/.yml file or Ultralytics model name")
    path = Path(value).expanduser()
    if path.is_file():
        return str(path.resolve()), "local_file"
    if path.is_absolute() or len(path.parts) != 1 or ":" in value:
        raise FileNotFoundError(f"Model file does not exist: {path}")
    return value, "ultralytics_name"


def main() -> None:
    args = build_parser().parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in {".", ".."}:
        raise ValueError("--name must be a single run directory name")
    project = resolve_path(args.project)
    run_dir = project / args.name
    if run_dir.exists():
        raise FileExistsError(f"Training run already exists; choose a new --name: {run_dir}")
    if args.mosaic is not None and not 0 <= args.mosaic <= 1:
        raise ValueError("--mosaic must be between 0 and 1")
    if args.close_mosaic is not None and args.close_mosaic < 0:
        raise ValueError("--close-mosaic must be nonnegative")
    if args.epochs <= 0 or args.imgsz <= 0 or args.batch <= 0 or args.workers < 0:
        raise ValueError("epochs/imgsz/batch must be positive and workers must be nonnegative")
    if args.save_period != -1 and args.save_period <= 0:
        raise ValueError("--save-period must be -1 or a positive integer")
    if args.save_completed_period < 0:
        raise ValueError("--save-completed-period must be nonnegative")
    dataset = resolve_path(args.data)
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    audit_permanent_external_test(dataset)
    model_spec, model_kind = model_source(args.model)
    if args.init_weights and Path(args.model).suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("--init-weights requires --model to be a .yaml/.yml architecture")
    init_weights = resolve_path(args.init_weights) if args.init_weights else None
    if init_weights and not init_weights.is_file():
        raise FileNotFoundError(init_weights)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics in the active WSL environment") from exc

    project.mkdir(parents=True, exist_ok=True)
    # .pt carries both architecture and weights; .yaml starts from scratch unless --init-weights is given.
    model = YOLO(model_spec)
    if model.task != "detect":
        raise ValueError(f"AOI training requires an object detector; model task is {model.task!r}")
    if init_weights:
        model.load(str(init_weights))
    # train_kwargs 与命令行参数一一对应，后续会原样写入 train_metadata.json。
    train_kwargs = {
        "data": str(dataset), "epochs": args.epochs, "save_period": args.save_period,
        "imgsz": args.imgsz,
        "batch": args.batch, "workers": args.workers, "device": args.device,
        "patience": args.patience, "seed": args.seed, "lr0": args.lr0,
        "lrf": args.lrf, "momentum": args.momentum, "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs, "optimizer": args.optimizer,
        "cos_lr": args.cos_lr, "close_mosaic": DEFAULTS["close_mosaic"], "amp": args.amp,
        "cache": False if args.cache == "none" else args.cache,
        "val": not args.no_val,
        "project": str(project), "name": args.name, "exist_ok": False,
    }
    if args.no_val:
        train_kwargs["patience"] = 0  # no validation-based early stopping
    train_kwargs.update(build_augmentation(args.aug_profile, args.epochs))
    if args.mosaic is not None:
        train_kwargs["mosaic"] = args.mosaic
        if args.mosaic == 0 and args.close_mosaic is None:
            train_kwargs["close_mosaic"] = 0
        elif args.mosaic > 0 and args.close_mosaic is None and args.aug_profile != "standard":
            train_kwargs["close_mosaic"] = min(20, max(1, args.epochs // 4))
    if args.close_mosaic is not None:
        train_kwargs["close_mosaic"] = args.close_mosaic
    if args.save_completed_period:
        def save_completed_checkpoint(trainer) -> None:
            completed_epoch = int(trainer.epoch) + 1
            if completed_epoch % args.save_completed_period:
                return
            source = Path(trainer.last)
            if not source.is_file():
                raise FileNotFoundError(f"Completed epoch {completed_epoch} has no last.pt: {source}")
            target = source.parent / f"completed_epoch{completed_epoch}.pt"
            temporary = source.parent / f".{target.name}.tmp"
            shutil.copy2(source, temporary)
            temporary.replace(target)
            print(f"[checkpoint] completed epoch {completed_epoch}: {target}", flush=True)

        model.add_callback("on_model_save", save_completed_checkpoint)
    print(f"[train] dataset={dataset}")
    print(f"[train] model={model_spec} ({model_kind}) init_weights={init_weights}")
    print(f"[train] run_dir={run_dir}")
    model.train(**train_kwargs)

    # Ultralytics 会生成 results.csv、args.yaml 和 weights/；这里额外保存一份
    # 面向项目的数据血缘记录，说明这次训练到底使用了哪些柜子和视频。
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()), "command": sys.argv,
        "dataset_mode": "existing_dataset", "dataset": str(dataset),
        "dataset_summary": load_summary(dataset), "initial_model": model_spec,
        "model_source_kind": model_kind, "init_weights": str(init_weights) if init_weights else None,
        "model_task": model.task, "model_class": type(model).__name__,
        "output_weights": {
            "best": str(run_dir / "weights" / "best.pt"),
            "last": str(run_dir / "weights" / "last.pt"),
        },
        "augmentation_profile": args.aug_profile,
        "save_completed_period": args.save_completed_period,
        "training": train_kwargs,
    }
    (run_dir / "train_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] metadata={run_dir / 'train_metadata.json'}")
    print(f"[done] best={run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
