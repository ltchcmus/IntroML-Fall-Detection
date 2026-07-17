import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import (
    FallDetectionCacheDataset,
    FallDetectionManifestDataset,
    fit_standard_scaler,
    load_feature_matrix_from_cache,
    load_feature_matrix_from_manifest,
)
from models.model import TCNDynamicClassifier, count_parameters
from utils.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_learning_curve,
    save_json,
)
from utils.training import (
    ensure_dir,
    evaluate,
    get_device,
    set_seed,
    train_one_epoch,
)


# ============================================================
# Config/path helpers
# ============================================================

def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_config_path(project_root: Path, path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return project_root / path


def get_manifest_path(cfg: dict, project_root: Path, split_name: str) -> Path:
    manifest_dir = resolve_config_path(project_root, cfg["manifest_dir"])
    return manifest_dir / cfg[f"{split_name}_manifest"]


# ============================================================
# Training helpers
# ============================================================

def build_criterion(cfg: dict, train_manifest: Path, device: torch.device):
    if not cfg.get("use_class_weight", True):
        return nn.CrossEntropyLoss()

    df = pd.read_csv(train_manifest)
    counts = df["label"].value_counts().sort_index()

    n0 = int(counts.get(0, 0))
    n1 = int(counts.get(1, 0))
    total = n0 + n1

    if n0 == 0 or n1 == 0:
        print("[WARN] One class is missing in train split. Using unweighted CrossEntropyLoss.")
        return nn.CrossEntropyLoss()

    weights = torch.tensor(
        [total / (2 * n0), total / (2 * n1)],
        dtype=torch.float32,
        device=device,
    )

    print(f"[INFO] Class counts: non_fall={n0}, fall={n1}")
    print(f"[INFO] Class weights: {weights.detach().cpu().numpy().tolist()}")

    return nn.CrossEntropyLoss(weight=weights)


def build_datasets(
    use_cache: bool,
    cache_dir: Path | None,
    train_csv: Path,
    val_csv: Path,
    test_csv: Path,
    project_root: Path,
    scaler,
):
    if use_cache:
        train_ds = FallDetectionCacheDataset(cache_dir, "train", feature_scaler=scaler)
        val_ds = FallDetectionCacheDataset(cache_dir, "val", feature_scaler=scaler)
        test_ds = FallDetectionCacheDataset(cache_dir, "test", feature_scaler=scaler)
    else:
        train_ds = FallDetectionManifestDataset(train_csv, project_root=project_root, feature_scaler=scaler)
        val_ds = FallDetectionManifestDataset(val_csv, project_root=project_root, feature_scaler=scaler)
        test_ds = FallDetectionManifestDataset(test_csv, project_root=project_root, feature_scaler=scaler)

    return train_ds, val_ds, test_ds


def build_dataloaders(train_ds, val_ds, test_ds, batch_size: int, num_workers: int):
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
    }

    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader


def build_model(cfg: dict, dynamic_feature_dim: int, device: torch.device):
    model_cfg = cfg["model"]

    model = TCNDynamicClassifier(
        dynamic_feature_dim=dynamic_feature_dim,
        num_joints=model_cfg.get("num_joints", 17),
        joint_dim=model_cfg.get("joint_dim", 3),
        tcn_channels=model_cfg.get("tcn_channels", [64, 128, 128]),
        kernel_size=model_cfg.get("kernel_size", 3),
        dropout=model_cfg.get("dropout", 0.3),
        dynamic_hidden_dim=model_cfg.get("dynamic_hidden_dim", 64),
        dynamic_emb_dim=model_cfg.get("dynamic_emb_dim", 64),
        classifier_hidden_dim=model_cfg.get("classifier_hidden_dim", 128),
        num_classes=model_cfg.get("num_classes", 2),
    )

    return model.to(device)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.json")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    project_root = Path(cfg.get("project_root", ".")).resolve()
    output_dir = resolve_config_path(project_root, cfg["output_dir"])
    ensure_dir(output_dir)

    train_csv = get_manifest_path(cfg, project_root, "train")
    val_csv = get_manifest_path(cfg, project_root, "val")
    test_csv = get_manifest_path(cfg, project_root, "test")

    use_cache = args.cache_dir is not None
    cache_dir = Path(args.cache_dir) if use_cache else None

    print("[INFO] Project root:", project_root)
    print("[INFO] Train manifest:", train_csv)
    print("[INFO] Val manifest:", val_csv)
    print("[INFO] Test manifest:", test_csv)
    print("[INFO] Output dir:", output_dir)
    print("[INFO] Use cache:", use_cache)
    if use_cache:
        print("[INFO] Cache dir:", cache_dir)

    # --------------------------------------------------------
    # Fit StandardScaler on train only
    # --------------------------------------------------------
    if use_cache:
        print("[INFO] Loading cached train features...")
        train_features = load_feature_matrix_from_cache(cache_dir, split="train")
    else:
        print("[INFO] Loading train features from manifest. This can be slow on Google Drive.")
        train_features = load_feature_matrix_from_manifest(train_csv, project_root=project_root)

    scaler = fit_standard_scaler(train_features)
    dynamic_feature_dim = int(train_features.shape[1])

    scaler_path = output_dir / "feature_scaler.pkl"
    joblib.dump(scaler, scaler_path)

    print("[INFO] Saved scaler to:", scaler_path)
    print("[INFO] Dynamic feature dim:", dynamic_feature_dim)

    # --------------------------------------------------------
    # Dataset / DataLoader
    # --------------------------------------------------------
    train_ds, val_ds, test_ds = build_datasets(
        use_cache=use_cache,
        cache_dir=cache_dir,
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
        project_root=project_root,
        scaler=scaler,
    )

    num_workers = args.num_workers if args.num_workers is not None else cfg.get("num_workers", 2)
    print("[INFO] DataLoader num_workers:", num_workers)

    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        batch_size=cfg["batch_size"],
        num_workers=num_workers,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    device = get_device()
    print("[INFO] Device:", device)

    model = build_model(cfg, dynamic_feature_dim=dynamic_feature_dim, device=device)
    n_params = count_parameters(model)
    print(f"[INFO] Trainable parameters: {n_params:,}")

    cfg_to_save = dict(cfg)
    cfg_to_save["dynamic_feature_dim"] = dynamic_feature_dim
    cfg_to_save["num_trainable_parameters"] = n_params
    cfg_to_save["use_cache"] = use_cache
    cfg_to_save["cache_dir"] = str(cache_dir) if use_cache else None
    cfg_to_save["num_workers_effective"] = num_workers
    save_json(cfg_to_save, output_dir / "config.json")

    # --------------------------------------------------------
    # Optimizer / scheduler / loss
    # --------------------------------------------------------
    criterion = build_criterion(cfg, train_csv, device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.0),
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
    )

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------
    best_val_f1_fall = -1.0
    best_epoch = -1
    patience_counter = 0
    history = []

    for epoch in range(1, cfg["epochs"] + 1):
        print(f"\n===== Epoch {epoch}/{cfg['epochs']} =====")

        train_loss, train_acc, train_true, train_pred = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, val_true, val_pred, _ = evaluate(
            model, val_loader, criterion, device, desc="val"
        )

        train_metrics = compute_classification_metrics(train_true, train_pred)
        val_metrics = compute_classification_metrics(val_true, val_pred)

        val_f1_fall = val_metrics["fall_f1"]
        val_recall_fall = val_metrics["fall_recall"]

        scheduler.step(val_f1_fall)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "train_f1_fall": train_metrics["fall_f1"],
            "val_f1_fall": val_f1_fall,
            "train_recall_fall": train_metrics["fall_recall"],
            "val_recall_fall": val_recall_fall,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        print(
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"train_acc={train_acc:.4f} | val_acc={val_acc:.4f} | "
            f"val_f1_fall={val_f1_fall:.4f} | val_recall_fall={val_recall_fall:.4f}"
        )

        if val_f1_fall > best_val_f1_fall:
            best_val_f1_fall = val_f1_fall
            best_epoch = epoch
            patience_counter = 0

            ckpt = {
                "model_state_dict": model.state_dict(),
                "config": cfg_to_save,
                "dynamic_feature_dim": dynamic_feature_dim,
                "best_epoch": best_epoch,
                "best_val_f1_fall": best_val_f1_fall,
                "num_trainable_parameters": n_params,
            }
            torch.save(ckpt, output_dir / "best_model.pth")
            print(f"[INFO] Saved best checkpoint at epoch {epoch}.")
        else:
            patience_counter += 1
            print(f"[INFO] No improvement. Patience {patience_counter}/{cfg['early_stopping_patience']}.")

        if patience_counter >= cfg["early_stopping_patience"]:
            print("[INFO] Early stopping triggered.")
            break

    # --------------------------------------------------------
    # Save history
    # --------------------------------------------------------
    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "history.csv", index=False)
    plot_learning_curve(history_df, output_dir / "learning_curve.png")

    # --------------------------------------------------------
    # Test best checkpoint
    # --------------------------------------------------------
    print("\n===== Testing best checkpoint =====")

    ckpt = torch.load(output_dir / "best_model.pth", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_acc, test_true, test_pred, test_prob_fall = evaluate(
        model, test_loader, criterion, device, desc="test"
    )

    test_metrics = compute_classification_metrics(test_true, test_pred)
    test_metrics["test_loss"] = float(test_loss)
    test_metrics["best_epoch"] = int(best_epoch)
    test_metrics["best_val_f1_fall"] = float(best_val_f1_fall)
    test_metrics["num_trainable_parameters"] = int(n_params)

    save_json(test_metrics, output_dir / "test_metrics.json")

    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        class_names=["non_fall", "fall"],
        save_path=output_dir / "confusion_matrix.png",
    )

    # --------------------------------------------------------
    # Save per-sample predictions
    # --------------------------------------------------------
    test_df = pd.read_csv(test_csv).copy()
    if len(test_df) != len(test_pred):
        raise ValueError(
            f"Length mismatch between test manifest and predictions: "
            f"manifest={len(test_df)}, predictions={len(test_pred)}"
        )

    test_df["pred_label"] = test_pred
    test_df["prob_fall"] = test_prob_fall
    test_df["is_correct"] = test_df["label"].values == np.asarray(test_pred)
    test_df.to_csv(output_dir / "test_predictions.csv", index=False)

    print("\n[RESULT]")
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False))
    print("\n[INFO] Done. Outputs saved to:", output_dir)


if __name__ == "__main__":
    main()
