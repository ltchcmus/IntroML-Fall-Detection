from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from fall_detection_ai.inference.stgcn import build_stgcn_model
from fall_detection_ai.inference.tcn import build_tcn_model
from fall_detection_ai.services.model_service import ModelService


def test_tcn_checkpoint_is_loaded_and_runs_prediction(tmp_path: Path) -> None:
    feature_dim = 101
    model = build_tcn_model(feature_dim)
    model_path = tmp_path / "best_model.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"model": {}},
            "dynamic_feature_dim": feature_dim,
            "best_epoch": 1,
            "best_val_f1_fall": 0.9,
        },
        model_path,
    )

    scaler = StandardScaler().fit(np.random.default_rng(42).normal(size=(8, feature_dim)))
    scaler_path = tmp_path / "feature_scaler.pkl"
    joblib.dump(scaler, scaler_path)

    service = ModelService(
        model_path=model_path,
        scaler_path=scaler_path,
        feature_names_path=tmp_path / "feature_names.json",
        architecture="tcn",
        device="cpu",
    )
    features = {
        "num_frames_source": 60.0,
        "assumed_fps": 30.0,
        "use_fps_for_derivatives": 0.0,
        **{f"feature_{index:03d}": float(index) for index in range(98)},
    }
    skeleton = np.zeros((32, 17, 3), dtype=np.float32)

    probability = service.predict_probability(skeleton, features)

    assert service.model_loaded is True
    assert service.scaler_loaded is True
    assert service.expected_feature_dim == 101
    assert 0.0 <= probability <= 1.0


def test_stgcn_checkpoint_uses_embedded_scaler_and_runs_prediction(tmp_path: Path) -> None:
    feature_dim = 99
    config = {
        "num_frames": 32,
        "num_joints": 17,
        "in_channels": 3,
        "stgcn_channels": (64, 64, 128),
        "skeleton_embedding_dim": 128,
        "feature_hidden_dim": 128,
        "feature_embedding_dim": 128,
        "fusion_hidden_dim": 128,
    }
    model = build_stgcn_model(feature_dim, {**config, "dropout": 0.2})
    model_path = tmp_path / "best_model.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_dim": feature_dim,
            "cfg": config,
            "selected_hyperparameters": {"dropout": 0.2},
            "best_epoch": 2,
            "val_metrics": {"f1_fall": 0.95},
            "feature_scaler_mean": np.zeros(feature_dim, dtype=np.float32).tolist(),
            "feature_scaler_scale": np.ones(feature_dim, dtype=np.float32).tolist(),
        },
        model_path,
    )

    service = ModelService(
        model_path=model_path,
        scaler_path=tmp_path / "missing_scaler.pkl",
        feature_names_path=tmp_path / "missing_feature_names.json",
        architecture="stgcn",
        device="cpu",
    )
    features = {f"feature_{index:03d}": float(index) for index in range(feature_dim)}
    skeleton = np.zeros((32, 17, 3), dtype=np.float32)

    probability = service.predict_probability(skeleton, features)

    assert service.model_loaded is True
    assert service.scaler_loaded is True
    assert service.scaler_source == "best_model.pth:embedded"
    assert service.expected_feature_dim == feature_dim
    assert service.checkpoint_metadata["best_epoch"] == 2
    assert "feature_scaler_mean" not in service.checkpoint_metadata
    assert 0.0 <= probability <= 1.0
