from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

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
