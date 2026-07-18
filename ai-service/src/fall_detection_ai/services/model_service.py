import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from fall_detection_ai.core.errors import AppError
from fall_detection_ai.inference.bigru import build_bigru_model
from fall_detection_ai.inference.stgcn import build_stgcn_model
from fall_detection_ai.inference.tcn import build_tcn_model

INFERENCE_METADATA_FEATURES = {
    "num_frames_source",
    "use_fps_for_derivatives",
}


class _NumpyStandardScaler:
    def __init__(self, mean: np.ndarray, scale: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.n_features_in_ = int(self.mean.size)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float32) - self.mean) / self.scale


class ModelService:
    """Load trusted local artifacts and run the two-branch classifier."""

    def __init__(
        self,
        *,
        model_path: Path,
        scaler_path: Path,
        feature_names_path: Path,
        architecture: str,
        device: str,
    ) -> None:
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.feature_names_path = feature_names_path
        self.architecture = architecture
        self.device = device
        self.model: Any | None = None
        self.scaler: Any | None = None
        self.feature_names: list[str] | None = None
        self.expected_feature_dim: int | None = None
        self.checkpoint_metadata: dict[str, Any] = {}
        self.scaler_source: str | None = None
        self._load_available_artifacts()

    @property
    def model_loaded(self) -> bool:
        return self.model is not None

    @property
    def scaler_loaded(self) -> bool:
        return self.scaler is not None

    def predict_probability(
        self, skeleton: np.ndarray, dynamic_features: dict[str, float]
    ) -> float:
        if self.model is None:
            raise AppError(
                "MODEL_NOT_READY",
                f"Classifier artifact was not found at {self.model_path}.",
                status_code=503,
            )

        features = self._ordered_features(dynamic_features)
        if self.scaler is not None:
            try:
                features = np.asarray(
                    self.scaler.transform(features.reshape(1, -1))[0],
                    dtype=np.float32,
                )
            except Exception as exc:
                raise AppError(
                    "FEATURE_SCALING_FAILED",
                    f"Feature scaler rejected {features.size} values: {exc}",
                    500,
                ) from exc

        try:
            import torch

            skeleton_tensor = torch.as_tensor(
                skeleton[None, ...], dtype=torch.float32, device=self.device
            )
            feature_tensor = torch.as_tensor(
                features[None, ...], dtype=torch.float32, device=self.device
            )
            with torch.inference_mode():
                output = self.model(skeleton_tensor, feature_tensor)
            output_array = output.detach().float().cpu().numpy().reshape(-1)
            if output_array.size == 1:
                logit = float(np.clip(output_array[0], -80.0, 80.0))
                return float(1.0 / (1.0 + np.exp(-logit)))
            logits = output_array[:2] - np.max(output_array[:2])
            probabilities = np.exp(logits) / np.exp(logits).sum()
            return float(probabilities[1])
        except AppError:
            raise
        except Exception as exc:  # pragma: no cover - artifact-specific behavior
            raise AppError("PREDICTION_FAILED", f"Cannot run model prediction: {exc}", 500) from exc

    def _ordered_features(self, features: dict[str, float]) -> np.ndarray:
        names = self.feature_names or self._default_feature_names(features)
        missing = [name for name in names if name not in features]
        if missing:
            raise AppError(
                "FEATURE_SCHEMA_MISMATCH",
                f"Missing dynamic features required by the model: {', '.join(missing[:5])}",
                500,
            )
        values = np.asarray([features[name] for name in names], dtype=np.float32)
        if self.expected_feature_dim is not None and values.size != self.expected_feature_dim:
            raise AppError(
                "FEATURE_SCHEMA_MISMATCH",
                f"Model expects {self.expected_feature_dim} dynamic features, "
                f"but inference produced {values.size}.",
                500,
            )
        return values

    def _default_feature_names(self, features: dict[str, float]) -> list[str]:
        if self.architecture == "tcn":
            # train.py/cache used three manifest fields first, followed by the
            # alphabetically sorted feature vector without duplicate assumed_fps.
            dynamic_names = sorted(
                name
                for name in features
                if name not in INFERENCE_METADATA_FEATURES and name != "assumed_fps"
            )
            return [
                "num_frames_source",
                "assumed_fps",
                "use_fps_for_derivatives",
                *dynamic_names,
            ]
        return sorted(name for name in features if name not in INFERENCE_METADATA_FEATURES)

    def _load_available_artifacts(self) -> None:
        if self.feature_names_path.exists():
            payload = json.loads(self.feature_names_path.read_text(encoding="utf-8"))
            if not isinstance(payload, list) or not all(isinstance(name, str) for name in payload):
                raise AppError(
                    "FEATURE_SCHEMA_LOAD_FAILED",
                    "feature_names.json must contain a JSON array of strings.",
                    500,
                )
            self.feature_names = payload

        if self.scaler_path.exists():
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="Trying to unpickle estimator StandardScaler from version",
                    )
                    persisted_scaler = joblib.load(self.scaler_path)
            except Exception as exc:
                raise AppError(
                    "SCALER_LOAD_FAILED", f"Cannot load scaler artifact: {exc}", 500
                ) from exc
            if self.feature_names is None and hasattr(persisted_scaler, "feature_names_in_"):
                self.feature_names = [str(name) for name in persisted_scaler.feature_names_in_]
            if hasattr(persisted_scaler, "mean_") and hasattr(persisted_scaler, "scale_"):
                self.scaler = _NumpyStandardScaler(persisted_scaler.mean_, persisted_scaler.scale_)
            else:
                self.scaler = persisted_scaler
            if hasattr(self.scaler, "n_features_in_"):
                self.expected_feature_dim = int(self.scaler.n_features_in_)
            self.scaler_source = self.scaler_path.name

        if not self.model_path.exists():
            return
        self.model = self._load_torch_model()

    def _load_torch_model(self) -> Any:
        try:
            import torch

            if self.model_path.suffix.lower() in {".jit", ".torchscript"}:
                model = torch.jit.load(str(self.model_path), map_location=self.device)
            else:
                artifact = torch.load(self.model_path, map_location=self.device, weights_only=True)
                state_dict = _extract_state_dict(artifact)
                feature_dim = _checkpoint_feature_dim(artifact) or _infer_feature_dim(
                    state_dict,
                    fallback=(len(self.feature_names) if self.feature_names else None),
                )
                self.expected_feature_dim = feature_dim
                self._load_embedded_scaler(artifact, feature_dim)
                self.checkpoint_metadata = {
                    key: value
                    for key, value in artifact.items()
                    if key
                    not in {
                        "model_state_dict",
                        "state_dict",
                        "feature_scaler_mean",
                        "feature_scaler_scale",
                    }
                }
                config = artifact.get("config", artifact.get("cfg", {}))
                if self.architecture == "tcn":
                    model = build_tcn_model(feature_dim, config.get("model", config))
                elif self.architecture == "bigru":
                    model = build_bigru_model(feature_dim, config)
                elif self.architecture == "stgcn":
                    stgcn_config = {
                        **config,
                        **artifact.get("selected_hyperparameters", {}),
                    }
                    model = build_stgcn_model(feature_dim, stgcn_config)
                else:
                    raise ValueError(f"Unsupported architecture: {self.architecture}")
                model.load_state_dict(state_dict, strict=True)
                model.to(self.device)
            model.eval()
            return model
        except Exception as exc:
            raise AppError(
                "MODEL_LOAD_FAILED",
                f"Cannot load classifier artifact: {exc}",
                status_code=500,
            ) from exc

    def _load_embedded_scaler(self, artifact: Any, feature_dim: int) -> None:
        if not isinstance(artifact, dict):
            return
        mean = artifact.get("feature_scaler_mean")
        scale = artifact.get("feature_scaler_scale")
        if mean is None and scale is None:
            return
        if mean is None or scale is None:
            raise ValueError(
                "Checkpoint must contain both feature_scaler_mean and feature_scaler_scale."
            )

        mean_array = np.asarray(mean, dtype=np.float32).reshape(-1)
        scale_array = np.asarray(scale, dtype=np.float32).reshape(-1)
        if mean_array.size != feature_dim or scale_array.size != feature_dim:
            raise ValueError(
                "Embedded feature scaler dimension does not match the model: "
                f"mean={mean_array.size}, scale={scale_array.size}, model={feature_dim}."
            )
        if not np.isfinite(mean_array).all() or not np.isfinite(scale_array).all():
            raise ValueError("Embedded feature scaler contains NaN or infinite values.")
        if np.any(scale_array <= 0.0):
            raise ValueError("Embedded feature scaler contains a non-positive scale value.")

        # The scaler saved with the checkpoint is authoritative for that model.
        self.scaler = _NumpyStandardScaler(mean_array, scale_array)
        self.expected_feature_dim = feature_dim
        self.scaler_source = f"{self.model_path.name}:embedded"


def _extract_state_dict(artifact: Any) -> dict[str, Any]:
    if not isinstance(artifact, dict):
        raise ValueError("Expected a TorchScript file or a checkpoint dictionary.")
    state_dict = artifact.get("model_state_dict", artifact.get("state_dict", artifact))
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint does not contain a state dictionary.")
    return {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
        if hasattr(value, "shape")
    }


def _infer_feature_dim(state_dict: dict[str, Any], fallback: int | None) -> int:
    for key, value in state_dict.items():
        if key.endswith(
            (
                "feature_mlp.0.weight",
                "dynamic_encoder.net.0.weight",
                "feature_branch.net.0.weight",
            )
        ):
            return int(value.shape[1])
    if fallback is not None:
        return fallback
    raise ValueError("Cannot infer dynamic feature dimension. Provide models/feature_names.json.")


def _checkpoint_feature_dim(artifact: Any) -> int | None:
    if not isinstance(artifact, dict):
        return None
    value = artifact.get("dynamic_feature_dim", artifact.get("feature_dim"))
    return int(value) if value is not None else None
