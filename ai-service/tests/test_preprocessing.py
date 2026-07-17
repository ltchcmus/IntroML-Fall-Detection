import numpy as np

from fall_detection_ai.preprocessing.features import extract_dynamic_features
from fall_detection_ai.preprocessing.normalization import body_normalize
from fall_detection_ai.preprocessing.sampling import SamplingConfig, sample_sequence


def _pose_sequence(num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    base = np.stack(
        (
            np.linspace(0.4, 0.6, 17),
            np.linspace(0.2, 0.8, 17),
        ),
        axis=1,
    ).astype(np.float32)
    xy = np.stack([base + np.array([index * 0.001, index * 0.002]) for index in range(num_frames)])
    confidence = np.full((num_frames, 17), 0.9, dtype=np.float32)
    return xy, confidence


def test_sampling_and_body_normalization_match_model_shape() -> None:
    xy, confidence = _pose_sequence(48)
    sampled = sample_sequence(xy, confidence, SamplingConfig(target_frames=32, strategy="hybrid"))
    normalized = body_normalize(sampled.xy, sampled.confidence, 0.2)
    skeleton = np.concatenate((normalized, sampled.confidence[..., None]), axis=2)

    assert skeleton.shape == (32, 17, 3)
    assert np.allclose(normalized[:, [11, 12]].mean(axis=1), 0.0, atol=1e-5)
    assert np.all(np.diff(sampled.selected_indices) >= 0)


def test_short_sequence_is_interpolated() -> None:
    xy, confidence = _pose_sequence(5)
    sampled = sample_sequence(xy, confidence, SamplingConfig(target_frames=32))

    assert sampled.interpolated is True
    assert sampled.xy.shape == (32, 17, 2)
    assert sampled.selected_indices[0] == 0
    assert sampled.selected_indices[-1] == 4


def test_dynamic_features_are_finite_and_named() -> None:
    xy, confidence = _pose_sequence(40)
    features = extract_dynamic_features(
        xy,
        confidence,
        confidence_threshold=0.2,
        smoothing_window=5,
        fps=30.0,
        use_fps_for_derivatives=False,
    )

    assert "motion_mean" in features
    assert "trunk_angle_change" in features
    assert "confidence_drop" in features
    assert len(features) == 99
    assert np.isfinite(np.asarray(list(features.values()))).all()
