from typing import Any


def build_tcn_model(feature_dim: int, config: dict[str, Any] | None = None) -> Any:
    import torch
    from torch import nn

    cfg = config or {}
    num_joints = int(cfg.get("num_joints", 17))
    joint_dim = int(cfg.get("joint_dim", 3))
    channels = [int(value) for value in cfg.get("tcn_channels", [64, 128, 128])]
    kernel_size = int(cfg.get("kernel_size", 3))
    dropout = float(cfg.get("dropout", 0.3))
    dynamic_hidden_dim = int(cfg.get("dynamic_hidden_dim", 64))
    dynamic_emb_dim = int(cfg.get("dynamic_emb_dim", 64))
    classifier_hidden_dim = int(cfg.get("classifier_hidden_dim", 128))
    num_classes = int(cfg.get("num_classes", 2))

    class Chomp1d(nn.Module):
        def __init__(self, chomp_size: int) -> None:
            super().__init__()
            self.chomp_size = chomp_size

        def forward(self, values: Any) -> Any:
            return values[:, :, : -self.chomp_size] if self.chomp_size else values

    class TemporalBlock(nn.Module):
        def __init__(self, input_channels: int, output_channels: int, dilation: int) -> None:
            super().__init__()
            padding = (kernel_size - 1) * dilation
            self.net = nn.Sequential(
                nn.Conv1d(
                    input_channels,
                    output_channels,
                    kernel_size,
                    padding=padding,
                    dilation=dilation,
                ),
                Chomp1d(padding),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Conv1d(
                    output_channels,
                    output_channels,
                    kernel_size,
                    padding=padding,
                    dilation=dilation,
                ),
                Chomp1d(padding),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.downsample = (
                nn.Conv1d(input_channels, output_channels, 1)
                if input_channels != output_channels
                else None
            )
            self.relu = nn.ReLU()

        def forward(self, values: Any) -> Any:
            residual = values if self.downsample is None else self.downsample(values)
            return self.relu(self.net(values) + residual)

    class SkeletonEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blocks = []
            input_channels = num_joints * joint_dim
            for index, output_channels in enumerate(channels):
                blocks.append(TemporalBlock(input_channels, output_channels, dilation=2**index))
                input_channels = output_channels
            self.network = nn.Sequential(*blocks)

        def forward(self, skeleton: Any) -> Any:
            batch_size, frames, _, _ = skeleton.shape
            values = skeleton.reshape(batch_size, frames, num_joints * joint_dim)
            values = values.transpose(1, 2)
            return self.network(values).mean(dim=2)

    class DynamicEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(feature_dim, dynamic_hidden_dim),
                nn.LayerNorm(dynamic_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(dynamic_hidden_dim, dynamic_emb_dim),
                nn.ReLU(),
            )

        def forward(self, features: Any) -> Any:
            return self.net(features)

    class TCNDynamicClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.skeleton_encoder = SkeletonEncoder()
            self.dynamic_encoder = DynamicEncoder()
            self.classifier = nn.Sequential(
                nn.Linear(channels[-1] + dynamic_emb_dim, classifier_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(classifier_hidden_dim, num_classes),
            )

        def forward(self, skeleton: Any, features: Any) -> Any:
            skeleton_embedding = self.skeleton_encoder(skeleton)
            dynamic_embedding = self.dynamic_encoder(features)
            return self.classifier(torch.cat((skeleton_embedding, dynamic_embedding), dim=1))

    return TCNDynamicClassifier()
