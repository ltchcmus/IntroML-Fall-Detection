from typing import Any


def build_stgcn_model(feature_dim: int, config: dict[str, Any] | None = None) -> Any:
    import torch
    from torch import nn

    cfg = config or {}
    num_joints = int(cfg.get("num_joints", 17))
    in_channels = int(cfg.get("in_channels", 3))
    stgcn_channels = [int(value) for value in cfg.get("stgcn_channels", [64, 64, 128])]
    skeleton_embedding_dim = int(cfg.get("skeleton_embedding_dim", 128))
    feature_hidden_dim = int(cfg.get("feature_hidden_dim", 128))
    feature_embedding_dim = int(cfg.get("feature_embedding_dim", 128))
    fusion_hidden_dim = int(cfg.get("fusion_hidden_dim", 128))
    dropout = float(cfg.get("dropout", 0.2))

    if num_joints != 17:
        raise ValueError(f"ST-GCN runtime requires 17 COCO joints, got {num_joints}.")
    if not stgcn_channels:
        raise ValueError("ST-GCN requires at least one graph convolution channel.")

    def coco17_adjacency() -> Any:
        edges = [
            (0, 1),
            (0, 2),
            (1, 3),
            (2, 4),
            (5, 6),
            (5, 7),
            (7, 9),
            (6, 8),
            (8, 10),
            (5, 11),
            (6, 12),
            (11, 12),
            (11, 13),
            (13, 15),
            (12, 14),
            (14, 16),
            (0, 5),
            (0, 6),
        ]
        adjacency = torch.eye(num_joints, dtype=torch.float32)
        for left, right in edges:
            adjacency[left, right] = 1.0
            adjacency[right, left] = 1.0
        degree = adjacency.sum(dim=1)
        degree_inv_sqrt = torch.pow(degree.clamp(min=1.0), -0.5)
        return degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]

    class SpatialGraphConv(nn.Module):
        def __init__(
            self,
            input_channels: int,
            output_channels: int,
            adjacency: Any,
        ) -> None:
            super().__init__()
            self.register_buffer("adjacency", adjacency)
            self.proj = nn.Conv2d(input_channels, output_channels, kernel_size=1)

        def forward(self, values: Any) -> Any:
            values = torch.einsum("bctv,vw->bctw", values, self.adjacency)
            return self.proj(values)

    class STGCNBlock(nn.Module):
        def __init__(
            self,
            input_channels: int,
            output_channels: int,
            adjacency: Any,
        ) -> None:
            super().__init__()
            self.gcn = SpatialGraphConv(input_channels, output_channels, adjacency)
            self.tcn = nn.Sequential(
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    output_channels,
                    output_channels,
                    kernel_size=(9, 1),
                    padding=(4, 0),
                ),
                nn.BatchNorm2d(output_channels),
                nn.Dropout(dropout),
            )
            if input_channels == output_channels:
                self.residual = nn.Identity()
            else:
                self.residual = nn.Sequential(
                    nn.Conv2d(input_channels, output_channels, kernel_size=1),
                    nn.BatchNorm2d(output_channels),
                )
            self.relu = nn.ReLU(inplace=True)

        def forward(self, values: Any) -> Any:
            residual = self.residual(values)
            values = self.gcn(values)
            values = self.tcn(values)
            return self.relu(values + residual)

    class SkeletonSTGCNBranch(nn.Module):
        def __init__(self, adjacency: Any) -> None:
            super().__init__()
            channels = [in_channels, *stgcn_channels]
            self.blocks = nn.Sequential(
                *[
                    STGCNBlock(channels[index], channels[index + 1], adjacency)
                    for index in range(len(channels) - 1)
                ]
            )
            self.head = nn.Sequential(
                nn.Linear(channels[-1], skeleton_embedding_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )

        def forward(self, skeleton: Any) -> Any:
            values = skeleton.permute(0, 3, 1, 2).contiguous()
            values = self.blocks(values)
            values = values.mean(dim=(2, 3))
            return self.head(values)

    class FeatureMLPBranch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(feature_dim, feature_hidden_dim),
                nn.BatchNorm1d(feature_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(feature_hidden_dim, feature_embedding_dim),
                nn.ReLU(inplace=True),
            )

        def forward(self, features: Any) -> Any:
            return self.net(features)

    class STGCNFeatureClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.skeleton_branch = SkeletonSTGCNBranch(coco17_adjacency())
            self.feature_branch = FeatureMLPBranch()
            fusion_dim = skeleton_embedding_dim + feature_embedding_dim
            self.classifier = nn.Sequential(
                nn.Linear(fusion_dim, fusion_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(fusion_hidden_dim, 2),
            )

        def forward(self, skeleton: Any, features: Any) -> Any:
            skeleton_embedding = self.skeleton_branch(skeleton)
            feature_embedding = self.feature_branch(features)
            fused = torch.cat((skeleton_embedding, feature_embedding), dim=1)
            return self.classifier(fused)

    return STGCNFeatureClassifier()
