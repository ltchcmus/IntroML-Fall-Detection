from typing import Any


def build_bigru_model(feature_dim: int, config: dict[str, Any] | None = None) -> Any:
    import torch
    from torch import nn

    cfg = config or {}
    input_dim = int(cfg.get("skeleton_input_dim", 51))
    hidden_dim = int(cfg.get("gru_hidden_dim", 128))
    num_layers = int(cfg.get("gru_num_layers", 2))
    bidirectional = bool(cfg.get("bidirectional", True))
    feature_hidden_dim = int(cfg.get("feature_hidden_dim", 64))
    fusion_hidden_dim = int(cfg.get("fusion_hidden_dim", 128))
    gru_dropout = float(cfg.get("gru_dropout", 0.3))
    classifier_dropout = float(cfg.get("classifier_dropout", 0.4))

    class BiGRUFallDetector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bidirectional = bidirectional
            self.gru = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=gru_dropout if num_layers > 1 else 0.0,
            )
            self.feature_mlp = nn.Sequential(
                nn.Linear(feature_dim, feature_hidden_dim),
                nn.BatchNorm1d(feature_hidden_dim),
                nn.ReLU(),
                nn.Dropout(classifier_dropout),
                nn.Linear(feature_hidden_dim, feature_hidden_dim),
                nn.BatchNorm1d(feature_hidden_dim),
                nn.ReLU(),
            )
            skeleton_dim = hidden_dim * (2 if bidirectional else 1)
            self.classifier = nn.Sequential(
                nn.Linear(skeleton_dim + feature_hidden_dim, fusion_hidden_dim),
                nn.BatchNorm1d(fusion_hidden_dim),
                nn.ReLU(),
                nn.Dropout(classifier_dropout),
                nn.Linear(fusion_hidden_dim, 1),
            )

        def forward(self, skeleton: Any, features: Any) -> Any:
            batch_size = skeleton.shape[0]
            sequence = skeleton.reshape(batch_size, skeleton.shape[1], input_dim)
            _, hidden = self.gru(sequence)
            if self.bidirectional:
                skeleton_embedding = torch.cat((hidden[-2], hidden[-1]), dim=1)
            else:
                skeleton_embedding = hidden[-1]
            feature_embedding = self.feature_mlp(features)
            return self.classifier(torch.cat((skeleton_embedding, feature_embedding), dim=1))

    return BiGRUFallDetector()
