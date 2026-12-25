"""One shared encoder, ordered feature fusion, and a four-class MLP head."""
from contextlib import nullcontext

import torch
from torch import nn
from transformers import Dinov2Config, Dinov2Model


class PairedDINO(nn.Module):
    """Map B before/after building pairs to B sets of four class logits.

    Both dates share one backbone. For DINOv2-base, each CLS feature has 768
    values; [before, after, absolute difference] therefore has 2304 values.
    """
    def __init__(self, backbone, unfreeze_last_n=0, head_width=256, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.unfreeze_last_n = unfreeze_last_n
        layers = backbone.encoder.layer
        if not 0 <= unfreeze_last_n <= len(layers):
            raise ValueError(f"unfreeze_last_n must be between 0 and {len(layers)}")
        if head_width <= 0 or not 0 <= dropout < 1:
            raise ValueError("Invalid head width or dropout")
        backbone.requires_grad_(False)
        if unfreeze_last_n:
            for layer in layers[-unfreeze_last_n:]:
                layer.requires_grad_(True)
            backbone.layernorm.requires_grad_(True)
        width = 3 * backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, head_width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(head_width, 4),
        )
        self.train(self.training)

    @classmethod
    def from_local(cls, path, **kwargs):
        return cls(Dinov2Model.from_pretrained(path, local_files_only=True), **kwargs)

    @classmethod
    def from_checkpoint_config(cls, config):
        return cls(Dinov2Model(Dinov2Config(**config['backbone_config'])),
                   unfreeze_last_n=config['unfreeze_last_n'],
                   head_width=config['head_width'], dropout=config['dropout'])

    def train(self, mode=True):
        super().train(mode)
        # Frozen blocks remain deterministic even while the head is training.
        self.backbone.eval()
        if self.unfreeze_last_n:
            for layer in self.backbone.encoder.layer[-self.unfreeze_last_n:]:
                layer.train(mode)
            self.backbone.layernorm.train(mode)
        return self

    def pair_features(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        """Accept matching [B, 3, H, W] tensors and return [B, 3 * hidden_size]."""
        if before.ndim != 4 or after.ndim != 4 or before.shape != after.shape:
            raise ValueError('Before/after tensors must have the same [B, 3, H, W] shape')
        batch_size, channels, _, _ = before.shape
        if batch_size == 0 or channels != 3:
            raise ValueError('Expected a nonempty batch of RGB building pairs')
        context = torch.no_grad() if not self.unfreeze_last_n else nullcontext()
        with context:
            # Batch dimension: B before images followed by their B after images.
            tokens = self.backbone(pixel_values=torch.cat([before, after], dim=0)).last_hidden_state
            features = tokens[:, 0]  # CLS token summarizes each individual image.
            pre, post = features[:batch_size], features[batch_size:]
        return torch.cat([pre, post, (post - pre).abs()], dim=1)

    def forward(self, before, after):
        return self.head(self.pair_features(before, after))  # Raw logits, not softmax.
