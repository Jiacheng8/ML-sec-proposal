"""Frozen image encoders. Input: [B,3,224,224] float in [0,1]. Output: L2-normalized pooled embedding."""
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, CLIPVisionModelWithProjection, SiglipVisionModel

# Normalization constants from each model's preprocessor_config.json
_NORM = {
    "dinov2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "siglip": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}


class Encoder(nn.Module):
    def __init__(self, name, model_id, device="cuda", dtype=torch.float16):
        super().__init__()
        self.name = name
        if name == "dinov2":
            self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype)
        elif name == "siglip":
            self.model = SiglipVisionModel.from_pretrained(model_id, torch_dtype=dtype)
        elif name == "clip":
            self.model = CLIPVisionModelWithProjection.from_pretrained(model_id, torch_dtype=dtype)
        else:
            raise ValueError(name)
        self.model.eval().requires_grad_(False).to(device)
        mean, std = _NORM[name]
        self.register_buffer("mean", torch.tensor(mean, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, device=device).view(1, 3, 1, 1))
        self.dtype = dtype

    @torch.no_grad()
    def forward(self, x):
        return self.embed(x)

    def embed(self, x):
        """Same as forward, but differentiable w.r.t. x (used by the adaptive attack)."""
        x = ((x.float() - self.mean) / self.std).to(self.dtype)
        out = self.model(pixel_values=x)
        # dinov2: layernormed CLS token; siglip: attention-pool head; clip: projected CLS (= get_image_features)
        emb = out.image_embeds if self.name == "clip" else out.pooler_output
        return F.normalize(emb.float(), dim=-1)


def load_encoders(names, cfg, device="cuda"):
    dtype = getattr(torch, cfg["proxygate"].get("dtype", "float16"))
    return {n: Encoder(n, cfg["encoders"][n], device=device, dtype=dtype) for n in names}
