"""
Frozen teachers for coarse distillation: V-JEPA 2 (video) and VGGT (geometry).
"""
import numpy as np
import torch
from PIL import Image

VIDEO_DEFAULT = "facebook/vjepa2-vitl-fpc64-256"
GEOMETRY_DEFAULT = "facebook/VGGT-1B"


class VJEPA2Teacher:
    """Encoder of V-JEPA 2 (tubelet 2x16x16, 3D-RoPE); predictor skipped."""

    def __init__(self, model_id=VIDEO_DEFAULT, revision=None, device="cuda", dtype=torch.bfloat16):
        from transformers import AutoModel, AutoVideoProcessor
        self.processor = AutoVideoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModel.from_pretrained(model_id, revision=revision, dtype=dtype).to(device).eval()
        self.device = device
        self.dim = self.model.config.hidden_size
        self.meta = {"teacher": "V-JEPA 2", "model": model_id, "revision": revision,
                     "commit": getattr(self.model.config, "_commit_hash", None),
                     "features": "encoder last_hidden_state, mean over all spatio-temporal tokens",
                     "preprocess": "AutoVideoProcessor defaults (resize 292, centre crop 256)",
                     "dim": self.dim}

    @torch.no_grad()
    def __call__(self, frames):
        if len(frames) % 2:
            frames = frames + frames[-1:]  # tubelet size 2
        video = torch.from_numpy(np.stack([np.asarray(f.convert("RGB")) for f in frames])).permute(0, 3, 1, 2)
        inputs = self.processor(videos=[video], return_tensors="pt").to(self.device)
        tokens = self.model.get_vision_features(inputs["pixel_values_videos"])
        return tokens[0].float().mean(0).cpu()


def vggt_preprocess(images, target=518):
    """VGGT 'crop' preprocessing (vggt.utils.load_fn) on PIL images -> [S, 3, H, W] in [0, 1]."""
    tensors = []
    for image in images:
        image = image.convert("RGB")
        height = round(image.height * (target / image.width) / 14) * 14
        array = np.asarray(image.resize((target, height), Image.BICUBIC), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        if height > target:
            start = (height - target) // 2
            tensor = tensor[:, start:start + target]
        tensors.append(tensor)
    if len({t.shape for t in tensors}) != 1:
        raise ValueError("VGGT views must share one size; resize views consistently")
    return torch.stack(tensors)


class VGGTTeacher:
    """VGGT aggregator (alternating frame/global attention); camera/depth heads unused."""

    def __init__(self, model_id=GEOMETRY_DEFAULT, revision=None, device="cuda", dtype=torch.bfloat16):
        try:
            from vggt.models.vggt import VGGT
        except ImportError as error:
            raise ImportError("Install VGGT: pip install --no-deps "
                              "git+https://github.com/facebookresearch/vggt@a288dd0f14786c93483e45524328726ab7b1b4ce"
                              " && pip install einops") from error
        self.model = VGGT.from_pretrained(model_id, revision=revision).to(device).eval()
        self.device, self.dtype = device, dtype
        self.dim = 2 * self.model.aggregator.camera_token.shape[-1]
        self.meta = {"teacher": "VGGT", "model": model_id, "revision": revision,
                     "features": "aggregator final layer [frame || global] patch tokens, mean over views and patches",
                     "preprocess": "width 518, height to multiple of 14, centre crop to 518 (VGGT 'crop')",
                     "dim": self.dim}

    @torch.no_grad()
    def __call__(self, views):
        images = vggt_preprocess(views).to(self.device)
        with torch.autocast("cuda", dtype=self.dtype):
            outputs, patch_start = self.model.aggregator(images[None])
        last = [o for o in outputs if o is not None][-1]  # final layer is always cached
        return last[0, :, patch_start:].float().mean((0, 1)).cpu()


TEACHERS = {"video": (VJEPA2Teacher, VIDEO_DEFAULT), "geometry": (VGGTTeacher, GEOMETRY_DEFAULT)}
