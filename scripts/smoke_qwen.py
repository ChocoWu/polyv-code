"""Real Transformers Qwen tiny random model, no network or pretrained weights."""
import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from polyv.model import PolyV, PolyVConfig

torch.manual_seed(42)
config = Qwen2_5_VLConfig(
    text_config={"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
                 "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                 "rope_scaling": {"type": "default", "mrope_section": [1, 1, 2]}},
    vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 64,
                   "num_heads": 4, "out_hidden_size": 32, "fullatt_block_indexes": [0],
                   "patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 2},
    image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63)
config._attn_implementation = "eager"
model = PolyV(Qwen2_5_VLForConditionalGeneration(config),
              PolyVConfig(moe_layers=(0,), synergy_token_id=59, num_synergy_tokens=2,
                          video_dim=5, geometry_dim=7))
model.set_stage("stage2_1")
ids = torch.tensor([[1, 62, 60, 60, 60, 60, 63, 59, 59, 3, 4, 2]])
labels = ids.clone()
labels[:, :9] = -100
result = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
               pixel_values=torch.randn(16, 3*2*14*14), image_grid_thw=torch.tensor([[1,4,4]]),
               geometry={"xyz": torch.randn(4,3), "valid": torch.ones(4,dtype=torch.bool)},
               teacher_targets={"video": torch.randn(1,5), "geometry": torch.randn(1,7)})
result["loss"].backward()
assert torch.isfinite(result["loss"])
assert model.moes[0].router.weight.grad is not None
assert next(model.alignment.parameters()).grad is not None
# Answer-only CE and last-position logits must match HF's own full-logit forward.
visual = {"pixel_values": torch.randn(16, 3*2*14*14), "image_grid_thw": torch.tensor([[1,4,4]])}
with torch.no_grad():
    reference = model.backbone(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                               use_cache=False, **visual)
    ours = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, **visual)
    last = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=1, **visual)
torch.testing.assert_close(ours["losses"]["ce"], reference.loss)
torch.testing.assert_close(last["outputs"].logits, reference.logits[:, -1:])
print("Real tiny Qwen multimodal forward/backward OK", {k: float(v.detach()) for k,v in result["losses"].items()})
