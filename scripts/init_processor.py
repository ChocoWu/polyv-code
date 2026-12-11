"""Add the <synergy> token once and save the shared initial model/processor.

Qwen2.5-VL pads its embedding matrix (152064 rows) beyond the tokenizer (151665 tokens),
so the new id falls on an unused, never-trained row. The matrix is kept at its size
(grown only if needed) and that row is set to the mean token embedding. The embedding
matrix itself stays frozen; Stage 2-1 trains a separate synergy embedding initialized
from this row (polyv.model.SynergyEmbedding). The output head row is left as is:
<synergy> is never a training target.
"""
import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    processor = AutoProcessor.from_pretrained(args.backbone)
    tokenizer = processor.tokenizer
    known = len(tokenizer)
    # Keep Qwen's existing special tokens (vision/chat markers) registered as special.
    tokenizer.add_special_tokens({"additional_special_tokens": ["<synergy>"]},
                                 replace_additional_special_tokens=False)
    token = tokenizer.convert_tokens_to_ids("<synergy>")
    if token != known:
        raise ValueError(f"Expected new id {known}, got {token}; was <synergy> already added?")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.backbone, dtype="auto")
    embeddings = model.get_input_embeddings().weight
    if token >= embeddings.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
        embeddings = model.get_input_embeddings().weight
    with torch.no_grad():
        before = embeddings[token].float().norm().item()
        embeddings[token] = embeddings[:known].float().mean(0).to(embeddings.dtype)
    typical = embeddings[:known].float().norm(dim=-1).median().item()
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)
    print(f"embedding rows: {embeddings.shape[0]} (tokenizer {len(tokenizer)})")
    print(f"<synergy> row norm: before {before:.4f}, after {embeddings[token].float().norm().item():.4f}, "
          f"median token norm {typical:.4f}")
    print("synergy_token_id:", token)


if __name__ == "__main__":
    main()
