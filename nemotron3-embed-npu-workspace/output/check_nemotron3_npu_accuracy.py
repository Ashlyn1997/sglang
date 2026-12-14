"""Generate a CUDA FP32 reference or compare Ascend BF16 embeddings with it."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

TEXTS = [
    "query: What is the capital of France?",
    "query: Why do leaves change color in autumn?",
    "query: How do I reset my router?",
    "passage: Paris is the capital of France.",
    "passage: In autumn, shorter days and colder temperatures reduce chlorophyll "
    "production. As the green pigment breaks down, yellow and orange pigments "
    "that were already present in the leaves become visible.",
    "passage: To restart a home router, unplug it from power, wait thirty "
    "seconds, and plug it back in. Use the recessed reset button only when "
    "you intend to restore factory settings.",
]

MIN_COSINE = 0.999
NORM_ATOL = 1e-5
BATCH_ATOL = 1e-5


@torch.inference_mode()
def cuda_embeddings(model_path, revision, batch):
    model = (
        AutoModel.from_pretrained(
            model_path,
            revision=revision,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    batch = batch.to("cuda")
    mask = batch.attention_mask
    position_ids = (mask.cumsum(dim=1) - 1).clamp_min(0)
    hidden = model(
        **batch, position_ids=position_ids, use_cache=False
    ).last_hidden_state
    pooled = hidden.float().masked_fill(~mask.bool().unsqueeze(-1), 0).sum(dim=1)
    return F.normalize(pooled / mask.sum(dim=1, keepdim=True), dim=-1).cpu()


def ascend_embeddings(model_path, revision):
    from sglang import Engine

    engine = Engine(
        model_path=model_path,
        revision=revision,
        device="npu",
        attention_backend="ascend",
        dtype="bfloat16",
        enable_tokenizer_batch_encode=True,
        context_length=512,
        max_total_tokens=4096,
        mem_fraction_static=0.3,
    )
    try:
        forward = engine.encode(TEXTS)
        reverse = engine.encode(TEXTS[::-1])
        singles = [engine.encode([text])[0] for text in TEXTS]
    finally:
        engine.shutdown()

    def embeddings(results):
        return torch.tensor([row["embedding"] for row in results], dtype=torch.float32)

    return embeddings(forward), embeddings(reverse[::-1]), embeddings(singles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path")
    parser.add_argument("--revision")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cuda-reference", action="store_true")
    mode.add_argument(
        "--compare-to", type=Path, help="JSON generated with --cuda-reference"
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, revision=args.revision, padding_side="left"
    )
    batch = tokenizer(TEXTS, padding=True, return_tensors="pt")
    token_ids = [
        ids[mask.bool()].tolist()
        for ids, mask in zip(batch.input_ids, batch.attention_mask)
    ]
    result = {
        "texts": TEXTS,
        "revision": args.revision,
        "token_ids": token_ids,
        "lengths": [len(ids) for ids in token_ids],
        "torch_version": torch.__version__,
    }

    if args.cuda_reference:
        if not torch.cuda.is_available():
            raise SystemExit("--cuda-reference requires a CUDA device.")
        actual = cuda_embeddings(args.model_path, args.revision, batch)
        if actual.shape != (len(TEXTS), 2048) or not torch.isfinite(actual).all():
            raise SystemExit("Invalid CUDA reference embeddings.")
        result.update(
            device=torch.cuda.get_device_name(),
            dtype="float32",
            embeddings=actual.tolist(),
            query_passage_scores=(actual[:3] @ actual[3:].T).tolist(),
        )
    else:
        reference = json.loads(args.compare_to.read_text(encoding="utf-8"))
        for field in ("texts", "revision", "token_ids"):
            if reference[field] != result[field]:
                raise SystemExit(f"CUDA reference has different {field}.")
        expected = torch.tensor(reference["embeddings"], dtype=torch.float32)
        actual, reordered, singles = ascend_embeddings(args.model_path, args.revision)
        for embeddings in (expected, actual, reordered, singles):
            if embeddings.shape != (len(TEXTS), 2048) or not torch.isfinite(
                embeddings
            ).all():
                raise SystemExit("Invalid embedding shape or non-finite values.")

        cosines = F.cosine_similarity(actual, expected, dim=-1)
        max_norm_error = (actual.norm(dim=-1) - 1).abs().max().item()
        reorder_error = (actual - reordered).abs().max().item()
        single_error = (actual - singles).abs().max().item()
        scores = actual[:3] @ actual[3:].T
        reference_scores = expected[:3] @ expected[3:].T
        top1 = scores.argmax(dim=-1).tolist()
        reference_top1 = reference_scores.argmax(dim=-1).tolist()
        result.update(
            backend="ascend",
            use_fia=os.getenv("ASCEND_USE_FIA", "0"),
            dtype="bfloat16",
            reference_device=reference["device"],
            reference_file=str(args.compare_to),
            min_cosine_vs_cuda_fp32=cosines.min().item(),
            cosines_vs_cuda_fp32=cosines.tolist(),
            max_abs_error_vs_cuda_fp32=(actual - expected).abs().max().item(),
            max_norm_error=max_norm_error,
            reordered_batch_max_diff=reorder_error,
            singleton_batch_max_diff=single_error,
            query_passage_scores=scores.tolist(),
            cuda_query_passage_scores=reference_scores.tolist(),
            top1=top1,
            cuda_top1=reference_top1,
            passed=(
                cosines.min().item() >= MIN_COSINE
                and max_norm_error <= NORM_ATOL
                and max(reorder_error, single_error) <= BATCH_ATOL
                and top1 == reference_top1
            ),
        )

    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "embeddings"},
            indent=2,
        )
    )
    if not result.get("passed", True):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
