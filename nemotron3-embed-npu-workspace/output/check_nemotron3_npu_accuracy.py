"""Compare Ascend embeddings with CUDA vectors or NVIDIA's published scores."""

import argparse
import ast
import hashlib
import json
import os
import re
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
SCORE_ATOL = 0.01


def model_card_reference(card):
    code = re.search(r"^### Transformers\s*\n.*?```python\n(.*?)```", card, re.M | re.S)
    output = re.search(
        r"<summary>Transformers Expected Output</summary>\s*```text\n(.*?)```",
        card,
        re.S,
    )
    if code is None or output is None:
        raise ValueError(
            "Expected the Transformers example and output in the NVIDIA model card."
        )

    lists = []
    for name in ("QUERIES", "DOCUMENTS"):
        assignment = re.search(rf"^{name}\s*=\s*\[\s*\n(.*?)^\]", code[1], re.M | re.S)
        if assignment is None:
            raise ValueError(f"Missing {name} in the NVIDIA model card example.")
        values = re.findall(r'"((?:\\.|[^"\\])*)"', assignment[1], re.S)
        # The model card uses a literal line break inside the last document.
        lists.append(
            [ast.literal_eval('"' + value.replace("\n", r"\n") + '"') for value in values]
        )
    queries, documents = lists
    rows = re.findall(r"^q\[(\d+)\][ \t]+(.+)$", output[1], re.M)
    scores = [[float(value) for value in row.split()] for _, row in rows]
    if (
        len(queries) != 4
        or len(documents) != 4
        or [index for index, _ in rows] != ["0", "1", "2", "3"]
        or any(len(row) != 4 for row in scores)
    ):
        raise ValueError("Expected four queries, four documents and a 4 × 4 score matrix.")
    texts = ["query: " + query for query in queries] + [
        "passage: " + document for document in documents
    ]
    return texts, len(queries), scores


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


def ascend_embeddings(model_path, revision, texts):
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
        forward = engine.encode(texts)
        reverse = engine.encode(texts[::-1])
        singles = [engine.encode([text])[0] for text in texts]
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
    mode.add_argument(
        "--nvidia-model-card",
        type=Path,
        help="Raw NVIDIA README.md with published CUDA scores",
    )
    args = parser.parse_args()

    texts, query_count = TEXTS, len(TEXTS) // 2
    if args.nvidia_model_card:
        try:
            card_bytes = args.nvidia_model_card.read_bytes()
            card = card_bytes.decode("utf-8").replace("\r\n", "\n")
            texts, query_count, published_scores = model_card_reference(card)
            reference_scores = torch.tensor(published_scores, dtype=torch.float32)
            if not torch.isfinite(reference_scores).all():
                raise ValueError("NVIDIA model card scores must be finite.")
        except (OSError, SyntaxError, ValueError) as error:
            parser.error(str(error))

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, revision=args.revision, padding_side="left"
    )
    batch = tokenizer(texts, padding=True, return_tensors="pt")
    token_ids = [
        ids[mask.bool()].tolist()
        for ids, mask in zip(batch.input_ids, batch.attention_mask)
    ]
    result = {
        "texts": texts,
        "revision": args.revision,
        "token_ids": token_ids,
        "lengths": [len(ids) for ids in token_ids],
        "torch_version": torch.__version__,
    }

    if args.cuda_reference:
        if not torch.cuda.is_available():
            raise SystemExit("--cuda-reference requires a CUDA device.")
        actual = cuda_embeddings(args.model_path, args.revision, batch)
        if actual.shape != (len(texts), 2048) or not torch.isfinite(actual).all():
            raise SystemExit("Invalid CUDA reference embeddings.")
        result.update(
            device=torch.cuda.get_device_name(),
            dtype="float32",
            embeddings=actual.tolist(),
            query_passage_scores=(actual[:query_count] @ actual[query_count:].T).tolist(),
        )
    else:
        if args.compare_to:
            reference = json.loads(args.compare_to.read_text(encoding="utf-8"))
            for field in ("texts", "revision", "token_ids"):
                if reference[field] != result[field]:
                    raise SystemExit(f"CUDA reference has different {field}.")
            expected = torch.tensor(reference["embeddings"], dtype=torch.float32)
            if expected.shape != (len(texts), 2048) or not torch.isfinite(expected).all():
                raise SystemExit("Invalid CUDA reference embeddings.")
            reference_scores = expected[:query_count] @ expected[query_count:].T

        actual, reordered, singles = ascend_embeddings(
            args.model_path, args.revision, texts
        )
        for embeddings in (actual, reordered, singles):
            if embeddings.shape != (len(texts), 2048) or not torch.isfinite(embeddings).all():
                raise SystemExit("Invalid embedding shape or non-finite values.")

        max_norm_error = (actual.norm(dim=-1) - 1).abs().max().item()
        reorder_error = (actual - reordered).abs().max().item()
        single_error = (actual - singles).abs().max().item()
        single_cosine = F.cosine_similarity(actual, singles, dim=-1).min().item()
        scores = actual[:query_count] @ actual[query_count:].T
        single_scores = singles[:query_count] @ singles[query_count:].T
        single_score_error = (scores - single_scores).abs().max().item()
        top1 = scores.argmax(dim=-1).tolist()
        single_top1 = single_scores.argmax(dim=-1).tolist()
        reference_top1 = reference_scores.argmax(dim=-1).tolist()
        result.update(
            backend="ascend",
            use_fia=os.getenv("ASCEND_USE_FIA", "0"),
            dtype="bfloat16",
            max_norm_error=max_norm_error,
            reordered_batch_max_diff=reorder_error,
            singleton_batch_max_diff=single_error,
            singleton_batch_min_cosine=single_cosine,
            singleton_batch_max_score_diff=single_score_error,
            query_passage_scores=scores.tolist(),
            cuda_query_passage_scores=reference_scores.tolist(),
            top1=top1,
            singleton_top1=single_top1,
            cuda_top1=reference_top1,
        )
        if args.nvidia_model_card:
            score_error = (scores - reference_scores).abs().max().item()
            result.update(
                reference_device="NVIDIA CUDA BF16 (model card)",
                reference_file=str(args.nvidia_model_card),
                reference_sha256=hashlib.sha256(card_bytes).hexdigest(),
                max_abs_score_error=score_error,
                score_atol=SCORE_ATOL,
            )
            reference_passed = score_error <= SCORE_ATOL
        else:
            cosines = F.cosine_similarity(actual, expected, dim=-1)
            result.update(
                reference_device=reference["device"],
                reference_file=str(args.compare_to),
                min_cosine_vs_cuda_fp32=cosines.min().item(),
                cosines_vs_cuda_fp32=cosines.tolist(),
                max_abs_error_vs_cuda_fp32=(actual - expected).abs().max().item(),
            )
            reference_passed = cosines.min().item() >= MIN_COSINE
        result["passed"] = (
            reference_passed
            and max_norm_error <= NORM_ATOL
            and reorder_error <= BATCH_ATOL
            # Different batch shapes can select different BF16 kernels. Check
            # embedding direction and retrieval, and retain elementwise drift.
            and single_cosine >= MIN_COSINE
            and single_score_error <= SCORE_ATOL
            and top1 == single_top1 == reference_top1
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
