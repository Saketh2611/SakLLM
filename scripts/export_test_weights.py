"""Export a deterministic tiny model for local inference smoke tests."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel


VOCAB_SIZE = 128
HIDDEN_SIZE = 32
INTERMEDIATE_SIZE = 64
NUM_LAYERS = 2
NUM_HEADS = 4
NUM_KV_HEADS = 4
MAX_SEQ_LEN = 128


def deterministic(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scale = 0.02
    return rng.normal(0.0, scale, size=shape).astype(np.float32)


def export(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "vocab_size": VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": NUM_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "max_position_embeddings": MAX_SEQ_LEN,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    tensors = {
        "tok_embeddings.weight": deterministic((VOCAB_SIZE, HIDDEN_SIZE), 1),
        "norm.weight": np.ones(HIDDEN_SIZE, dtype=np.float32),
        "output.weight": deterministic((VOCAB_SIZE, HIDDEN_SIZE), 2),
    }

    for layer in range(NUM_LAYERS):
        prefix = f"layers.{layer}"
        tensors[f"{prefix}.attention_norm.weight"] = np.ones(HIDDEN_SIZE, dtype=np.float32)
        tensors[f"{prefix}.attention.wq.weight"] = deterministic((HIDDEN_SIZE, HIDDEN_SIZE), 100 + layer)
        tensors[f"{prefix}.attention.wk.weight"] = deterministic((NUM_KV_HEADS * (HIDDEN_SIZE // NUM_HEADS), HIDDEN_SIZE), 200 + layer)
        tensors[f"{prefix}.attention.wv.weight"] = deterministic((NUM_KV_HEADS * (HIDDEN_SIZE // NUM_HEADS), HIDDEN_SIZE), 300 + layer)
        tensors[f"{prefix}.attention.wo.weight"] = deterministic((HIDDEN_SIZE, HIDDEN_SIZE), 400 + layer)
        tensors[f"{prefix}.ffn_norm.weight"] = np.ones(HIDDEN_SIZE, dtype=np.float32)
        tensors[f"{prefix}.feed_forward.w1.weight"] = deterministic((INTERMEDIATE_SIZE, HIDDEN_SIZE), 500 + layer)
        tensors[f"{prefix}.feed_forward.w2.weight"] = deterministic((HIDDEN_SIZE, INTERMEDIATE_SIZE), 600 + layer)
        tensors[f"{prefix}.feed_forward.w3.weight"] = deterministic((INTERMEDIATE_SIZE, HIDDEN_SIZE), 700 + layer)

    save_file(tensors, str(output_dir / "model.safetensors"))

    vocab = {"<unk>": 0, "<pad>": 1}
    next_id = 2
    for code in range(32, 127):
        vocab.setdefault(chr(code), next_id)
        next_id += 1
    while next_id < VOCAB_SIZE:
        vocab[f"<unused_{next_id}>"] = next_id
        next_id += 1

    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.save(str(output_dir / "tokenizer.json"))

    print(f"Exported tiny model to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "tiny-llama",
    )
    args = parser.parse_args()
    export(args.output_dir)


if __name__ == "__main__":
    main()
