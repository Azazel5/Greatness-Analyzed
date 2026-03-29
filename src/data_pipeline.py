"""
Chunk 1: ingest one public-domain Gutenberg text, tokenize with Llama 3 8B,
and save fixed-length token windows for downstream activation harvesting.

Requires Hugging Face access to the gated `meta-llama/Meta-Llama-3-8B` repo:
set `HF_TOKEN` in the environment (or run `huggingface-cli login`).
"""

from __future__ import annotations

import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer, PreTrainedTokenizer

# --- Hardcoded source: The Autobiography of Andrew Carnegie (Project Gutenberg) ---
GUTENBERG_ID = 17976
GUTENBERG_PLAIN_URL = (
    f"https://www.gutenberg.org/cache/epub/{GUTENBERG_ID}/pg{GUTENBERG_ID}.txt"
)

LLAMA_MODEL_ID = "meta-llama/Meta-Llama-3-8B"
CHUNK_SIZE_TOKENS = 256

# Repo root = parent of `src/`
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_OUT_FILE = DEFAULT_OUT_DIR / f"gutenberg_{GUTENBERG_ID}_chunks_{CHUNK_SIZE_TOKENS}.pt"


@dataclass(frozen=True)
class PipelineConfig:
    gutenberg_url: str = GUTENBERG_PLAIN_URL
    tokenizer_id: str = LLAMA_MODEL_ID
    chunk_size: int = CHUNK_SIZE_TOKENS
    out_path: Path = DEFAULT_OUT_FILE


def download_gutenberg_text(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Greatness-Analyzed/1.0 (educational research)"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


def strip_gutenberg_boilerplate(text: str) -> str:
    """Keep only the body between standard Gutenberg markers when present."""
    start_markers = (
        r"\*\*\*\s*START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK",
        r"\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK",
    )
    end_markers = (
        r"\*\*\*\s*END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK",
        r"\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK",
    )

    lower = text
    start_idx = 0
    for pat in start_markers:
        m = re.search(pat, lower, flags=re.IGNORECASE)
        if m:
            line_end = text.find("\n", m.end())
            start_idx = len(text) if line_end == -1 else line_end + 1
            break

    end_idx = len(text)
    tail = text[start_idx:]
    for pat in end_markers:
        m = re.search(pat, tail, flags=re.IGNORECASE)
        if m:
            end_idx = start_idx + m.start()
            break

    body = text[start_idx:end_idx]
    return body


def clean_text(body: str) -> str:
    body = body.replace("\r\n", "\n").replace("\r", "\n")
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def tokenize_full_text(tokenizer: PreTrainedTokenizer, text: str) -> list[int]:
    # Single stream of subword IDs; no BOS/EOS injected per chunk (downstream can add if needed).
    enc = tokenizer(text, add_special_tokens=False, return_attention_mask=False)
    ids = enc["input_ids"]
    if not isinstance(ids, list):
        raise TypeError("Expected list input_ids from tokenizer")
    return ids


def chunk_token_ids(token_ids: list[int], chunk_size: int) -> torch.Tensor:
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    n_full = len(token_ids) // chunk_size
    if n_full == 0:
        raise ValueError(
            f"Text yields only {len(token_ids)} tokens; need at least {chunk_size} "
            "for one chunk. Try a longer source or smaller chunk_size."
        )
    trimmed = token_ids[: n_full * chunk_size]
    tensor = torch.tensor(trimmed, dtype=torch.long).view(n_full, chunk_size)
    return tensor


def run_pipeline(cfg: PipelineConfig | None = None) -> Path:
    cfg = cfg or PipelineConfig()

    print(f"Downloading: {cfg.gutenberg_url}")
    raw = download_gutenberg_text(cfg.gutenberg_url)
    body = strip_gutenberg_boilerplate(raw)
    cleaned = clean_text(body)
    print(f"Cleaned body length: {len(cleaned)} characters")

    token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_id, token=token)
    ids = tokenize_full_text(tokenizer, cleaned)
    print(f"Total tokens (no special tokens): {len(ids)}")

    chunks = chunk_token_ids(ids, cfg.chunk_size)
    print(f"Chunks: {chunks.shape[0]} x {chunks.shape[1]}")

    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_ids": chunks,
        "meta": {
            "gutenberg_id": GUTENBERG_ID,
            "gutenberg_url": cfg.gutenberg_url,
            "tokenizer_id": cfg.tokenizer_id,
            "chunk_size": cfg.chunk_size,
            "num_chunks": int(chunks.shape[0]),
            "vocab_size": tokenizer.vocab_size,
        },
    }
    torch.save(payload, cfg.out_path)
    print(f"Wrote {cfg.out_path}")
    return cfg.out_path


if __name__ == "__main__":
    run_pipeline()
