"""MiniLM cross-encoder: reads a candidate line with its neighbours and judges if it explains the failure."""
import os

import numpy as np
import torch

os.environ["USE_HUB_KERNELS"] = "NO"  # transformers would otherwise download and run compiled kernels
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = "sentence-transformers/all-MiniLM-L6-v2"
CANDIDATES = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def pair(lines: list[str], i: int) -> tuple[str, str]:
    before = " / ".join(line.strip()[:100] for line in lines[max(0, i - 3):i])
    after = " / ".join(line.strip()[:100] for line in lines[i + 1:i + 4])
    return lines[i].strip()[:250] or "(blank)", f"{before} >>> {after}"


def batches(tokenizer, pairs, order, size):
    for at in range(0, len(order), size):
        chosen = order[at:at + size]
        a, b = zip(*(pairs[i] for i in chosen))
        yield chosen, tokenizer(list(a), list(b), truncation=True, max_length=192, padding=True, return_tensors="pt").to(DEVICE)


def train(pairs: list[tuple[str, str]], y: np.ndarray, epochs: int = 2, size: int = 64, seed: int = 0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).to(DEVICE)
    steps = epochs * -(-len(y) // size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-4, total_steps=steps, pct_start=0.1)
    target = torch.tensor(y, dtype=torch.float32, device=DEVICE)
    model.train()
    for _ in range(epochs):
        for chosen, batch in batches(tokenizer, pairs, rng.permutation(len(y)), size):
            with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == "cuda"):  # bfloat16 is very slow on most CPUs
                logits = model(**batch).logits[:, 0]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target[chosen])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
    return tokenizer, model.eval()


def load(folder):
    """The shipped weights are half precision to keep the repo small; CPUs need them widened."""
    model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32)
    return AutoTokenizer.from_pretrained(folder), model.to(DEVICE).eval()


@torch.inference_mode()
def score(tokenizer, model, pairs) -> np.ndarray:
    out = np.empty(len(pairs), dtype=np.float32)
    order = np.argsort([len(a) + len(b) for a, b in pairs])  # similar lengths together, less padding
    for chosen, batch in batches(tokenizer, pairs, order, 256):
        with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == "cuda"):  # bfloat16 is very slow on most CPUs
            out[chosen] = torch.sigmoid(model(**batch).logits[:, 0].float()).cpu().numpy()
    return out


def rerank(tokenizer, model, lines: list[str], first: np.ndarray) -> np.ndarray:
    """Average both models on the best candidates; other lines keep a score below all of them."""
    top = np.argsort(-first)[:CANDIDATES]
    scores = first * 1e-3
    scores[top] = 1e-3 + (first[top] + score(tokenizer, model, [pair(lines, i) for i in top])) / 2
    return scores
