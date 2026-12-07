import random
from collections import Counter

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from supportpilot.features.tfidf import tokenize

PAD, UNK = 0, 1


def build_vocab(texts: list[str], min_freq: int = 2) -> dict[str, int]:
    words: Counter[str] = Counter()
    vocab: dict[str, int] = {
        "<pad>": PAD,
        "<unk>": UNK,
    }
    for text in texts:
        token = tokenize(text)
        words.update(token)
    words = Counter({k: c for k, c in words.items() if c >= min_freq})
    words_sorted = sorted(words)
    for i, word in enumerate(words_sorted, start=2):
        vocab[word] = i
    return vocab


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    encoded: list[int] = []
    for word in tokenize(text):
        if word not in vocab:
            encoded.append(UNK)
        else:
            encoded.append(vocab[word])
    if not encoded:
        return [UNK]
    return encoded


def collate(batch: list[tuple[list[int], int]]) -> tuple[Tensor, Tensor, Tensor]:
    flat_ids: list[int] = []
    offsets: list[int] = []
    labels: list[int] = []
    start = 0
    for ids, label in batch:
        offsets.append(start)
        flat_ids.extend(ids)
        labels.append(label)
        start += len(ids)

    return (
        torch.tensor(flat_ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


class BagClassifier(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embed = nn.EmbeddingBag(vocab_size, dim, mode="mean")
        self.dropout = nn.Dropout(p=dropout)
        self.linear = nn.Linear(dim, n_classes)

    def forward(self, ids: Tensor, offsets: Tensor) -> Tensor:
        embeddings = self.embed(ids, offsets)
        dropped = self.dropout(embeddings)
        logits: Tensor = self.linear(dropped)
        return logits


def train_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[list[int], int]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    losses = []
    for ids, offsets, labels in loader:
        ids = ids.to(device)
        offsets = offsets.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(ids, offsets)
        loss = F.cross_entropy(logits, labels)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        losses.append(loss.item())

    return float(np.mean(losses))


def predict_logits(
    model: nn.Module,
    loader: DataLoader[tuple[list[int], int]],
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for ids, offsets, labels in loader:
            ids = ids.to(device)
            offsets = offsets.to(device)
            logits = model(ids, offsets)
            all_logits.append(logits.cpu())
            all_labels.append(labels)

    return torch.cat(all_logits), torch.cat(all_labels)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
