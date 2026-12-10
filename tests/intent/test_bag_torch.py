import pytest
import torch
from torch.utils.data import DataLoader

from supportpilot.intent.bag_torch import (
    PAD,
    UNK,
    BagClassifier,
    build_vocab,
    collate,
    encode,
    predict_logits,
    set_seed,
    train_epoch,
)

TEXTS = ["card declined", "card not working", "top up failed", "top up pending"] * 8
LABELS = [0, 0, 1, 1] * 8


def batches(vocab: dict[str, int]) -> DataLoader[tuple[list[int], int]]:
    items = [(encode(t, vocab), y) for t, y in zip(TEXTS, LABELS)]
    return DataLoader(items, batch_size=8, shuffle=True, collate_fn=collate)  # type: ignore[arg-type]


def test_vocab_reserves_pad_and_unk_then_alphabetical() -> None:
    vocab = build_vocab(["b a", "a b", "c"])
    assert vocab["<pad>"] == PAD and vocab["<unk>"] == UNK
    assert vocab["a"] == 2 and vocab["b"] == 3
    assert "c" not in vocab


def test_unknown_and_empty_text_map_to_unk() -> None:
    vocab = build_vocab(TEXTS)
    assert encode("zzzz", vocab) == [UNK]
    assert encode("", vocab) == [UNK]
    assert encode("???", vocab) == [UNK]


def test_encode_maps_each_word_and_unknown_words_to_unk() -> None:
    vocab = build_vocab(TEXTS)
    assert encode("card declined", vocab) == [vocab["card"], vocab["declined"]]
    assert encode("My card was declined", vocab) == [UNK, vocab["card"], UNK, vocab["declined"]]


def test_collate_flattens_ids_and_offsets() -> None:
    batch = [([5, 6], 0), ([7], 1), ([8, 9, 10], 1)]
    ids, offsets, labels = collate(batch)
    assert ids.tolist() == [5, 6, 7, 8, 9, 10]
    assert offsets.tolist() == [0, 2, 3]
    assert labels.tolist() == [0, 1, 1]


def test_forward_gives_one_row_of_logits_per_message() -> None:
    vocab = build_vocab(TEXTS)
    ids, offsets, _ = collate([(encode("card declined", vocab), 0), (encode("", vocab), 1)])
    model = BagClassifier(len(vocab), 2)
    logits = model(ids, offsets)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()


def test_loss_goes_down_and_it_overfits_a_tiny_set() -> None:
    set_seed(0)
    vocab = build_vocab(TEXTS)
    model = BagClassifier(len(vocab), 2, dim=16, dropout=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    first = train_epoch(model, batches(vocab), optimizer, torch.device("cpu"))
    for _ in range(30):
        last = train_epoch(model, batches(vocab), optimizer, torch.device("cpu"))
    logits, labels = predict_logits(model, batches(vocab), torch.device("cpu"))
    assert last < first
    assert (logits.argmax(1) == labels).all()


def test_same_seed_same_result() -> None:
    def run() -> torch.Tensor:
        set_seed(0)
        vocab = build_vocab(TEXTS)
        model = BagClassifier(len(vocab), 2, dim=16)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        train_epoch(model, batches(vocab), optimizer, torch.device("cpu"))
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    torch.testing.assert_close(run(), run())


@pytest.mark.gpu
def test_trains_on_the_gpu() -> None:
    set_seed(0)
    vocab = build_vocab(TEXTS)
    model = BagClassifier(len(vocab), 2).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    assert train_epoch(model, batches(vocab), optimizer, torch.device("cuda")) > 0
