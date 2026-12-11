import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.data import DataLoader

from supportpilot import config
from supportpilot.data.banking77 import load_banking77, stratified_split
from supportpilot.intent.bag_torch import (
    BagClassifier,
    build_vocab,
    collate,
    encode,
    set_seed,
)

WARMUP_STEPS = 5
PROFILE_STEPS = 20
TRACE_PATH = config.RESULTS_DIR / "profile_intent_torch.json"


def train_step(model, batch, optimizer, device):
    with record_function("transfer_to_device"):
        ids, offset, labels = batch
        ids = ids.to(device)
        offsets = offset.to(device)
        labels = labels.to(device)

    optimizer.zero_grad()

    with record_function("forward_and_loss"):
        logits = model(ids, offsets)
        loss = F.cross_entropy(logits, labels)

    with record_function("backward"):
        loss.backward()

    with record_function("optimizer_update"):
        optimizer.step()

    return loss.item()


def main():
    set_seed(config.SEED)

    train_full = load_banking77("train")
    train_data, _ = stratified_split(train_full, val_fraction=config.VAL_FRACTION, seed=config.SEED)

    vocabulary = build_vocab(train_data.texts)
    items = [(encode(t, vocabulary), i) for t, i in zip(train_data.texts, train_data.labels)]

    loader = DataLoader(
        items,
        batch_size=64,
        shuffle=True,
        collate_fn=collate,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BagClassifier(
        len(vocabulary),
        len(train_full.label_names),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()

    batches = iter(loader)

    for _ in range(WARMUP_STEPS):
        train_step(model, next(batches), optimizer, device)

    if device.type == "cuda":
        torch.cuda.synchronize()

    activities = [ProfilerActivity.CPU]

    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, record_shapes=True) as prof:
        for _ in range(PROFILE_STEPS):
            with record_function("load_batches"):
                batch = next(batches)

            train_step(model, batch, optimizer, device)
            prof.step()

        if device.type == "cuda":
            torch.cuda.synchronize()

    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(TRACE_PATH))

    print("Top operation by CPU self time:")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))

    if device.type == "cuda":
        print("Top operations by GPU self time:")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))


if __name__ == "__main__":
    main()
