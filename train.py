from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

import pyarrow.parquet as pq
from tqdm import tqdm

def train_step(model, batch, optimizers, device):
    model.train()
    dense, categories, labels = (
        tensor.to(device, non_blocking=True) for tensor in batch
    )

    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)

    logits = model(dense, categories)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()

    for optimizer in optimizers:
        optimizer.step()

    return loss.item()



def make_optimizers(model, lr=0.001):
    sparse_params = [
        layer.weight
        for layer in model.modules()
        if isinstance(layer, nn.Embedding) and layer.sparse
    ]
    sparse_ids = {id(param) for param in sparse_params}
    dense_params = [
        param for param in model.parameters()
        if id(param) not in sparse_ids
    ]

    return (
        torch.optim.Adam(dense_params, lr=lr),
        torch.optim.SparseAdam(sparse_params, lr=lr),
    )

@torch.inference_mode()
def validation_step(model, batch, device):
    model.eval()
    dense, categories, labels = (tensor.to(device) for tensor in batch)
    logits = model(dense, categories)
    return nn.functional.binary_cross_entropy_with_logits(logits, labels).item()


def average_loss(batches, step, max_batches=None, *, workers=0, pin_memory=False):
    loader = DataLoader(
        batches, batch_size=None, num_workers=workers, pin_memory=pin_memory
    )
    with pq.ParquetFile(batches.path) as file:
        batch_size = batches.batch_size
        total_batches = sum(
            (file.metadata.row_group(i).num_rows + batch_size - 1) // batch_size
            for i in range(file.num_row_groups)
        )

    if max_batches is not None:
        total_batches = min(total_batches, max_batches)

    total_loss = 0.0
    total_rows = 0

    with tqdm(
        total=total_batches,
        desc=Path(batches.path).stem,
        unit="batch",
        dynamic_ncols=True,
        ascii=True,
        mininterval=1.0,
    ) as bar:
        for batch_number, batch in enumerate(loader, start=1):
            rows = len(batch[2])
            total_loss += step(batch) * rows
            total_rows += rows

            bar.update(1)
            if batch_number % 50 == 0 or batch_number == total_batches:
                bar.set_postfix(loss=f"{total_loss / total_rows:.4f}", refresh=False)

            if max_batches is not None and batch_number >= max_batches:
                break

    if total_rows == 0:
        raise ValueError("The dataset returned no batches.")

    return total_loss / total_rows, total_rows



def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    import argparse
    import json
    import math
    from pathlib import Path
    from time import perf_counter

    from dataset import ParquetBatches
    from models.deepfm import DeepFM
    from models.dlrm import DLRM

    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["deepfm", "dlrm"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--run-name", help="Separate checkpoint folder for a new run")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Epochs and batch size must be positive. Workers must be zero or more.")
    if args.run_name and (
        not args.run_name[0].isalnum()
        or not all(char.isalnum() or char in "-_" for char in args.run_name)
    ):
        parser.error("Run name must start with a letter or number and contain only letters, numbers, hyphens or underscores.")
    if args.smoke and args.resume:
        parser.error("Resume is only available for full runs.")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path(__file__).resolve().parent
    metadata_path = root / "data" / "metadata" / "preprocessing.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    model_class = {"deepfm": DeepFM, "dlrm": DLRM}[args.model]
    model = model_class(metadata["cardinalities"]).to(device)
    optimizers = make_optimizers(model, lr=0.001)

    train_path = root / metadata["splits"]["train"]
    valid_path = root / metadata["splits"]["valid"]
    valid_batches = ParquetBatches(valid_path, metadata, args.batch_size)

    checkpoint_dir = root / "checkpoints" / args.model
    if args.smoke:
        checkpoint_dir = checkpoint_dir / "smoke"
    if args.run_name:
        checkpoint_dir = checkpoint_dir / args.run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"

    epochs = 1 if args.smoke else args.epochs
    limit = 20 if args.smoke else None
    best_loss = float("inf")
    stale_epochs = 0
    first_epoch = 1
    history = []
    settings = {
        "model": args.model,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "cardinalities": metadata["cardinalities"],
        "splits": metadata["splits"],
    }

    if args.resume:
        if not latest_path.is_file():
            parser.error(f"No resumable checkpoint at {latest_path}. Start a new run with --run-name.")
        state = torch.load(latest_path, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            parser.error("Resume with the same model, batch size, workers and processed dataset.")
        first_epoch = state["epoch"] + 1
        if first_epoch > epochs:
            parser.error(f"Epoch {state['epoch']} is already complete. Increase --epochs to continue.")
        model.load_state_dict(state["model"])
        for optimizer, saved in zip(optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
        best_loss = state["best_loss"]
        stale_epochs = state["stale_epochs"]
        history = state["history"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        print(f"Resuming {args.model} at epoch {first_epoch}.", flush=True)
    elif not args.smoke and (latest_path.exists() or best_path.exists()):
        parser.error("This run already has a checkpoint. Use --resume or choose a new --run-name.")

    for epoch in range(first_epoch, epochs + 1):
        start = perf_counter()
        train_batches = ParquetBatches(
            train_path, metadata, args.batch_size, shuffle_seed=42 + epoch
        )

        train_loss, train_rows = average_loss(
            train_batches,
            lambda batch: train_step(model, batch, optimizers, device),
            limit,
            workers=args.workers,
            pin_memory=device.type == "cuda",
        )
        valid_loss, valid_rows = average_loss(
            valid_batches,
            lambda batch: validation_step(model, batch, device),
            limit,
        )
        if not math.isfinite(train_loss) or not math.isfinite(valid_loss):
            raise RuntimeError(f"Non-finite loss in epoch {epoch}.")

        print(
            f"{args.model} | epoch {epoch} | "
            f"train loss {train_loss:.4f} ({train_rows:,} rows) | "
            f"valid loss {valid_loss:.4f} ({valid_rows:,} rows) | "
            f"{perf_counter() - start:.1f}s",
            flush=True,
        )

        improved = valid_loss < best_loss
        if improved:
            best_loss = valid_loss
            stale_epochs = 0
        else:
            stale_epochs += 1

        best_state = {
            "model_name": args.model,
            "model": model.state_dict(),
            "epoch": epoch,
            "valid_loss": valid_loss,
            "cardinalities": metadata["cardinalities"],
        }
        if improved:
            save_checkpoint(best_path, best_state)

        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        if not args.smoke:
            save_checkpoint(latest_path, {
                **best_state,
                "settings": settings,
                "optimizers": [optimizer.state_dict() for optimizer in optimizers],
                "best_loss": best_loss,
                "stale_epochs": stale_epochs,
                "history": history,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            })

        if stale_epochs >= 2:
            print("Early stopping after two epochs without improvement.")
            break


if __name__ == "__main__":
    main()
