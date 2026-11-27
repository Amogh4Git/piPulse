from pathlib import Path
from typing import Optional
import h5py
import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.contracts import NUM_CLASSES
from src.logger import get_logger
from src.models.multitask_cnn import MultiTaskSewerCNN

logger = get_logger("train")


class SewerH5Dataset(Dataset):
    """Lazy-loading PyTorch Dataset reading from HDF5 archive data/dataset.h5."""

    def __init__(self, h5_path: str = "data/dataset.h5", split: str = "train"):
        self.h5_path = str(h5_path)
        self.split = split
        self._h5_file: Optional[h5py.File] = None

        with h5py.File(self.h5_path, "r") as f:
            if self.split not in f:
                raise KeyError(f"Split '{self.split}' not found in {self.h5_path}")
            self.length = len(f[self.split]["y_class"])

    def _open_file(self) -> h5py.File:
        if self._h5_file is None:
            self._h5_file = h5py.File(self.h5_path, "r")
        return self._h5_file

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self._open_file()
        grp = f[self.split]
        x = grp["X"][idx]
        y_dist = grp["y_distance"][idx]
        y_cls = grp["y_class"][idx]

        return (
            torch.from_numpy(x).float(),
            torch.tensor(y_dist, dtype=torch.float32),
            torch.tensor(y_cls, dtype=torch.long),
        )

    def close(self):
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None


def train_model(
    dataset_h5_path: str = "data/dataset.h5",
    weights_output_path: str = "weights/best_model.pt",
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: Optional[str] = None,
) -> dict:
    """Trains MultiTaskSewerCNN using lazy HDF5 dataset loader and saves best checkpoint."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    logger.info(f"Training MultiTaskSewerCNN on device: {dev}")

    train_ds = SewerH5Dataset(dataset_h5_path, split="train")
    val_ds = SewerH5Dataset(dataset_h5_path, split="val")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = MultiTaskSewerCNN(in_channels=1, num_classes=NUM_CLASSES).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    ce_loss_fn = nn.CrossEntropyLoss()
    reg_loss_fn = nn.SmoothL1Loss()

    best_score = -float("inf")
    metrics_history = []

    weights_file = Path(weights_output_path)
    weights_file.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for x_b, y_dist_b, y_cls_b in train_loader:
            x_b = x_b.to(dev)
            y_dist_b = y_dist_b.to(dev).unsqueeze(1)
            y_cls_b = y_cls_b.to(dev)

            optimizer.zero_grad()
            pred_dist, pred_logits = model(x_b)

            # Combined multi-task loss
            cls_loss = ce_loss_fn(pred_logits, y_cls_b)

            # Mask Clear pipes (y_class == 0) out of regression loss
            clogged_mask = (y_cls_b > 0).squeeze()
            if clogged_mask.sum() > 0:
                dist_loss = reg_loss_fn(pred_dist[clogged_mask], y_dist_b[clogged_mask])
            else:
                dist_loss = torch.tensor(0.0, device=dev)

            loss = cls_loss + 0.5 * dist_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_train_loss = total_loss / max(n_batches, 1)

        # Validation phase
        model.eval()
        all_pred_cls = []
        all_gt_cls = []
        all_pred_dist = []
        all_gt_dist = []

        with torch.no_grad():
            for x_b, y_dist_b, y_cls_b in val_loader:
                x_b = x_b.to(dev)
                y_dist_b = y_dist_b.to(dev).unsqueeze(1)
                y_cls_b = y_cls_b.to(dev)

                pred_dist, pred_logits = model(x_b)
                pred_cls = torch.argmax(pred_logits, dim=1)

                all_pred_cls.extend(pred_cls.cpu().numpy().tolist())
                all_gt_cls.extend(y_cls_b.cpu().numpy().tolist())

                clog_mask = (y_cls_b > 0).squeeze().cpu().numpy()
                if np.any(clog_mask):
                    all_pred_dist.extend(pred_dist.squeeze(1).cpu().numpy()[clog_mask].tolist())
                    all_gt_dist.extend(y_dist_b.squeeze(1).cpu().numpy()[clog_mask].tolist())

        val_f1 = f1_score(all_gt_cls, all_pred_cls, average="macro", zero_division=0)
        val_mae = np.mean(np.abs(np.array(all_pred_dist) - np.array(all_gt_dist))) if all_pred_dist else 0.0

        scheduler.step(val_f1)

        # Evaluation criteria: Target MAE < 0.8 m, Target Macro F1 > 92%
        composite_score = val_f1 - (0.05 * val_mae)
        logger.info(
            f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {avg_train_loss:.4f} | "
            f"Val Macro F1: {val_f1*100:.2f}% | Val Dist MAE: {val_mae:.3f} m"
        )

        metrics_history.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_f1": float(val_f1),
            "val_mae": float(val_mae),
        })

        if composite_score > best_score:
            best_score = composite_score
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_f1": float(val_f1),
                "val_mae": float(val_mae),
                "epoch": epoch,
            }, weights_file)
            logger.info(f" Saved new best model checkpoint to {weights_file}")

    train_ds.close()
    val_ds.close()
    return {"metrics_history": metrics_history, "best_score": best_score}


if __name__ == "__main__":
    train_model()

