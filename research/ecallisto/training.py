"""Train compact solar classifiers and keep the best validation checkpoint."""

import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .augment import perturb
from .cnn import SolarCNN
from .finetune import TRANSFER_ARCHITECTURES
from .metrics import classification_metrics
from .records import CLASSES
from .transformer import SolarTransformer


ARCHITECTURES = {"cnn": SolarCNN, "transformer": SolarTransformer, **TRANSFER_ARCHITECTURES}


@torch.inference_mode()
def neural_probabilities(model, images: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    batches = torch.from_numpy(images[:, None]).split(96)
    return np.concatenate([model(batch.to(device)).softmax(dim=1).cpu().numpy() for batch in batches])


def fit_neural(name, images, labels, validation, epochs, seed, device, *, augment=True):
    torch.manual_seed(seed)
    transfer = name in TRANSFER_ARCHITECTURES
    options = {"pretrained": True} if transfer else {}
    model = ARCHITECTURES[name](len(CLASSES), **options).to(device)
    dataset = TensorDataset(torch.from_numpy(images[:, None]), torch.from_numpy(labels))
    loader = DataLoader(dataset, shuffle=True, batch_size=64, generator=torch.Generator().manual_seed(seed))
    distribution = np.bincount(labels, minlength=len(CLASSES)).astype(np.float32)
    weights = (distribution.mean() / distribution) ** 0.5
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device), label_smoothing=0.04)
    if transfer:
        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 0.00015},
            {"params": model.head.parameters(), "lr": 0.001},
        ], weight_decay=0.01)
    else:
        learning_rate = 0.002 if name == "cnn" else 0.001
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: 0.1 + 0.9 * (1 + np.cos(np.pi * epoch / epochs)) / 2,
    )
    mixed_precision = transfer and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
    val_images, val_labels = validation
    best_score, best_epoch, best_state = -1.0, 0, None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        for pixels, targets in loader:
            pixels, targets = pixels.to(device), targets.to(device)
            if augment:
                pixels = perturb(pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed_precision):
                loss = criterion(model(pixels), targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        val_pred = neural_probabilities(model, val_images, device).argmax(axis=1)
        val_metrics = classification_metrics(val_labels, val_pred)
        score = val_metrics["macro_f1"]
        history.append({"epoch": epoch, "macro_f1": score, "accuracy": val_metrics["accuracy"]})
        if score > best_score:
            best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
        print(f"{name} epoch {epoch:02d}/{epochs} validation macro F1 {score:.4f}", flush=True)

    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "epochs": history, "augmentation": augment,
                   "mixed_precision": mixed_precision}
