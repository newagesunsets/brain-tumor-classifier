import time, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from pathlib import Path
from .config import (BATCH_SIZE, NUM_EPOCHS, LR, WEIGHT_DECAY, NUM_WORKERS, 
                     BEST_CKPT_PATH, PATIENCE, METRICS_DIR)

def run_epoch(model, loader, criterion, device, optimizer=None, amp=True):
    is_train = optimizer is not None
    model.train(is_train)
    loss_sum, n = 0.0, 0
    correct = 0
    scaler = torch.cuda.amp.GradScaler(enabled=(amp and is_train))
    for xb, yb, _ in tqdm(loader, disable=False):
        xb, yb = xb.to(device), yb.to(device)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(xb)
            loss = criterion(logits, yb)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        loss_sum += loss.item() * xb.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        n += xb.size(0)
    return loss_sum / n, correct / n

def train(model, loaders, class_weights, device, num_epochs=NUM_EPOCHS):
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, device=device))
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    best_val_acc, best_state = 0.0, None
    no_improve = 0
    history = []

    for epoch in range(1, num_epochs+1):
        tr_loss, tr_acc = run_epoch(model, loaders['train'], criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, loaders['val'], criterion, device, optimizer=None)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
                        "train_acc": tr_acc, "val_acc": val_acc})
        print(f"Epoch {epoch:02d} | train_acc={tr_acc:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save(best_state, BEST_CKPT_PATH)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print("Early stopping triggered.")
                break

    # Save metric history
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / "train_history.json", "w") as f:
        json.dump(history, f, indent=2)
    # Load best
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
