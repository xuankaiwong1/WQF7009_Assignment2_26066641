"""Improved classifier (same VGG16 architecture so the starter LRP still applies).
Changes vs starter: deduplicated data, stratified 15% validation split for model selection,
ImageNet normalisation, 224x224 input, augmentation, class-weighted label-smoothed loss,
AdamW with discriminative learning rates + cosine schedule, mixed precision, best-val checkpoint.
Test-set evaluation is done separately by eval_improved.py (the test set is never used here)."""
import json, os, time, numpy as np, torch, torch.nn as nn, torchvision.transforms as T
from sklearn.model_selection import train_test_split
from common import *

EPOCHS, BS = 30, 32
TF_TRAIN = T.Compose([T.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
                      T.RandomHorizontalFlip(), T.RandomRotation(10),
                      T.ColorJitter(brightness=0.2, contrast=0.2), T.ToTensor(), T.Normalize(MEAN, STD)])

if __name__ == "__main__":
    seed_all()
    train_d, test_d, _, _ = dedup_split()
    ys = [y for _, y in train_d]
    tr, va = train_test_split(train_d, test_size=0.15, stratify=ys, random_state=SEED)
    json.dump({"train": [(rel(p), y) for p, y in tr], "val": [(rel(p), y) for p, y in va]}, open(os.path.join(OUT, "train_val_split.json"), "w"))
    log = open(os.path.join(OUT, "improved_log.txt"), "w", encoding="utf-8")   # per-epoch history, read by eval_improved.py
    sizes = f"train/val/test sizes: {len(tr)} {len(va)} {len(test_d)}"
    print(sizes); log.write(sizes + "\n")
    mk = lambda s, tf, sh: torch.utils.data.DataLoader(ListDataset(s, tf), batch_size=BS, shuffle=sh,
                                                        num_workers=4, persistent_workers=True)
    tl, vl = mk(tr, TF_TRAIN, True), mk(va, TF_EVAL, False)

    model = CNNModel().to(device)
    counts = np.bincount([y for _, y in tr], minlength=4)
    w = torch.tensor(counts.sum() / (4 * counts), dtype=torch.float32, device=device)
    ce = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW([{"params": model.vgg16.features.parameters(), "lr": 3e-5},
                             {"params": model.vgg16.classifier.parameters(), "lr": 3e-4}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, t0 = -1, time.time()
    for ep in range(EPOCHS):
        model.train(); tot = 0
        for x, y in tl:
            x, y = x.to(device), y.to(device); opt.zero_grad()
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = ce(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item() * len(y)
        sched.step()
        vm = metrics(*predict(model, vl))
        h = {"epoch": ep + 1, "train_loss": tot / len(tr), "val_acc": vm["accuracy"], "val_macro_f1": vm["macro_f1"]}
        print(h, flush=True); log.write(str(h) + "\n"); log.flush()
        if vm["macro_f1"] > best:                                    # model selection on validation only
            best = vm["macro_f1"]; torch.save(model.state_dict(), os.path.join(OUT, "improved_vgg16.pt"))
    log.close()
    print(f"best val macro-F1 {best:.4f}; training took {time.time() - t0:.0f} s. Next: python eval_improved.py")
