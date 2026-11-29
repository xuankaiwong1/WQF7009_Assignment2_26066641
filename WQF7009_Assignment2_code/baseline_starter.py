"""Baseline = 05_lrp.py training recipe unchanged (Resize 255, no normalisation, Adam lr 1e-5,
10 epochs, batch 32, original training folder). Only fixes needed to *measure* it fairly:
correct TEST_ROOT, model.eval(), and evaluation on the full test set instead of one batch."""
import json, os, time, torch, torch.nn as nn, torchvision.transforms as T
from common import *

if __name__ == "__main__":
    seed_all()
    train_d, test_d, train_orig, test_orig = dedup_split()
    tf = T.Compose([T.Resize((255, 255)), T.ToTensor()])
    tl = torch.utils.data.DataLoader(ListDataset(train_orig, tf), batch_size=32, shuffle=True, num_workers=4)
    model = CNNModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5); ce = nn.CrossEntropyLoss()
    t0 = time.time()
    for ep in range(10):
        model.train(); tot = 0
        for x, y in tl:
            x, y = x.to(device), y.to(device); opt.zero_grad()
            loss = ce(model(x), y); loss.backward(); opt.step(); tot += loss.item() * len(y)
        print(f"epoch {ep+1} loss {tot/len(tl.dataset):.4f}", flush=True)
    res = {"train_seconds": time.time() - t0}
    for name, s in (("test_original_394", test_orig), ("test_dedup", test_d)):
        dl = torch.utils.data.DataLoader(ListDataset(s, tf), batch_size=64, num_workers=4)
        m = metrics(*predict(model, dl)); res[name] = m
        print(name, {k: m[k] for k in ("n", "accuracy", "macro_f1", "tumour_vs_none_sensitivity")})
    json.dump(res, open(os.path.join(OUT, "baseline_metrics.json"), "w"), indent=1)
    torch.save(model.state_dict(), os.path.join(OUT, "baseline_vgg16.pt"))
