"""Evaluates the saved best-validation checkpoint on the test sets. The per-epoch history is read from
outputs/improved_log.txt, which train_improved.py writes during training, so it always matches the current run."""
import ast, json, os, numpy as np, torch
from common import *

if __name__ == "__main__":
    _, test_d, _, test_orig = dedup_split()
    hist = [ast.literal_eval(l) for l in open(os.path.join(OUT, "improved_log.txt"), encoding="utf-8", errors="ignore")
            if l.strip().startswith("{")]
    model = load_model()
    res = {"history": hist, "best_val_macro_f1": max(h["val_macro_f1"] for h in hist),
           "best_epoch": max(hist, key=lambda h: h["val_macro_f1"])["epoch"]}
    for name, s in (("test_dedup", test_d), ("test_original_394", test_orig)):
        dl = torch.utils.data.DataLoader(ListDataset(s, TF_EVAL), batch_size=64, num_workers=4)
        prob, y = predict(model, dl); m = metrics(prob, y); res[name] = m
        print(name, {k: m[k] for k in ("n", "accuracy", "macro_f1", "tumour_vs_none_sensitivity", "tumour_vs_none_specificity")})
        print(" confusion:", m["confusion_matrix"])
        if name == "test_dedup": np.save(os.path.join(OUT, "test_dedup_probs.npy"), prob)
    json.dump(res, open(os.path.join(OUT, "improved_metrics.json"), "w"), indent=1)
