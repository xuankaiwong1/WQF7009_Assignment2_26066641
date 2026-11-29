"""Shared data, model and evaluation code for Assignment 2 (adapted from 05_lrp.py)."""
import os, json, hashlib, random
import numpy as np
import torch, torch.nn as nn
import torchvision, torchvision.models as models, torchvision.transforms as T
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_ROOT = os.path.join(ROOT, "data/brain_mri/training")
TEST_ROOT = os.path.join(ROOT, "data/brain_mri/testing")
OUT = os.path.join(ROOT, "outputs"); os.makedirs(OUT, exist_ok=True)
CLASSES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
SEED = 42
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TF_EVAL = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])  # used by every script after training
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
rel = lambda p: os.path.relpath(p, ROOT).replace(os.sep, "/")   # project-relative path for saved records


def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def dedup_split():
    """Exact-duplicate removal (MD5 of bytes). Keeps the first copy inside each split and
    drops every test image whose bytes also occur in training (removes train/test leakage).
    Returns lists of (path, label) and writes a JSON record of what was removed."""
    tr = torchvision.datasets.ImageFolder(TRAIN_ROOT).samples
    te = torchvision.datasets.ImageFolder(TEST_ROOT).samples
    seen, train, rm_train = {}, [], []
    for p, y in tr:
        h = md5(p)
        if h in seen: rm_train.append(p); continue
        seen[h] = y; train.append((p, y))
    train_hashes = set(seen)
    seen_te, test, rm_test_leak, rm_test_dup = set(), [], [], []
    for p, y in te:
        h = md5(p)
        if h in train_hashes: rm_test_leak.append(p); continue
        if h in seen_te: rm_test_dup.append(p); continue
        seen_te.add(h); test.append((p, y))
    rec = {"train_original": len(tr), "train_kept": len(train), "train_removed_dup": len(rm_train),
           "test_original": len(te), "test_kept": len(test),
           "test_removed_shared_with_train": len(rm_test_leak), "test_removed_dup": len(rm_test_dup),
           "removed": {"train_dup": [rel(p) for p in rm_train], "test_leak": [rel(p) for p in rm_test_leak],
                       "test_dup": [rel(p) for p in rm_test_dup]},
           "note": "test_removed_dup counts repeats left after the files shared with training were removed; task2_verify_loading.py counts all repeats in the raw test folder (80), so the numbers differ by design"}
    with open(os.path.join(OUT, "dedup_record.json"), "w") as f: json.dump(rec, f, indent=1)
    return train, test, tr, te


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform
        self.loader = torchvision.datasets.folder.default_loader  # RGB (greyscale MRI replicated to 3 ch)
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        p, y = self.samples[i]
        return self.transform(self.loader(p)), y


class CNNModel(nn.Module):
    """Same architecture as the starter: ImageNet VGG16 with a 4-class output layer."""
    def __init__(self, pretrained=True):
        super().__init__()
        w = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vgg16 = models.vgg16(weights=w)
        self.vgg16.classifier[6] = nn.Linear(self.vgg16.classifier[6].in_features, 4)
    def forward(self, x): return self.vgg16(x)


def load_model(path=os.path.join(OUT, "improved_vgg16.pt")):
    """Loads the trained checkpoint for evaluation and XAI: eval mode (dropout off), parameters frozen
    (Grad-CAM only needs gradients w.r.t. activations) and non-inplace ReLUs (needed by backward hooks)."""
    model = CNNModel(pretrained=False).to(device)
    model.load_state_dict(torch.load(path, map_location=device)); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.ReLU): m.inplace = False
    return model


def stratified_correct_sample(rng, y, pred, per_class=25):
    """Up to per_class correctly classified test indices per class (92 images: no_tumor has only 17)."""
    sample = []
    for c in range(4):
        idx = np.where((y == c) & (pred == c))[0]; sample += list(rng.choice(idx, min(per_class, len(idx)), replace=False))
    return sample


@torch.no_grad()
def predict(model, loader):
    model.eval(); P, Y = [], []
    for x, y in loader:
        P.append(torch.softmax(model(x.to(device)).float(), 1).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def metrics(prob, y):
    pred = prob.argmax(1)
    tumour = y != 2; pred_tumour = pred != 2
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "tumour_vs_none_sensitivity": float((pred_tumour & tumour).sum() / tumour.sum()),
            "tumour_vs_none_specificity": float((~pred_tumour & ~tumour).sum() / (~tumour).sum()),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist(),
            "report": classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0)}
