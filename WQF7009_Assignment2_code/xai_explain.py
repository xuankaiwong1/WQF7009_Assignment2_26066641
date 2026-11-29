"""Task 3: LRP (extended from 05_lrp.py) + Grad-CAM on the improved VGG16, case figures,
confusion matrix, and bonus explanation metrics (deletion/insertion AUC, brain-region
relevance ratio, LRP vs Grad-CAM agreement)."""
import copy, json, os
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common import *

FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
SHORT = ["glioma", "meningioma", "no tumour", "pituitary"]


# ------------------------------------------------------------------ LRP
def new_layer(layer, g):
    layer = copy.deepcopy(layer)
    for n in ("weight", "bias"):
        if getattr(layer, n, None) is not None: setattr(layer, n, nn.Parameter(g(getattr(layer, n))))
    return layer

def dense_to_conv(layers):
    out, first = [], True
    for l in layers:
        if isinstance(l, nn.Linear):
            n, m = l.weight.shape
            c = nn.Conv2d(512, n, 7) if first else nn.Conv2d(m, n, 1)
            c.weight = nn.Parameter(l.weight.reshape(n, 512, 7, 7) if first else l.weight.reshape(n, m, 1, 1))
            c.bias = nn.Parameter(l.bias); out.append(c.to(l.weight.device)); first = False
        elif isinstance(l, nn.Dropout): continue          # identity in eval mode
        else: out.append(l)
    return out

def lrp_vgg16(model, x, target, gamma=0.25, eps_scale=0.25, trace=False, ignore_bias=False):
    """Composite LRP (Montavon et al. 2019): z^B rule on the pixel layer, LRP-gamma (0.25) on
    conv blocks 1-3, LRP-epsilon (0.25*RMS) on blocks 4-5, LRP-0 on the dense head.
    Max-pooling is treated as average pooling (as in the starter). Explains the *target* logit.
    Returns signed relevance of shape (3,H,W) and the conservation check sum."""
    feats = list(model.vgg16.features)
    layers = feats + dense_to_conv(list(model.vgg16.classifier))  # avgpool is identity at 224 (7x7)
    L = len(layers); A = [x.unsqueeze(0)] + [None] * L
    with torch.no_grad():
        for i in range(L): A[i + 1] = layers[i](A[i])
    logits = A[-1].flatten()
    R = torch.zeros_like(A[-1]); R[0, target] = A[-1][0, target]
    nfeat = len(feats)
    trace_out = [("output", float(R.sum()))]
    for i in range(1, L)[::-1]:
        layer = layers[i]
        if isinstance(layer, nn.MaxPool2d): layer = nn.AvgPool2d(2)
        if isinstance(layer, (nn.Conv2d, nn.AvgPool2d)):
            # stabiliser added with the sign of z (standard LRP-epsilon); the starter added it unsigned, which
            # divides by ~0 when z is close to -eps and produced NaN maps for some images
            sgn = lambda z: torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))
            if i <= 16:       rho, eps = (lambda p: p + gamma * p.clamp(min=0)), (lambda z: z + 1e-9 * sgn(z))
            elif i < nfeat:   rho, eps = (lambda p: p), (lambda z: z + (1e-9 + eps_scale * ((z ** 2).mean() ** .5).data) * sgn(z))
            else:             rho, eps = (lambda p: p), (lambda z: z + 1e-9 * sgn(z))
            lay = new_layer(layer, rho)
            if ignore_bias and getattr(lay, "bias", None) is not None: lay.bias = nn.Parameter(torch.zeros_like(lay.bias))
            a = A[i].detach().requires_grad_(True)
            z = eps(lay(a)); s = (R / z).detach()
            (z * s).sum().backward(); R = (a * a.grad).detach()
            trace_out.append((f"{i}:{type(layers[i]).__name__}", float(R.sum())))
        # ReLU: relevance passes unchanged
    # pixel layer: z^B rule with the bounds of the normalised input domain [0,1]
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1); std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    a = A[0].detach().requires_grad_(True)
    lb = ((0 - mean) / std).expand_as(a).clone().requires_grad_(True)
    hb = ((1 - mean) / std).expand_as(a).clone().requires_grad_(True)
    l0 = layers[0]
    if ignore_bias:
        l0 = copy.deepcopy(l0); l0.bias = nn.Parameter(torch.zeros_like(l0.bias))
    z = l0(a) - new_layer(l0, lambda p: p.clamp(min=0))(lb) - new_layer(l0, lambda p: p.clamp(max=0))(hb) + 1e-9
    s = (R / z).detach(); (z * s).sum().backward()
    Rx = (a * a.grad + lb * lb.grad + hb * hb.grad).detach()[0]
    trace_out.append(("0:input(zB)", float(Rx.sum())))
    if trace: return Rx, float(logits[target]), float(Rx.sum()), trace_out
    return Rx, float(logits[target]), float(Rx.sum())


# ------------------------------------------------------------------ Grad-CAM
class GradCAM:
    """Selvaraju et al. 2017; target layer chosen in __main__. Gradients are taken w.r.t. the hooked
    activations only, so the model parameters can stay frozen (see common.load_model)."""
    def __init__(self, model, layer):
        self.model = model; self.act = self.grad = None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "act", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0]))
    def __call__(self, x, target):
        with torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)              # gives the graph a leaf that needs gradients
            out = self.model(x.unsqueeze(0)); out[0, target].backward()
        w = self.grad.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1, keepdim=True))            # negative evidence removed (standard)
        cam = F.interpolate(cam, size=x.shape[1:], mode="bilinear", align_corners=False)[0, 0]
        return cam.detach()


def explain(model, gc, x, t):
    """Both explanations for one image and target class: (LRP relevance 3xHxW, target logit, LRP sum, Grad-CAM HxW)."""
    R, logit, rsum = lrp_vgg16(model, x, t)
    return R, logit, rsum, gc(x, t)


# ------------------------------------------------------------------ helpers
def to_img(x):
    m = np.array(MEAN)[:, None, None]; s = np.array(STD)[:, None, None]
    return np.clip(x.cpu().numpy() * s + m, 0, 1).transpose(1, 2, 0)

def brain_mask(img):
    g = (img.mean(2) * 255).astype(np.uint8)
    b = 8; g[:b] = 0; g[-b:] = 0; g[:, :b] = 0; g[:, -b:] = 0   # ignore scanner frame / white borders
    _, th = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(th)
    if n > 1: th = np.uint8(lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) * 255
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = np.zeros_like(th); cv2.drawContours(m, cnts, -1, 255, -1)
    return m > 0

def in_mask_ratio(attr, mask):
    p = np.clip(attr, 0, None); return float(p[mask].sum() / (p.sum() + 1e-12))

def topk_iou(a, b, q=0.85):
    A, B = a >= np.quantile(a, q), b >= np.quantile(b, q); return float((A & B).sum() / (A | B).sum())

@torch.no_grad()
def deletion_insertion(model, x, attr, target, steps=20):
    """Pixels ranked by attribution are progressively removed (set to 0 in the normalised input,
    i.e. the ImageNet channel-mean baseline) or inserted into a blurred copy. AUC of the target probability (Petsiuk 2018)."""
    order = np.argsort(-attr.ravel()); n = order.size
    blur = torch.from_numpy(cv2.GaussianBlur(x.cpu().numpy().transpose(1, 2, 0), (51, 51), 0).transpose(2, 0, 1)).to(x.device)
    dels, ins = [], []
    for k in np.linspace(0, n, steps + 1).astype(int):
        m = torch.zeros(n, device=x.device); m[torch.from_numpy(order[:k]).to(x.device)] = 1
        m = m.view(1, *attr.shape)
        dels.append(x * (1 - m)); ins.append(blur * (1 - m) + x * m)
    pd = torch.softmax(model(torch.stack(dels)), 1)[:, target].cpu().numpy()
    pi = torch.softmax(model(torch.stack(ins)), 1)[:, target].cpu().numpy()
    return float(np.trapezoid(pd, dx=1 / steps)), float(np.trapezoid(pi, dx=1 / steps))


def case_figure(cid, path, label, pred, prob, target, img, lrp, cam, fn):
    r = lrp.sum(0).cpu().numpy(); v = np.abs(r).max() + 1e-12
    c = cam.cpu().numpy(); c = c / (c.max() + 1e-12)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    ax[0].imshow(img); ax[0].set_title("A  Original MRI")
    ax[1].imshow(img.mean(2), cmap="gray"); h1 = ax[1].imshow(r, cmap="seismic", vmin=-v, vmax=v, alpha=0.65)
    ax[1].set_title("B  LRP (red = for, blue = against)")
    ax[2].imshow(img); h2 = ax[2].imshow(c, cmap="jet", vmin=0, vmax=1, alpha=0.45)
    ax[2].set_title("C  Grad-CAM (red = strongest support)")
    for a in ax: a.axis("off")
    fig.colorbar(h1, ax=ax[1], fraction=0.046, label="signed relevance / max|R|").set_ticks([-v, 0, v], labels=["-1", "0", "+1"])
    fig.colorbar(h2, ax=ax[2], fraction=0.046, label="normalised Grad-CAM")
    fig.suptitle(f"Case {cid}: {os.path.basename(path)} | label: {CLASSES[label]} | prediction: {CLASSES[pred]} "
                 f"(softmax p={prob:.3f}) | explained class: {CLASSES[target]}", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fn), dpi=160); plt.close(fig)


if __name__ == "__main__":
    seed_all()
    _, test_d, _, _ = dedup_split()
    model = load_model()
    # features[22] (ReLU after conv4_3, 28x28): the last-layer map (features[29], 14x14) puts 35% of its
    # mass in the image frame although occluding that frame changes only 5% of predictions (border_check.py)
    gc = GradCAM(model, model.vgg16.features[22])
    probs = np.load(os.path.join(OUT, "test_dedup_probs.npy"))
    y = np.array([l for _, l in test_d]); pred = probs.argmax(1)
    res = json.load(open(os.path.join(OUT, "improved_metrics.json")))

    # confusion matrix figure
    cm = np.array(res["test_dedup"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.6, 4.8)); ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4), SHORT); ax.set_yticks(range(4), SHORT)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Dataset label (true)")
    ax.set_title(f"Confusion matrix, deduplicated test set (n={len(y)}, counts)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_confusion_matrix.png"), dpi=160); plt.close(fig)

    # training curves
    h = res["history"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot([e["epoch"] for e in h], [e["val_acc"] for e in h], label="val accuracy")
    ax.plot([e["epoch"] for e in h], [e["val_macro_f1"] for e in h], label="val macro-F1")
    ax2 = ax.twinx(); ax2.plot([e["epoch"] for e in h], [e["train_loss"] for e in h], "k--", label="train loss")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation score"); ax2.set_ylabel("train loss")
    l1, n1 = ax.get_legend_handles_labels(); l2, n2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, n1 + n2, loc="center right")             # one legend for both axes
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "training_curves.png"), dpi=160); plt.close(fig)

    # case selection: most confident correct case per class + worst false negative + worst false positive
    cases = []
    for c in range(4):
        idx = np.where((y == c) & (pred == c))[0]
        if len(idx): cases.append(("correct_" + SHORT[c].replace(" ", "_"), int(idx[np.argmax(probs[idx, c])]), "most confident correct " + CLASSES[c]))
    fn_idx = np.where((y != 2) & (pred == 2))[0]
    if len(fn_idx): cases.append(("FN_tumour_missed", int(fn_idx[np.argmax(probs[fn_idx, 2])]), "false negative: tumour predicted as no_tumor"))
    fp_idx = np.where((y == 2) & (pred != 2))[0]
    if len(fp_idx): cases.append(("FP_no_tumour", int(fp_idx[np.argmax(probs[fp_idx].max(1))]), "false positive: no_tumor predicted as tumour"))
    tt = np.where((y != 2) & (pred != 2) & (y != pred))[0]
    if len(tt): cases.append(("tumour_type_confusion", int(tt[np.argmax(probs[tt].max(1))]), "tumour-type confusion"))

    register = []
    for k, (cid, i, why) in enumerate(cases):
        path, lab = test_d[i]; x = TF_EVAL(torchvision.datasets.folder.default_loader(path)).to(device)
        t = int(pred[i])
        R, logit, rsum, cam = explain(model, gc, x, t)
        img = to_img(x); mk = brain_mask(img)
        r2 = R.sum(0).cpu().numpy(); c2 = cam.cpu().numpy()
        letter = chr(65 + k)
        case_figure(letter, path, lab, t, probs[i, t], t, img, R, cam, f"fig4_case{letter}_{cid}.png")
        register.append({"case": letter, "id": cid, "file": rel(path), "label": CLASSES[lab],
                         "prediction": CLASSES[t], "softmax_prob": float(probs[i, t]),
                         "all_probs": dict(zip(CLASSES, map(float, probs[i]))), "reason": why,
                         "target_logit": logit, "lrp_sum": rsum, "lrp_conservation_ratio": rsum / logit,
                         "lrp_pos_in_brain": in_mask_ratio(r2, mk), "gradcam_in_brain": in_mask_ratio(c2, mk),
                         "brain_area_fraction": float(mk.mean()),
                         "spearman_lrp_gradcam": float(spearmanr(np.clip(r2, 0, None).ravel(), c2.ravel())[0]),
                         "top15_iou_lrp_gradcam": topk_iou(r2, c2)})
        print(register[-1], flush=True)
    json.dump(register, open(os.path.join(OUT, "case_register.json"), "w"), indent=1)

    # quantitative metrics on a stratified sample of correctly classified test images
    rng = np.random.default_rng(SEED); sample = stratified_correct_sample(rng, y, pred)
    rows = []
    for i in sample:
        path, lab = test_d[i]; x = TF_EVAL(torchvision.datasets.folder.default_loader(path)).to(device); t = int(pred[i])
        R, logit, rsum, cam = explain(model, gc, x, t)
        r2 = R.sum(0).cpu().numpy(); c2 = cam.cpu().numpy(); mk = brain_mask(to_img(x))
        rnd = rng.random(r2.shape)
        row = {"idx": int(i), "class": CLASSES[lab], "brain_area_fraction": float(mk.mean()),
               "lrp_pos_in_brain": in_mask_ratio(r2, mk), "gradcam_in_brain": in_mask_ratio(c2, mk),
               "spearman": float(spearmanr(np.clip(r2, 0, None).ravel(), c2.ravel())[0]), "top15_iou": topk_iou(r2, c2),
               "lrp_conservation_ratio": rsum / logit}
        for name, a in (("lrp", r2), ("gradcam", c2), ("random", rnd)):
            row[f"{name}_deletion_auc"], row[f"{name}_insertion_auc"] = deletion_insertion(model, x, a, t)
        rows.append(row)
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "xai_metrics_per_image.csv"), index=False)
    cols = [c for c in df.columns if c not in ("idx", "class")]
    summ = {"n_images": len(df), "overall_mean": df[cols].mean().to_dict(), "overall_std": df[cols].std().to_dict(),
            "per_class_mean": df.groupby("class")[cols].mean().to_dict(orient="index")}
    json.dump(summ, open(os.path.join(OUT, "xai_metrics_summary.json"), "w"), indent=1)
    print(json.dumps(summ["overall_mean"], indent=1))
