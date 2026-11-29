"""Checks where LRP relevance is lost (relevance sum after each layer) and how the LRP-epsilon
setting affects conservation, on the case images and a 92-image sample. Writes outputs/lrp_conservation.json."""
import json, os, numpy as np, torch, torch.nn as nn
from common import *
from xai_explain import lrp_vgg16

# (gamma, eps_scale, ignore_bias). Stabiliser uses sign(z) in all settings; the input layer always uses the zB rule.
# The two LRP-0 settings are numerical stress tests only and are not used for any figure.
SETTINGS = {"composite gamma0.25 eps0.25 (used for figures)": (0.25, 0.25, False),
            "composite gamma0.25 eps0.05": (0.25, 0.05, False),
            "LRP-0 conv/dense (zB input)": (0.0, 0.0, False),
            "composite, biases ignored (implementation check)": (0.25, 0.25, True),
            "LRP-0 conv/dense (zB input), biases ignored (stress test)": (0.0, 0.0, True)}

if __name__ == "__main__":
    _, test_d, _, _ = dedup_split()
    model = load_model()
    probs = np.load(os.path.join(OUT, "test_dedup_probs.npy")); y = np.array([l for _, l in test_d]); pred = probs.argmax(1)
    sample = stratified_correct_sample(np.random.default_rng(SEED), y, pred)   # same 92 images as xai_explain.py
    caseA = next(i for i, (p, _) in enumerate(test_d) if p.endswith(os.path.join("glioma_tumor", "image(62).jpg")))
    out = {"n_images": len(sample), "settings": {}}
    for name, (g, e, nb) in SETTINGS.items():
        ratios, nan = [], 0
        for i in sample:
            x = TF_EVAL(torchvision.datasets.folder.default_loader(test_d[i][0])).to(device)
            _, logit, rsum = lrp_vgg16(model, x, int(pred[i]), gamma=g, eps_scale=e, ignore_bias=nb)
            ratios.append(rsum / logit); nan += int(not np.isfinite(rsum))
        x = TF_EVAL(torchvision.datasets.folder.default_loader(test_d[caseA][0])).to(device)
        _, logit, rsum, tr = lrp_vgg16(model, x, int(pred[caseA]), gamma=g, eps_scale=e, trace=True, ignore_bias=nb)
        out["settings"][name] = {"mean_ratio": float(np.mean(ratios)), "median_ratio": float(np.median(ratios)),
                                 "caseA_ratio": rsum / logit, "nan_maps": nan, "caseA_trace": tr}
        print(name, "nan", nan, "mean", round(np.mean(ratios), 3), "caseA", round(rsum / logit, 3))
        print("   trace:", [(k, round(v, 3)) for k, v in tr])
    json.dump(out, open(os.path.join(OUT, "lrp_conservation.json"), "w"), indent=1)
