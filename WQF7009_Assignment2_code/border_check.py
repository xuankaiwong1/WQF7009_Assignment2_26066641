"""Is the corner/border Grad-CAM signal a model shortcut or an explanation artefact?
1) Occlusion test: black out the outer B-pixel frame of every deduplicated test image and
   measure the change in predictions / target probability (if the model relied on the frame,
   predictions should change). Compared with blacking out a central square of equal area.
2) Grad-CAM energy in the frame for features[29] (14x14) vs features[22] (28x28), relative
   to the frame's area share; and the same for positive LRP."""
import json, os, numpy as np, torch, torch.nn as nn
from common import *
from xai_explain import GradCAM, lrp_vgg16

B = 16  # frame width in pixels at 224x224 (~27% of the image area)

if __name__ == "__main__":
    _, test_d, _, _ = dedup_split()
    model = load_model()
    black = ((0 - torch.tensor(MEAN)) / torch.tensor(STD)).view(3, 1, 1).to(device)
    frame = torch.ones(224, 224, dtype=torch.bool, device=device); frame[B:-B, B:-B] = False
    area = frame.float().mean().item()
    side = int(round((area * 224 * 224) ** 0.5)); o = (224 - side) // 2
    centre = torch.zeros_like(frame); centre[o:o + side, o:o + side] = True

    X = torch.stack([TF_EVAL(torchvision.datasets.folder.default_loader(p)) for p, _ in test_d]).to(device)
    y = np.array([l for _, l in test_d])
    with torch.no_grad():
        def run(x): return torch.cat([torch.softmax(model(x[i:i + 50]), 1) for i in range(0, len(x), 50)]).cpu().numpy()
        p0 = run(X); pf = run(torch.where(frame, black, X)); pc = run(torch.where(centre, black, X))
    pred = p0.argmax(1); idx = np.arange(len(y))
    res = {"frame_width_px": B, "frame_area_fraction": area,
           "acc_original": float((pred == y).mean()),
           "acc_frame_blacked": float((pf.argmax(1) == y).mean()),
           "acc_centre_blacked_equal_area": float((pc.argmax(1) == y).mean()),
           "pred_changed_frame": float((pf.argmax(1) != pred).mean()),
           "pred_changed_centre": float((pc.argmax(1) != pred).mean()),
           "mean_target_prob_drop_frame": float((p0[idx, pred] - pf[idx, pred]).mean()),
           "mean_target_prob_drop_centre": float((p0[idx, pred] - pc[idx, pred]).mean())}

    fr = frame.cpu().numpy()
    gcs = {"gradcam_features29_14x14": GradCAM(model, model.vgg16.features[29]),
           "gradcam_features22_28x28": GradCAM(model, model.vgg16.features[22])}
    rng = np.random.default_rng(SEED); sample = rng.choice(len(y), 60, replace=False)
    share = {k: [] for k in list(gcs) + ["lrp_positive"]}
    for i in sample:
        x = X[i]; t = int(pred[i])
        for k, g in gcs.items():
            c = g(x, t).cpu().numpy(); share[k].append(c[fr].sum() / (c.sum() + 1e-12))
        r = np.clip(np.nan_to_num(lrp_vgg16(model, x, t)[0].sum(0).cpu().numpy()), 0, None)
        share["lrp_positive"].append(r[fr].sum() / (r.sum() + 1e-12))
    res["attribution_share_in_frame_mean"] = {k: float(np.mean(v)) for k, v in share.items()}
    json.dump(res, open(os.path.join(OUT, "border_check.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
