# Assignment 2 - Brain MRI Classification and XAI

This project adapts the `deepfindr/xai-series` starter code for the assigned SartajBhuvaji brain MRI dataset. It trains a VGG16 model and explains its predictions using LRP and Grad-CAM. The MRI images and trained checkpoint are not included because of the submission size limit. The scripts below download the dataset and recreate the model. The report figures and result files are included in `outputs/`. The baseline console log is stored as `outputs_baseline_log.txt` in the project folder.

## Main run steps

Run these commands from this folder. The project was tested with Python 3.13.

1. Install PyTorch and torchvision. For an NVIDIA GPU using CUDA 12.8, run `python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128`. For a CPU-only setup, this separate step can be skipped.
2. Install the remaining pinned packages: `python -m pip install -r requirements.txt`.
3. Download and organise the MRI dataset: `python download_data.py`.
4. Check that the training and testing folders load correctly: `python task2_verify_loading.py`.
5. Train the improved VGG16 model: `python train_improved.py`. This uses only the training and validation data and saves `outputs/improved_vgg16.pt` (best validation macro-F1) and the per-epoch history `outputs/improved_log.txt`.
6. Evaluate the model on the test sets: `python eval_improved.py`. This writes `outputs/improved_metrics.json` and `outputs/test_dedup_probs.npy`, which steps 7 and the optional checks need.
7. Generate LRP and Grad-CAM figures and the explanation metrics: `python xai_explain.py`.

The first training run also downloads the ImageNet-pretrained VGG16 weights through torchvision if they are not already cached. Internet access is therefore required for the dataset and, on a new environment, the pretrained weights.

To reproduce the baseline result for comparison, also run `python baseline_starter.py` before or after the improved model training.

## Optional checks

These scripts support the additional analysis in the report. They are not needed to train the model or generate the main XAI figures:

- `python border_check.py` checks whether Grad-CAM's image-border response reflects the model's predictions.
- `python lrp_conservation_check.py` checks how much relevance reaches the input pixels under different LRP settings.

Both optional checks load `outputs/improved_vgg16.pt` and `outputs/test_dedup_probs.npy`, so run them after steps 5 and 6.

## Code layout

- `common.py`: paths, class list, evaluation transform (`TF_EVAL`), duplicate removal, model definition, `load_model()` for the trained checkpoint, and the metrics used by every script.
- `xai_explain.py`: `lrp_vgg16()` (LRP), `GradCAM` and the helper `explain()` that runs both on the same image and target class; the other scripts import from here.

## Notes before re-running

- Re-running the scripts overwrites the submitted results and figures in `outputs/`. Copy the `outputs` folder elsewhere first if the original results should be kept.
- GPU training is not fully deterministic, so a new run may give slightly different numbers from those in the report, even with the fixed random seed (42).
- Approximate run times on an NVIDIA RTX 5070 Laptop GPU: about 15 minutes for `train_improved.py`, about 1.5 hours for `baseline_starter.py` (starter settings, no mixed precision) and a few minutes for each of the other scripts. On a CPU-only machine, training takes several hours.

## About the starter files

`05_lrp.py` is the supplied starter script. Three changes are marked with `# changed`: the first test dataset assignment now uses `TEST_ROOT`, the device falls back to CPU when CUDA is unavailable, and the model is switched to evaluation mode before prediction and LRP. The main LRP and Grad-CAM implementation used for the report is in `xai_explain.py`.

To keep the submission focused, unrelated starter examples for data exploration, LIME, SHAP and counterfactuals are not included. The assigned `05_lrp.py` starter file and the scripts used for this MRI experiment are included.

## Dataset folder structure

After running `download_data.py`, the folders are organised as follows:

```text
data/brain_mri/
  training/
    glioma_tumor/
    meningioma_tumor/
    no_tumor/
    pituitary_tumor/
  testing/
    glioma_tumor/
    meningioma_tumor/
    no_tumor/
    pituitary_tumor/
```

The empty folder placeholders in this submission keep the required structure visible. The downloader fills them with the original images.
