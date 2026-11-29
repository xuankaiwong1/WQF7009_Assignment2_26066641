"""Downloads the assigned dataset and places it exactly as used in the report:
data/brain_mri/training/<class>/ and data/brain_mri/testing/<class>/ (lowercase, as 05_lrp.py expects)."""
import io, os, shutil, urllib.request, zipfile

URL = "https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet/archive/refs/heads/master.zip"
ROOT = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(ROOT, "data", "brain_mri")

if __name__ == "__main__":
    # Remove old split contents first so a repeated download cannot leave stale files behind.
    for split in ("training", "testing"):
        split_dir = os.path.join(DEST, split)
        if os.path.isdir(split_dir):
            shutil.rmtree(split_dir)
    print("Downloading", URL)
    with urllib.request.urlopen(URL, timeout=90) as response:
        data = response.read()
    print(f"Downloaded {len(data):,} bytes")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for src, dst in (("Training", "training"), ("Testing", "testing")):
            prefix = f"Brain-Tumor-Classification-DataSet-master/{src}/"
            for name in z.namelist():
                if name.startswith(prefix) and not name.endswith("/"):
                    out = os.path.join(DEST, dst, *name[len(prefix):].split("/"))
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    with z.open(name) as f, open(out, "wb") as g: shutil.copyfileobj(f, g)
    expected_classes = {"glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"}
    for split in ("training", "testing"):
        split_dir = os.path.join(DEST, split)
        if not os.path.isdir(split_dir):
            raise RuntimeError(f"Missing expected folder: {split_dir}")
        found_classes = {name for name in os.listdir(split_dir)
                         if os.path.isdir(os.path.join(split_dir, name))}
        if found_classes != expected_classes:
            raise RuntimeError(f"Unexpected class folders in {split}: {sorted(found_classes)}")
        for cls in sorted(expected_classes):
            cls_dir = os.path.join(split_dir, cls)
            count = sum(os.path.isfile(os.path.join(cls_dir, name))
                        for name in os.listdir(cls_dir))
            print(f"{split}/{cls}: {count} images")
