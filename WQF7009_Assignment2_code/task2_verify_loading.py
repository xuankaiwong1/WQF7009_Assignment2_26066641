"""Task 2 evidence: confirm data/brain_mri loads with the same ImageFolder settings as 05_lrp.py."""
import os, hashlib, collections
import torchvision, torchvision.transforms as T

os.chdir(os.path.dirname(os.path.abspath(__file__)))
TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"
tf = T.Compose([T.Resize((255, 255)), T.ToTensor()])
try:
    train = torchvision.datasets.ImageFolder(TRAIN_ROOT, transform=tf)
    test = torchvision.datasets.ImageFolder(TEST_ROOT, transform=tf)
except FileNotFoundError as e:   # class folders exist but contain no images yet
    raise SystemExit(f"No MRI images found ({e}). Run python download_data.py first.")
expected_classes = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
if train.classes != expected_classes or test.classes != expected_classes:
    raise RuntimeError(f"Unexpected class folders. Training: {train.classes}; testing: {test.classes}")
if not train.samples or not test.samples:
    raise RuntimeError("Training or testing folder is empty. Run download_data.py first.")

print("TRAIN_ROOT:", TRAIN_ROOT, "| images:", len(train))
print("TEST_ROOT :", TEST_ROOT, "| images:", len(test))
print("train class_to_idx:", train.class_to_idx)
print("test  class_to_idx:", test.class_to_idx)
print("class mappings agree:", train.class_to_idx == test.class_to_idx)
for name, ds in (("train", train), ("test", test)):
    c = collections.Counter(ds.targets)
    print(name, {ds.classes[k]: v for k, v in sorted(c.items())})
x, y = test[0]
print("sample tensor shape:", tuple(x.shape), "label:", test.classes[y])

# Exact-duplicate check (MD5 of file bytes) within and across splits
def md5s(ds):
    return {p: hashlib.md5(open(p, "rb").read()).hexdigest() for p, _ in ds.samples}
tr, te = md5s(train), md5s(test)
train_hashes = set(tr.values())
test_hashes = [h for h in te.values()]
overlap = train_hashes & set(test_hashes)
shared_test_files = sum(h in train_hashes for h in test_hashes)
print("exact duplicates inside train:", len(tr) - len(set(tr.values())))
print("exact duplicates inside test :", len(te) - len(set(te.values())))
print("distinct image hashes shared by train and test:", len(overlap))
print("test files matching a training image (includes repeated copies):", shared_test_files)
