"""Download (or read) PlantVillage and split it 70/15/15 into dataset/."""
import argparse, hashlib, shutil
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from config import RAW, TRAIN, VAL, TEST, EXTS, SEED

def find_class_root(base):
    """Folder holding the most 'Plant___Disease' subfolders; prefers the colour images."""
    dirs = [base] + [p for p in base.rglob("*") if p.is_dir()]
    score = lambda d: (sum("___" in c.name for c in d.iterdir() if c.is_dir()), "color" in d.name.lower())
    best = max(dirs, key=score)
    return best if score(best)[0] >= 2 else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, help="folder of a manually extracted dataset")
    source = ap.parse_args().source or RAW
    root = find_class_root(source) if source.exists() else None
    if root is None:
        try:
            import kagglehub
            root = find_class_root(Path(kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")))
        except Exception as e:
            print("Automatic download failed:", e)
    if root is None:
        raise SystemExit(f"Download PlantVillage from Kaggle, extract it into {RAW}, and run again.")
    for d in (TRAIN, VAL, TEST):
        shutil.rmtree(d, ignore_errors=True)
    seen, files, labels, bad, dup = set(), [], [], 0, 0
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in EXTS:
                continue
            try:
                with Image.open(f) as im:
                    im.convert("RGB")
            except Exception:
                bad += 1
                continue
            digest = hashlib.md5(f.read_bytes()).hexdigest()
            if digest in seen:
                dup += 1
                continue
            seen.add(digest)
            files.append(f)
            labels.append(folder.name)
    tr, rest, _, y_rest = train_test_split(files, labels, test_size=0.3, stratify=labels, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.5, stratify=y_rest, random_state=SEED)
    for dest, subset in ((TRAIN, tr), (VAL, va), (TEST, te)):
        for f in subset:
            out = dest / f.parent.name
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / f.name)
    print(f"Classes: {len(set(labels))} | train {len(tr)} | validation {len(va)} | test {len(te)}")
    print(f"Skipped corrupted: {bad}, exact duplicates: {dup}")

if __name__ == "__main__":
    main()
