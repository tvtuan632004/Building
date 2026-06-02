from pathlib import Path

ROOT = Path("data/casting_data/casting_data")
for split in ["train", "test"]:
    for cls in ["def_front", "ok_front"]:
        p = ROOT / split / cls
        n = len([x for x in p.glob("*") if x.suffix.lower() in {".jpg", ".jpeg", ".png"}]) if p.exists() else 0
        print(f"{p}: {n} images")
