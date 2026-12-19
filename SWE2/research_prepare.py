"""Build a deterministic, disjoint three-class research split from one image source.

The inpainted class is created by compositing a fake source image into a real one.
All source images are assigned to a split before composites are generated.
"""
import json, random, hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from datasets import load_dataset

ROOT = Path("research_run")
IMG_SIZE, PATCH = 224, 14
N, SEED = 500, 42

def digest(im):
    return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()

def split_for(i):
    return "train" if i < 350 else "validation" if i < 425 else "test"

def make_composite(real, fake, rng):
    grid = 16
    w, h = rng.randint(4, 9), rng.randint(4, 9)
    x, y = rng.randint(0, grid-w), rng.randint(0, grid-h)
    mask = np.zeros((grid, grid), np.uint8)
    mask[y:y+h, x:x+w] = 1
    real = real.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    fake = fake.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    blend = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    ImageDraw.Draw(blend).rectangle([x*PATCH, y*PATCH, (x+w)*PATCH, (y+h)*PATCH], fill=255)
    blend = blend.filter(ImageFilter.GaussianBlur(3))
    return Image.composite(fake, real, blend), mask

def main():
    if ROOT.exists() and any(ROOT.iterdir()):
        raise RuntimeError(f"{ROOT} already contains data; refusing to overwrite research artifacts")
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/"data").mkdir(exist_ok=True)
    random.seed(SEED)
    ds = load_dataset("ComplexDataLab/OpenFakeTiny", "core", split="train", streaming=True)
    pool = {"real": [], "fake": []}
    for row in ds:
        label = str(row["label"]).strip().lower()
        if label in pool and len(pool[label]) < N:
            im = row["image"].convert("RGB")
            pool[label].append(im)
        if min(map(len, pool.values())) == N:
            break
    if min(map(len, pool.values())) < N:
        raise RuntimeError(f"Need {N} per source label, got {dict((k,len(v)) for k,v in pool.items())}")
    hashes = {k: [digest(im) for im in ims] for k, ims in pool.items()}
    if len(set(hashes["real"]+hashes["fake"])) != 2*N:
        raise RuntimeError("Duplicate source image content detected across selected real/fake pool")

    manifest = {"dataset":"ComplexDataLab/OpenFakeTiny", "config":"core", "source_split":"train",
                "seed":SEED, "split_counts":{"train":350,"validation":75,"test":75},
                "classes":{"real":0,"masked_composite":1,"fake":2}, "samples":[]}
    for i in range(N):
        split = split_for(i)
        for name, label in (("real",0),("fake",2)):
            path = ROOT/"data"/f"{split}_{name}_{i:04}.jpg"
            pool[name][i].convert("RGB").save(path, quality=95)
            manifest["samples"].append({"path":str(path),"split":split,"label":label,"source_id":hashes[name][i],"kind":name})
        rng = random.Random(SEED+i)
        comp, mask = make_composite(pool["real"][i], pool["fake"][i], rng)
        ip = ROOT/"data"/f"{split}_masked_{i:04}.jpg"
        mp = ROOT/"data"/f"{split}_masked_{i:04}_mask.png"
        comp.save(ip, quality=95)
        Image.fromarray(mask*255).save(mp)
        manifest["samples"].append({"path":str(ip),"mask":str(mp),"split":split,"label":1,
                                    "source_id":hashes["real"][i]+":"+hashes["fake"][i],"kind":"synthetic_masked"})
    (ROOT/"split_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    summary={s:{str(c):sum(x['split']==s and x['label']==c for x in manifest['samples']) for c in range(3)} for s in ('train','validation','test')}
    (ROOT/"dataset_summary.json").write_text(json.dumps({"summary":summary,"source_duplicates":0,"split_seed":SEED},indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__ == "__main__": main()
