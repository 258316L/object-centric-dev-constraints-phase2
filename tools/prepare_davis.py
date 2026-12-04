"""Convert DAVIS 2017 (unsupervised, 480p, train+val) into STEVE's folder format at 64x64.

Randomly splits the videos 80% / 20% (fixed seed):
  <out>/trainval/<video>/<t:08>_image.png                      (used for training + validation)
  <out>/test/<video>/<t:08>_image.png + <t:08>_mask_<n:02>.png (used for testing; mask_00 = background)
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--davis_root', required=True, help='folder containing JPEGImages/ (searched recursively)')
p.add_argument('--out', required=True)
p.add_argument('--size', type=int, default=64)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--test_frac', type=float, default=0.2)
p.add_argument('--num_segs', type=int, default=16, help='mask channels written per frame (needs max object id + 1)')
args = p.parse_args()

cands = sorted(Path(args.davis_root).glob('**/JPEGImages/480p'))
assert cands, 'JPEGImages/480p not found under --davis_root'
img_root = cands[0]
base = img_root.parent.parent
ann_root = None
for name in ['Annotations_unsupervised', 'Annotations']:
    if (base / name / '480p').is_dir():
        ann_root = base / name / '480p'
        break
assert ann_root is not None, 'annotations folder not found'
print('images :', img_root)
print('masks  :', ann_root)

seqs = sorted(d.name for d in img_root.iterdir() if d.is_dir())
rng = random.Random(args.seed)
shuffled = seqs[:]
rng.shuffle(shuffled)
n_test = max(1, round(args.test_frac * len(seqs)))
test_seqs = sorted(shuffled[:n_test])
trainval_seqs = sorted(shuffled[n_test:])
print(f'{len(seqs)} videos -> {len(trainval_seqs)} train/val, {len(test_seqs)} test')

out = Path(args.out)
for split, names in [('trainval', trainval_seqs), ('test', test_seqs)]:
    for name in names:
        d = out / split / name
        d.mkdir(parents=True, exist_ok=True)
        frames = sorted((img_root / name).glob('*.jpg'))
        for t, fp in enumerate(frames):
            Image.open(fp).convert('RGB').resize((args.size, args.size), Image.LANCZOS).save(d / f'{t:08}_image.png')
            if split == 'test':
                ap = ann_root / name / (fp.stem + '.png')
                ids = np.array(Image.open(ap))
                assert ids.ndim == 2, f'annotation {ap} is not a palette/index image'
                ids = np.array(Image.fromarray(ids.astype(np.uint8)).resize((args.size, args.size), Image.NEAREST))
                assert ids.max() < args.num_segs, f'object id {ids.max()} >= num_segs {args.num_segs}; raise --num_segs'
                for n in range(args.num_segs):
                    Image.fromarray(((ids == n) * 255).astype(np.uint8)).save(d / f'{t:08}_mask_{n:02}.png')

json.dump({'seed': args.seed, 'trainval': trainval_seqs, 'test': test_seqs}, open(out / 'split.json', 'w'), indent=1)
print('done ->', out)
