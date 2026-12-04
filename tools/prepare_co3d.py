"""Build the CO3D subset at 64x64 in STEVE's folder format.

For every chosen category: randomly pick --per_cat sequences (fixed seed); the first --n_train are
training sequences, the rest test sequences.
  <out>/train/<category>__<seq>/<t:08>_image.png
  <out>/test/<category>__<seq>/<t:08>_image.png + <t:08>_mask_00.png (background) + _mask_01.png (object) [+ zeros]
Frames are subsampled (every --frame_step-th frame, at most --max_frames) to keep the data small.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--co3d_root', required=True)
p.add_argument('--categories', nargs='+', required=True)
p.add_argument('--out', required=True)
p.add_argument('--size', type=int, default=64)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--per_cat', type=int, default=100)
p.add_argument('--n_train', type=int, default=80)
p.add_argument('--frame_step', type=int, default=5)
p.add_argument('--max_frames', type=int, default=48)
p.add_argument('--num_segs', type=int, default=2)
args = p.parse_args()

root, out = Path(args.co3d_root), Path(args.out)
rng = random.Random(args.seed)
record = {'seed': args.seed, 'categories': {}}

for cat in args.categories:
    seqs = sorted(d.name for d in (root / cat).iterdir() if d.is_dir() and (d / 'images').is_dir())
    if len(seqs) < args.per_cat:
        print(f'WARNING {cat}: only {len(seqs)} sequences available (wanted {args.per_cat})')
    chosen = rng.sample(seqs, min(args.per_cat, len(seqs)))
    n_train = args.n_train if len(chosen) == args.per_cat else round(0.8 * len(chosen))
    split_of = {s: ('train' if i < n_train else 'test') for i, s in enumerate(chosen)}
    record['categories'][cat] = {'train': chosen[:n_train], 'test': chosen[n_train:]}
    for s, split in split_of.items():
        d = out / split / f'{cat}__{s}'
        d.mkdir(parents=True, exist_ok=True)
        frames = sorted((root / cat / s / 'images').glob('*.jpg'))[::args.frame_step][:args.max_frames]
        for t, fp in enumerate(frames):
            Image.open(fp).convert('RGB').resize((args.size, args.size), Image.LANCZOS).save(d / f'{t:08}_image.png')
            if split == 'test':
                m = np.array(Image.open(root / cat / s / 'masks' / (fp.stem + '.png')).convert('L')) > 127
                m = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize((args.size, args.size), Image.NEAREST)) > 127
                Image.fromarray(((~m) * 255).astype(np.uint8)).save(d / f'{t:08}_mask_00.png')
                Image.fromarray((m * 255).astype(np.uint8)).save(d / f'{t:08}_mask_01.png')
                for n in range(2, args.num_segs):
                    Image.fromarray(np.zeros((args.size, args.size), np.uint8)).save(d / f'{t:08}_mask_{n:02}.png')
    print(cat, ':', len(chosen), 'sequences')

json.dump(record, open(out / 'split.json', 'w'), indent=1)
print('done ->', out)
