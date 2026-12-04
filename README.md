# Object-centric learning with developmental constraints

Phase 1: STEVE baseline on MOVi-A. Phase 2: STEVE on DAVIS 2017 (see further below).

## Phase 1 (STEVE baseline)

Phase 1 of the assignment: get STEVE (Singh et al., NeurIPS 2022) running at 64x64 input and report FG-ARI.

The code in `train/` and `eval/` is the authors' official implementation
(https://github.com/singhgautam/steve, `master` and `evaluate` branches), with the small
changes listed under "Modifications".

## Result (Phase 1)

| Model | Dataset | Test set | FG-ARI |
|---|---|---|---|
| STEVE, 64x64, trained from scratch | MOVi-A | 100 videos from the official MOVi-A validation split (held out; not used in training) | **0.353** on the evaluation script's 0-100 scale (about 0.0035 on a 0-1 scale); single seed, seed 0 |

mBO and sample images are not required for this phase.

Note on the scale: `eval_fgari_video.py` multiplies the adjusted Rand index by 100 before printing, so the
printed 0.353 corresponds to an ARI of about 0.0035, i.e. close to chance level.

Caveat: this is a heavily shortened training run (about 9,300 steps versus 200,000 in the original,
700 training videos, 64x64 input, free-tier GPU), and the model had not learned an object-wise
slot decomposition at this point (the reconstruction loss decreased, but slot masks do not yet
align with objects). Only one seed was trained, so there is no standard deviation.

## Training configuration

| Setting | Value |
|---|---|
| Model | STEVE, original architecture and default model settings (15 slots, slot size 192, vocab 4096, 8 decoder blocks, d_model 192) |
| Input size | 64x64 (MOVi-A is only published at 128x128 and 256x256, so frames are downloaded at 128x128 and resized to 64x64 by `data.py` when loaded) |
| Training data | First 1,000 videos of MOVi-A `train`; `train.py` uses the first 70% (700 videos) for training and the next 15% for validation |
| Clip length (`ep_len`) | 3 frames |
| Batch size | 24 |
| Epochs | 40 (about 9,300 steps; the original uses up to 200,000) |
| `lr_warmup_steps` | 1500 (original: 30000) |
| `tau_steps` | 1500 (original: 30000) |
| `lr_half_life` | 11000 (original: 250000) |
| Other settings | defaults from `train.py` (seed 0, lr_dvae 3e-4, lr_enc 1e-4, lr_dec 3e-4, clip 0.05) |
| Hardware | Google Colab free tier, one Tesla T4 |
| Selected checkpoint | `best_model.pt`, best validation loss 184.87 at epoch 38 |

The training length and schedule were reduced because of free-tier compute limits.
Warm-up, temperature annealing and learning-rate half-life were scaled down in proportion to the
shorter run.

## How to reproduce

Run in a GPU environment (tested on Google Colab with a T4).

```bash
pip install tensorboard moviepy tensorflow-datasets
```

### 1. Download training data (MOVi-A, 1,000 videos)

```bash
cd train
python download_movi.py --level a --split train --image_size 128 --max_videos 1000 --out_path /content/data/
```

### 2. Train

```bash
python train.py --data_path '/content/data/*' --image_size 64 --num_workers 2 \
  --epochs 40 --steps 9300 --lr_warmup_steps 1500 --tau_steps 1500 --lr_half_life 11000 \
  --log_path logs
```

Checkpoints are written to `logs/<timestamp>/` (`checkpoint.pt.tar` every epoch,
`best_model.pt` for the best validation loss). To resume after an interruption, rerun the same
command with `--checkpoint_path logs/<timestamp>/checkpoint.pt.tar`.

### 3. Download evaluation data (MOVi-A validation split, with masks)

```bash
cd ../eval
python download_movi_with_masks.py --level a --split validation --image_size 128 --max_videos 100 --out_path /content/eval_data/
```

### 4. Evaluate FG-ARI

```bash
python eval_fgari_video.py --data_path '/content/eval_data/*' --image_size 64 --num_workers 2 \
  --trained_model_paths <path to best_model_until_9300_steps.pt>
```

The last printed line gives the final FG-ARI over all test clips (6-frame clips, the evaluation
script's default).

## Modifications to the original code

- `download_movi.py` and `download_movi_with_masks.py`: added a `--max_videos` argument to limit the
  number of videos downloaded (and removed a stray trailing comma on `b += 1`).
- No changes to the model, `train.py`, `data.py` or the evaluation script for Phase 1.
- Phase 2: `train/data_patched_for_davis.py` is `train/data.py` with the train/validation split of the training folder changed from 70/15/15 to 90/10 (the test videos are held out separately).

## Repository layout

- `train/`: files from the authors' `master` branch (training).
- `eval/`: files from the authors' `evaluate` branch (evaluation). Kept separate because its `data.py`
  differs from the training one.
- `tools/`: `prepare_davis.py` (DAVIS preparation and random 80/20 split), `eval_metrics.py` (FG-ARI and mBO),
  `prepare_co3d.py` (CO3D preparation, for a later phase).
- `data_splits/davis_split.json`: the exact train/val and test video lists used for DAVIS.
- `results/davis_baseline/`: sample segmentations on DAVIS test videos.

## Phase 2: DAVIS 2017 (Task 2.a)

| Model | Dataset | Test set | FG-ARI | mBO |
|---|---|---|---|---|
| STEVE, 64x64, trained from scratch | DAVIS 2017 (unsupervised, 480p) | 18 held-out videos (194 clips of 6 frames, 2,189 ground-truth masks) | **0.081** | **0.249** |

Both metrics are on a 0-1 scale, single seed (seed 0). The scores are low: in the sample images the
slots mostly follow spatial regions and colour patches rather than whole objects.

### Data
- The 90 videos of the DAVIS 2017 unsupervised 480p train/val set were split **randomly 80/20 by video**
  (seed 0): 72 videos for training and validation, 18 videos for testing (`data_splits/davis_split.json`).
- Frames and masks were resized to 64x64 (squashed, not cropped; masks with nearest-neighbour). Of the
  72 videos, 90% were used for training (64 videos) and 10% for validation (8 videos).

### Training configuration
| Setting | Value |
|---|---|
| Model | STEVE, default architecture settings (as in Phase 1) |
| Input size / clip length | 64x64, 3 frames |
| Batch size | 24 (61 batches per epoch) |
| Epochs | 70 (4,270 steps) |
| `lr_warmup_steps`, `tau_steps`, `lr_half_life` | 1800, 1800, 14000 |
| Hardware | Google Colab free tier, one Tesla T4 |
| Evaluated checkpoint | `best_model.pt` from epoch 60 (validation loss 598.4) |

The validation loss is lowest at epoch 60 (598.4) and slightly higher at the last epoch 70 (602.8). In an
earlier, longer run (200 epochs) the validation loss reached its minimum around epoch 50 and then rose to about
750 while the training loss kept falling, i.e. the model overfits the small DAVIS training set, so training was
shortened to 70 epochs. The best-validation checkpoint (`best_model.pt`) was evaluated, not the last epoch.

### Metrics
- **FG-ARI:** adjusted Rand index between the ground-truth object masks and the predicted slot assignment
  (argmax over slots per pixel), computed over foreground pixels only (background ignored), per 6-frame clip,
  averaged over clips.
- **mBO:** for every ground-truth object mask in a frame, the highest IoU with any predicted slot mask,
  averaged over all ground-truth masks and frames.

### How to reproduce
```bash
# 1. download DAVIS and build the 64x64 dataset with the random 80/20 split
wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-Unsupervised-trainval-480p.zip -O davis.zip
unzip -q davis.zip -d davis_raw
python tools/prepare_davis.py --davis_root davis_raw --out davis64 --seed 0 --num_segs 16

# 2. train (use the patched data.py for the 90/10 train/val split)
cp train/data_patched_for_davis.py train/data.py
cd train
python train.py --data_path '../davis64/trainval/*' --image_size 64 --num_workers 2 \
  --epochs 70 --steps 4270 --lr_warmup_steps 1800 --tau_steps 1800 --lr_half_life 14000 \
  --log_path ../logs_davis
cd ..

# 3. evaluate FG-ARI and mBO on the 18 test videos (run from eval/ so that steve.py, ari.py, data.py are found)
cp tools/eval_metrics.py eval/
cd eval
python eval_metrics.py --data_path '../davis64/test/*' --image_size 64 --num_workers 2 \
  --data_num_segs_per_frame 16 --trained_model_path <path to logs_davis/<timestamp>/best_model.pt> \
  --samples_dir ../results/davis_baseline
```

### Sample segmentations
Each image shows, for six consecutive frames: the frame (top), the ground-truth object masks (middle) and the
predicted slot masks (bottom).

![sample 0](results/davis_baseline/sample_00.png)
![sample 1](results/davis_baseline/sample_01.png)
![sample 2](results/davis_baseline/sample_02.png)

## Reference

Singh, Wu, Ahn. Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos.
NeurIPS 2022.
