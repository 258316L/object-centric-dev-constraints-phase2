# Object-centric learning with developmental constraints: Phase 1 (STEVE baseline)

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
- No changes to the model, `train.py`, `data.py` or the evaluation script.

## Repository layout

- `train/`: files from the authors' `master` branch (training).
- `eval/`: files from the authors' `evaluate` branch (evaluation). Kept separate because its `data.py`
  differs from the training one.

## Reference

Singh, Wu, Ahn. Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos.
NeurIPS 2022.
