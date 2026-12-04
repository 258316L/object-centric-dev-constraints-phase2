"""Evaluate a trained STEVE model with FG-ARI and mBO (both reported on a 0-1 scale).

Run from the folder that contains steve.py / ari.py / data.py with GlobVideoDatasetWithMasks
(i.e. the `eval/` folder of your repo).

  python eval_metrics.py --data_path '/content/davis64/test/*' --image_size 64 --num_workers 2 \
      --data_num_segs_per_frame 16 --trained_model_path <best_model.pt> --samples_dir results/davis_baseline

Mask files <t>_mask_00.png ... must exist for every frame; mask_00 is the background and is ignored.
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from steve import STEVE
from data import GlobVideoDatasetWithMasks
from ari import evaluate_ari

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=24)
parser.add_argument('--num_workers', type=int, default=2)
parser.add_argument('--image_size', type=int, default=64)
parser.add_argument('--img_channels', type=int, default=3)
parser.add_argument('--ep_len', type=int, default=6)
parser.add_argument('--trained_model_path', required=True)
parser.add_argument('--data_path', required=True)
parser.add_argument('--data_num_segs_per_frame', type=int, default=16)
parser.add_argument('--samples_dir', default=None, help='if set, save a few segmentation images here')
parser.add_argument('--num_samples', type=int, default=8)
parser.add_argument('--num_iterations', type=int, default=2)
parser.add_argument('--num_slots', type=int, default=15)
parser.add_argument('--cnn_hidden_size', type=int, default=64)
parser.add_argument('--slot_size', type=int, default=192)
parser.add_argument('--mlp_hidden_size', type=int, default=192)
parser.add_argument('--num_predictor_blocks', type=int, default=1)
parser.add_argument('--num_predictor_heads', type=int, default=4)
parser.add_argument('--predictor_dropout', type=int, default=0.0)
parser.add_argument('--vocab_size', type=int, default=4096)
parser.add_argument('--num_decoder_blocks', type=int, default=8)
parser.add_argument('--num_decoder_heads', type=int, default=4)
parser.add_argument('--d_model', type=int, default=192)
parser.add_argument('--dropout', type=int, default=0.1)


def fg_ari(true_masks, pred_masks):
    """true_masks: (B,T,N,1,H,W) incl. background at index 0; pred_masks: (B,T,K,1,H,W). Returns mean ARI in [0,1]."""
    t = true_masks.permute(0, 2, 1, 3, 4, 5)[:, 1:].flatten(start_dim=2)
    p = pred_masks.permute(0, 2, 1, 3, 4, 5).flatten(start_dim=2)
    return evaluate_ari(t, p)


def mbo(true_masks, pred_masks):
    """Per-frame mean best overlap. Returns (sum of best IoUs, number of GT masks)."""
    B, T, N = true_masks.shape[:3]
    K = pred_masks.shape[2]
    gt = true_masks[:, :, 1:].flatten(start_dim=3).float()                       # B,T,N-1,HW  (background dropped)
    idx = torch.argmax(pred_masks.flatten(start_dim=3), dim=2)                   # B,T,HW
    pr = torch.nn.functional.one_hot(idx, K).permute(0, 1, 3, 2).float()         # B,T,K,HW
    inter = torch.einsum('btgd,btkd->btgk', gt, pr)
    union = gt.sum(-1)[..., None] + pr.sum(-1)[:, :, None, :] - inter
    iou = inter / union.clamp(min=1)
    best = iou.max(dim=-1).values                                                # B,T,N-1
    present = gt.sum(-1) > 0                                                     # only GT masks that exist in the frame
    return best[present].sum().item(), int(present.sum().item())


def colorize(label_map, n):
    rng = np.random.RandomState(3)
    palette = rng.randint(40, 255, size=(max(n, 2) + 1, 3)).astype(np.uint8)
    palette[0] = 0
    return palette[label_map]


def save_sample(path, video, true_masks, pred_masks):
    """Rows: frame | ground truth | prediction, one column per time step."""
    T = video.shape[0]
    gt_ids = (true_masks[:, 1:, 0].numpy() > 0.5)                                # T,N-1,H,W
    gt_lab = np.where(gt_ids.any(1), gt_ids.argmax(1) + 1, 0)                    # 0 = background
    pr_lab = pred_masks[:, :, 0].argmax(1).numpy() + 1
    cols = []
    for t in range(T):
        img = (video[t].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        cols.append(np.concatenate([img, colorize(gt_lab[t], true_masks.shape[1]), colorize(pr_lab[t], pred_masks.shape[1])], 0))
    Image.fromarray(np.concatenate(cols, 1)).resize((T * 128, 3 * 128), Image.NEAREST).save(path)


if __name__ == '__main__':
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    ds = GlobVideoDatasetWithMasks(root=args.data_path, img_size=args.image_size, num_segs=args.data_num_segs_per_frame,
                                   ep_len=args.ep_len, img_glob='????????_image.png')
    print('test clips:', len(ds))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=False)

    model = STEVE(args)
    model.load_state_dict(torch.load(args.trained_model_path, map_location='cpu'))
    model = model.cuda().eval()

    ari_sum, ari_n, bo_sum, bo_n, saved = 0., 0, 0., 0, 0
    if args.samples_dir:
        os.makedirs(args.samples_dir, exist_ok=True)
    with torch.no_grad():
        for video, true_masks in loader:
            _, _, pred = model.encode(video.cuda())
            pred, tm = pred.cpu(), true_masks
            b = video.shape[0]
            ari_sum += fg_ari(tm, pred) * b
            ari_n += b
            s, n = mbo(tm, pred)
            bo_sum += s
            bo_n += n
            while args.samples_dir and saved < args.num_samples and saved < b:
                save_sample(os.path.join(args.samples_dir, f'sample_{saved:02}.png'), video[saved], tm[saved], pred[saved])
                saved += 1

    print(f'FG-ARI (0-1 scale) = {ari_sum / ari_n:.4f}   mBO (0-1 scale) = {bo_sum / bo_n:.4f}   clips = {ari_n}  GT masks = {bo_n}')
