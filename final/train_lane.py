"""Train or evaluate a JetBot CoordConv lane bundle."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import smooth_l1_loss

from project7.team.road_following import deploy
from project7.team.road_following.model import build_model, preprocess_bgr
from project6.yolo11n import road
from .lane_dataset import LanePairs, samples, split
from .lane_guard import bounds


@torch.no_grad()
def evaluate(model, rows, device):
    model.eval()
    errors, shifts, outside = [], [], []
    for row, (image, changed, target) in zip(rows, LanePairs(rows, False)):
        pred, other = model(torch.stack([image, changed]).to(device)).cpu().numpy()
        if not np.isfinite([pred, other]).all():
            raise ValueError('循線輸出無效')
        errors.append(np.linalg.norm(pred - target) * 112)
        shifts.append(np.linalg.norm(pred - other) * 112)
        lines = road.get_average_lines(cv2.imread(str(row[0])), 'project4_tape')
        limits = bounds(lines, (pred[1] + 1) / 2)
        if limits:
            outside.append(not limits[0] <= pred[0] <= limits[1])
    return dict(samples=len(rows), mean_px=float(np.mean(errors)), p95_px=float(np.percentile(errors, 95)),
                sign_shift_px=float(np.mean(shifts)), bounded=len(outside),
                outside_fraction=float(np.mean(outside)) if outside else None)


def load(folder, device):
    manifest = deploy.read_manifest(folder)
    from project7.team.road_following.candidate_factory import build_candidate
    model = build_candidate(manifest)
    model.load_state_dict(deploy.load_state(folder / manifest['state_file']))
    return model.to(device).eval()


@torch.no_grad()
def export(folder, rows, device):
    state = folder / 'best_steering_model_xy.pth'
    manifest = dict(variant=dict(coord=True, spatial=False, name='course_coordconv'),
                    coord_channels=True, input_shape=[1, 5, 224, 224], state_file=state.name,
                    state_sha256=hashlib.sha256(state.read_bytes()).hexdigest())
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    model = load(folder, device)
    sanity = folder / 'sanity'
    sanity.mkdir()
    checks = []
    for i, (path, *_) in enumerate(rows[:8]):
        dest = sanity / ('sample%d.png' % i)
        image = cv2.imread(str(path))
        if not cv2.imwrite(str(dest), image):
            raise IOError(str(dest))
        xy = model(preprocess_bgr(image, True, device))[0].tolist()
        checks.append(dict(file=dest.name, expected_xy=xy))
    (sanity / 'expected.json').write_text(json.dumps(checks))
    print(deploy.sanity_check(folder, model, manifest, device))
    metrics = evaluate(model, rows, device)
    (folder / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('final/runs/lane'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--consistency', type=float, default=.3)
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--scratch', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--evaluate', type=Path)
    args = parser.parse_args(argv)
    device = 'cuda:' + args.device if args.device.isdigit() else args.device
    if args.evaluate:
        return evaluate(load(args.evaluate, device), samples(args.dataset), device)
    train, val = split(args.dataset)
    print('train', len(train), 'val', len(val), flush=True)
    if args.check_only:
        return
    if min(args.epochs, args.batch, args.patience, args.lr) <= 0 or args.consistency < 0:
        parser.error('請檢查輪數、批次、學習率及一致性權重')
    if args.output.exists() or Path(str(args.output) + '.zip').exists():
        raise ValueError('輸出已存在，請指定新的 --output')
    model = build_model(True, not args.scratch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(LanePairs(train, args.augment), args.batch, shuffle=True)
    args.output.mkdir(parents=True, exist_ok=False)
    best = float('inf')
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        for images, changed, target in loader:
            optimizer.zero_grad()
            target = target.to(device)
            if args.augment:
                pred, other = model(torch.cat([images, changed]).to(device)).chunk(2)
                loss = (smooth_l1_loss(pred, target) + smooth_l1_loss(other, target)) / 2
                loss += args.consistency * smooth_l1_loss(pred, other)
            else:
                loss = smooth_l1_loss(model(images.to(device)), target)
            if not torch.isfinite(loss):
                raise ValueError('loss 無效')
            loss.backward()
            optimizer.step()
            total += loss.item() * len(target)
        metrics = evaluate(model, val, device)
        print(epoch + 1, 'loss', total / len(train), metrics, flush=True)
        if metrics['mean_px'] < best:
            best, saved = metrics['mean_px'], epoch
            torch.save(model.state_dict(), args.output / 'best_steering_model_xy.pth',
                       _use_new_zipfile_serialization=False)
        elif epoch - saved >= args.patience:
            break
    export(args.output, val, device)
    return shutil.make_archive(str(args.output), 'zip', args.output)


if __name__ == '__main__':
    print(main())
