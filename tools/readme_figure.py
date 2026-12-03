"""The README figure (docs/images/trace_example.png): the authors' FFN tracing the notebook's example
neuron in the public sample crop, with the quick-start code of README.md.

  readme_figure.py --teacher export/teacher.pt --out docs/images/trace_example.png

Runs on CPU in float32 (about 1.5 minutes). Needs matplotlib in addition to the requirements.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from liconn_v2 import benchmark, data, distil, reference  # pylint: disable=g-import-not-at-top


def trace(teacher_path):
  image = reference.normalize(data.load_raw_xyz())
  net = distil.TeacherNet(distil.load_teacher(teacher_path), image, torch.device('cpu'), fmt='fp32')
  t = distil.BatchTracer(net, image.shape, 'cpu', width=32).trace_all([reference.SEED_XYZ[::-1]])[0]
  mask = benchmark.object_mask(distil.full_canvas(t, image.shape))
  return mask, np.array(t.history), np.transpose(data.load_raw_xyz(), [2, 1, 0])


def render(mask, hist, raw, out):
  import matplotlib  # pylint: disable=g-import-not-at-top
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt  # pylint: disable=g-import-not-at-top
  from matplotlib.patches import Rectangle  # pylint: disable=g-import-not-at-top
  VZ, VX = 0.024, 0.018  # µm per voxel (z; y and x)
  PINK, GOLD = '#ff3b8d', '#ffd23f'
  n = len(hist); cmap = plt.cm.viridis; norm = matplotlib.colors.Normalize(0, n - 1)

  fig = plt.figure(figsize=(11, 4.1), dpi=160, facecolor='white')
  # a: one image plane through the seed
  ax = fig.add_axes([0.01, 0.10, 0.27, 0.80])
  z0, y0, x0 = (int(v) for v in hist[0])
  r = 70
  ys, xs = slice(y0 - r, y0 + r), slice(x0 - r, x0 + r)
  img = raw[z0, ys, xs]
  ax.imshow(img, cmap='gray', interpolation='nearest')
  ov = np.ma.masked_where(~mask[z0, ys, xs], np.ones(img.shape))
  ax.imshow(ov, cmap=matplotlib.colors.ListedColormap([PINK]), alpha=0.5, interpolation='nearest')
  ax.add_patch(Rectangle((x0 - 16 - xs.start - 0.5, y0 - 16 - ys.start - 0.5), 33, 33, fill=False, ec=GOLD, lw=1.8))
  ax.text(x0 - 16 - xs.start, y0 - 19 - ys.start, 'FFN field of view', color=GOLD, fontsize=8.5, va='bottom', fontweight='bold')
  sb = 0.5 / VX
  ax.plot([6, 6 + sb], [img.shape[0] - 8] * 2, color='white', lw=2.5)
  ax.text(6 + sb / 2, img.shape[0] - 12, '0.5 µm', color='white', ha='center', va='bottom', fontsize=8)
  ax.set_axis_off()
  ax.set_title('a  One image plane at the seed', fontsize=10, loc='left', fontweight='bold')

  # b: side view of the whole traced neuron (projection along y), with every step of the field of view
  bx = fig.add_axes([0.31, 0.25, 0.67, 0.62])
  proj = mask.any(axis=1)  # (z, x)
  zl, xl = np.nonzero(proj)
  x_lo, x_hi = max(0, xl.min() - 15), min(proj.shape[1], xl.max() + 15)
  ext = [0, proj.shape[0] * VZ, x_lo * VX, x_hi * VX]
  rgba = np.zeros(proj[:, x_lo:x_hi].T.shape + (4,))
  rgba[proj[:, x_lo:x_hi].T] = matplotlib.colors.to_rgba(PINK, 0.35)
  bx.imshow(rgba, origin='lower', extent=ext, aspect='equal', interpolation='nearest', zorder=1)
  bx.scatter(hist[:, 0] * VZ, hist[:, 2] * VX, c=np.arange(n), cmap=cmap, norm=norm, s=9, edgecolors='none', zorder=3)
  bx.scatter([z0 * VZ], [x0 * VX], marker='*', s=160, c=GOLD, edgecolors='k', linewidths=0.6, zorder=4)
  bx.annotate('seed', (z0 * VZ, x0 * VX), xytext=(8, 10), textcoords='offset points', fontsize=8.5)
  bx.set_xlabel('z (µm)', fontsize=8.5); bx.set_ylabel('x (µm)', fontsize=8.5)
  bx.tick_params(labelsize=8)
  for s in ('top', 'right'): bx.spines[s].set_visible(False)
  bx.set_title(f'b  The whole neuron (side view): {n} steps, each a 33³-voxel network evaluation', fontsize=10,
               loc='left', fontweight='bold')
  cax = fig.add_axes([0.31, 0.09, 0.25, 0.03])
  cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), cax=cax, orientation='horizontal')
  cb.set_label('step (first → last)', fontsize=8); cb.ax.tick_params(labelsize=7.5)
  fig.text(0.60, 0.075, 'Pink: the traced neuron. The authors’ FFN, traced with the quick-start code\n'
           '(float32). Public LICONN data (Tavakoli et al., 2025); voxels 18 × 18 × 24 nm.', fontsize=7.5, color='0.35', va='center')
  fig.savefig(out, dpi=160, facecolor='white')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--teacher', type=Path, required=True)
  ap.add_argument('--out', type=Path, required=True)
  args = ap.parse_args()
  render(*trace(args.teacher), args.out)


if __name__ == '__main__':
  main()
