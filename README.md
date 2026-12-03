# Faster flood-filling networks for light-microscopy connectomics

Code for the preprint **Toward whole-brain light-microscopy connectomics: how to accelerate accurate
neuron tracing** (D. N. Wadduwage; bioRxiv link to be added).

![A neuron traced by FFN in the public LICONN data](docs/images/trace_example.png)

*FFN reconstructs one neuron at a time. From a seed point it predicts the neuron inside a small
field of view (a, yellow box), moves the box along the neuron, and repeats: this 12 µm stretch of
neurite took 359 network evaluations (b, one dot per step, colored from first to last). Repeating this for
every neuron is what makes tracing expensive, and what this repository speeds up. Made with the
quick-start code below (`tools/readme_figure.py`).*

LICONN ([Tavakoli et al., *Nature* 2025](https://doi.org/10.1038/s41586-025-08985-1)) images brain
tissue at synaptic resolution with expansion light microscopy and reconstructs neurons with a
flood-filling network (FFN), which traces one neuron at a time through hundreds to thousands of
network evaluations. This repository makes that tracing faster and measures what each speed-up
costs in accuracy, on the public LICONN data:

- **Fast FFN**: the authors' network with the tracing bookkeeping moved to the GPU, 32 neurons
  traced at once and mixed precision (float16 with a float32 output layer). On ten unseen test crops
  (4,579 neurons) it was **4.8× faster than the authors' network at the same mean accuracy**,
  although some individual traces changed.
- **Smaller student networks** distilled from the authors' network (an encoder–decoder, an 8-block
  and a 4-block FFN): 1.5–2.8× faster again, at lower accuracy.
- **Dense segmentation** with a fine-tuned SegNeuron: less accurate than fast FFN, and cheaper only
  when many neurons per crop are wanted.

Trained networks and the run records behind every number in the paper:
[doi:10.5281/zenodo.24764494](https://doi.org/10.5281/zenodo.24764494).

## Install

Linux or macOS, Python 3.12. A CUDA GPU is needed for speed; everything also runs (slowly) on CPU.

```sh
git clone https://github.com/dushanw/liconn_v2 && cd liconn_v2
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt                     # the authors' FFN stack (JAX), pinned
.venv/bin/pip install --no-deps -r requirements-ffn.txt       # FFN at the commit the LICONN paper cites
.venv/bin/pip install -r examples/requirements-torch.txt      # PyTorch, for fast FFN and the students
.venv/bin/python -m liconn_v2.data                            # downloads the public sample crop and FFN checkpoint (hash-checked)
```

On an NVIDIA GPU also install `requirements-cuda.txt` (JAX) and a CUDA build of PyTorch 2.7.1.
Data are cached in `~/ResearchFlow/data/liconn-v2`; set `LICONN_DATA` to put them elsewhere.

## Quick start: trace a neuron with fast FFN

First convert the authors' FFN checkpoint to PyTorch (once, on CPU):

```sh
.venv/bin/python examples/export_teacher.py --out export
```

Then:

```python
import torch
from liconn_v2 import benchmark, data, distil, reference

dev = torch.device('cuda')
image = reference.normalize(data.load_raw_xyz())             # the sample crop, as (z, y, x)
ffn = distil.load_teacher('export/teacher.pt')               # the authors' FFN in PyTorch
net = distil.TeacherNet(ffn, image, dev, fmt='fp16_head32', scale=1 / 16)  # fast FFN's number format
tracer = distil.BatchTracer(net, image.shape, dev, width=32)                # up to 32 neurons at once

seeds = [reference.SEED_XYZ[::-1]]                           # seed points as (z, y, x); add your own
traces = tracer.trace_all(seeds)
mask = benchmark.object_mask(distil.full_canvas(traces[0], image.shape))   # boolean mask of the neuron
print(traces[0].iterations, 'steps,', mask.sum(), 'voxels')
```

For the authors' network in full precision, use `fmt='fp32', scale=1.0`; to trace one neuron at a
time, use `distil.TorchTracer(net, image.shape, dev).trace(seed)`. On CPU use `fmt='fp32'`; the seed
above then reproduces the authors' notebook example (359 steps, about 1.5 minutes on a laptop).

## Names in the paper and in the code

| paper | code | run name in the records |
|---|---|---|
| full FFN, float32, one at a time | `TeacherNet(fmt='fp32')`, `TorchTracer` | `F1` |
| full FFN, float32, 32 at once | `TeacherNet(fmt='fp32')`, `BatchTracer(width=32)` | `F32x32` |
| fast FFN | `TeacherNet(fmt='fp16_head32', scale=1/16)`, `BatchTracer(width=32)` | `F5` |
| encoder–decoder student | `factorised.py` ("factorised" or "dilated" student) | `S10` |
| 8-block student | `pruned.py`, `keep` = last 8 blocks | `P2` (checkpoint `p8`) |
| 4-block student | `pruned.py`, `keep` = last 4 blocks, dilated | `Q2` (checkpoint `p4`) |
| fine-tuned SegNeuron | `segneuron.py`, `segneuron_ft.py` | `segneuron` |
| single-pass ViT | `vitseg.py` | – |

The fast tracer itself is `liconn_v2/fasttrace.py` (JAX, used on the V100) and
`distil.TorchTracer` / `distil.BatchTracer` (PyTorch, used on the B200).

## Reproducing the paper

The test on ten unseen crops (41–50) was run on one NVIDIA B200 per crop and one V100 per crop;
the job scripts are in `cluster/mit/` and `cluster/wahab/`. Each step writes JSON records like those
in the Zenodo deposit, and each judge refuses results recorded with settings other than the
design's.

| paper | entry point | design and results |
|---|---|---|
| Table 1, Figs. 2 and 4: every method on the test crops | `examples/run_unseen.py` (B200), `examples/run_unseen_wahab.py` (V100), `examples/judge_unseen.py` | [unseen_design](docs/unseen_design.md), [unseen_results](docs/unseen_results.md) |
| Table 1: float32, 32 at once | `examples/run_unseen_fp32x32.py`, `examples/judge_fp32_batch.py` | [fp32_batch_results](docs/fp32_batch_results.md) |
| Table 1 and Fig. 4: SegNeuron's B200 time and break-evens | `cluster/mit/unseen_segneuron.sbatch`, `examples/judge_unseen_b200.py` | [unseen_b200_results](docs/unseen_b200_results.md) |
| Fig. 3: three test neurons by every method | `examples/trace_figure_neurons.py` | [figure_neurons_design](docs/figure_neurons_design.md) |
| Student training (distillation and the on-policy round) | `examples/distil_teacher.py`, `examples/train_distil.py`, `examples/train_pruned.py`, `examples/distil_onpolicy.py` | [distil_results](docs/distil_results.md), [prune_results](docs/prune_results.md) |
| Development of fast FFN (Supplementary Fig. 1, Notes 1 and 6) | `examples/run_fasttrace.py`, `examples/run_precision_benchmark.py`, `examples/run_manyseed.py`, `examples/run_fresh.py`, `examples/time_crop11.py` | [docs/README.md](docs/README.md), sections R2 and R3 |
| Step policies and block removal (Supplementary Fig. 2) | `examples/run_policy_benchmark.py`, `examples/run_block_screen.py`, `examples/run_block_benchmark.py` | [postpone_results](docs/postpone_results.md), [block_drop_results](docs/block_drop_results.md) |
| SegNeuron fine-tuning and the ViT (Supplementary Figs. 4–6) | `examples/train_segneuron.py`, `examples/run_segneuron_ft.py`, `examples/train_vitseg.py`, `examples/run_headtohead.py` | [segneuron_finetune_results](docs/segneuron_finetune_results.md), [vitseg_results](docs/vitseg_results.md), [headtohead_results](docs/headtohead_results.md) |

Each script's docstring gives its command line. [docs/README.md](docs/README.md) lists every study
in the order of the paper, with its design (written before the runs), results and evidence.

## How the results are checked

Most studies have an evidence file (`docs/*_evidence.json`) and an evidence test
(`tests/test_*_evidence.py`). The test checks, against the run records, that the code that ran
matches this repository (SHA-256), that the outputs are the recorded ones and that the reported
numbers follow from them. With the Zenodo `records.zip` unpacked so that its run folders sit in `runs/` inside the data cache:

```sh
.venv/bin/python -m unittest discover -s tests -t .
```

Tests whose records are not present are skipped or fail with a missing-file error.

The work was carried out with an AI coding agent (Claude Code) under a review workflow in which
other models checked each method and its evidence; the author made all research decisions.

## Repository layout

| path | contents |
|---|---|
| `liconn_v2/` | the library: reference inference, fast tracer, number formats, PyTorch port, students, SegNeuron and ViT evaluation, scoring |
| `examples/` | command-line entry points: runs, judges and evidence writers |
| `tests/` | unit tests and evidence tests |
| `docs/` | design, results and evidence of every study ([index](docs/README.md)) |
| `cluster/` | Slurm scripts for the V100 (`wahab/`) and B200 (`mit/`) runs |
| `tools/` | a local Neuroglancer viewer for traces |

## Citation and licenses

Please cite the preprint above, the LICONN paper (Tavakoli et al., *Nature* 642, 398–410, 2025) and
FFN (Januszewski et al., *Nature Methods* 15, 605–610, 2018).

Code: MIT (`LICENSE`). LICONN data and the FFN checkpoint: CC BY 4.0, from the public LICONN
release. Parts of `liconn_v2/` follow or re-implement [google/ffn](https://github.com/google/ffn) and
[google-research/connectomics](https://github.com/google-research/connectomics) (Apache-2.0) and
[SegNeuron](https://github.com/yanchaoz/SegNeuron) (MIT); see the module docstrings and
`docs/method_source.md`.
