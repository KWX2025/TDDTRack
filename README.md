# TDDTrack

**Temporal Dual-Memory Disambiguation for RGB-T Tracking**

**中文名称：面向 RGB-T 跟踪的时序双记忆消歧。**

TDDTrack is an RGB-T object tracker built on CADTrack. It combines target and
distractor memories with modality interference priors and temporal modality
reliability estimation to guide cross-modal feature fusion and reduce target
ambiguity.

TDDTrack 在 CADTrack 基础上，结合目标/干扰双记忆、模态干扰先验与时序模态可靠性评估，
引导跨模态特征融合，缓解相似干扰物引起的目标歧义。

The name combines **T**emporal, **D**ual-Memory, **D**isambiguation, and **Track**ing.

## Method

- **Dual memory:** positive target memory enhances target features; negative
  distractor memory provides counter-evidence for feature refinement and response
  suppression.
- **Modality interference priors:** template/search feature similarity and
  competing responses estimate ambiguity and interference in RGB and thermal
  branches.
- **Temporal modality reliability:** frame quality, moving averages, quality
  trends, and persistent low-quality observations provide auxiliary reliability
  signals for fusion gates.
- **Target-aware fusion:** shared and difference residuals use target evidence,
  interference priors, and temporal quality to regulate cross-modal fusion.

The primary implementation is
[`lib/models/tddtrack/tddtrack.py`](lib/models/tddtrack/tddtrack.py).
Benchmark scores and TDDTrack checkpoints should be added after validation.
The CADTrack paper, figures, authors, and published results describe the upstream
method and are not presented as TDDTrack results.

## Project naming

| Item | Name |
| --- | --- |
| Git repository | `TDDTrack` |
| Model / tracker class | `TDDTrack` |
| Model builder | `build_tddtrack` |
| Training actor | `TDDTRACKActor` |
| Script / configuration identifier | `tddtrack` |
| Configuration file | `experiments/tddtrack/tddtrack.yaml` |
| Installation script | `install_tddtrack.sh` |
| New training checkpoints | `TDDTrack_epXXXX.pth.tar` |

Suggested GitHub description:

> RGB-T object tracking with temporal dual-memory disambiguation and modality reliability estimation.

## Installation

The installation script retains the dependency versions inherited from the
existing project. Prepare a compatible CUDA environment, then run:

```bash
cd /path/to/TDDTrack
conda create -n tddtrack python=3.10
conda activate tddtrack
```

Download the upstream
[Mamba installation bundle](https://pan.baidu.com/s/1Uy1cICsuEKUgv5eMODn5Aw?pwd=a4ja)
and extract its source directories into:

```text
mamba_install/
├── causal-conv1d/
├── mamba-1p1p1/
└── selective_scan/
```

The script includes `apt-get install libturbojpeg`; install that system package
with the required system permissions before running the remaining installation
steps if necessary.

```bash
bash install_tddtrack.sh
```

## Data and local paths

Place datasets under `data/`, or configure their actual locations in the local
settings. The existing evaluation runner supports GTOT, RGBT210, RGBT234,
LasHeR, VTUAVST, and VTUAVLT.

```text
data/
├── GTOT/
├── RGBT210/
├── RGBT234/
├── LasHeR/
│   ├── train/
│   └── test/
└── VTUAV/
```

Generate machine-specific training and evaluation settings:

```bash
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir ./output
```

Review `lib/train/admin/local.py` and `lib/test/evaluation/local.py` for your
dataset layout. The RGBT evaluation runner also has dataset paths in
`RGBT_workspace/test_rgbt_mgpus.py`; set these before evaluation.

## Training

Place `DropTrack_k700_800E_alldata.pth.tar` under `pretrained/`.
`MODEL.PRETRAIN_FILE` in the YAML configuration accepts a filename relative to
`pretrained/` or an absolute path. The upstream
[pretraining download](https://pan.baidu.com/s/15GjTLQboXcfJaTD5sLLRDQ?pwd=hmaa)
is retained as a reference; match the downloaded file to the configured filename.

```bash
bash train.sh
```

Equivalent command:

```bash
python tracking/train.py --script tddtrack --config tddtrack --save_dir ./output --mode single --nproc_per_node 1
```

New checkpoints are written under
`output/checkpoints/train/tddtrack/tddtrack/TDDTrack_epXXXX.pth.tar`.

## Evaluation

After configuring dataset paths and preparing a checkpoint, for example:

```bash
python RGBT_workspace/test_rgbt_mgpus.py --script_name tddtrack --yaml_name tddtrack --dataset_name LasHeR --threads 1 --num_gpus 1 --epoch 20 --mode sequential
```

`test.sh` retains the existing multi-dataset evaluation loops with the new
`tddtrack` identifier. Review its GPU counts and epoch range before running it.

For existing experiments, evaluation also searches for
`checkpoints/train/cadtrack/cadtrack/CADTrack_epXXXX.pth.tar` under the configured
save directory. Parameter names in the model state dictionary are unchanged.
This naming compatibility does not imply that checkpoints from a different
architecture contain all parameters required by the current model.

For training resume, move or copy a compatible existing checkpoint to the new
training directory and name it `TDDTrack_epXXXX.pth.tar`. The trainer accepts
the previous `CADTrack` model-type metadata while continuing to check model
parameters when loading.

## Preparing a Git repository

The `.gitignore` excludes datasets, weights, experiment outputs, TensorBoard
logs, Python caches, IDE settings, machine-specific local settings, CUDA
installers, and local dependency source bundles.

Use `TDDTrack` as the repository name. The project directory can be renamed to
`TDDTrack` after closing processes that use its current path; regenerate local
settings after moving it.

## Acknowledgments and upstream citation

TDDTrack is developed from [CADTrack](https://github.com/IdolLab/CADTrack).
The inherited project also acknowledges
[STTrack](https://github.com/NJU-PCALab/STTrack) and
[IDEA](https://github.com/924973292/IDEA).
The upstream MIT license and copyright notice are retained in `LICENSE`.

The original CADTrack citation is retained below for attribution. It is not a
TDDTrack publication citation.

```bibtex
@inproceedings{li2026cadtrack,
  title={CADTrack: Learning Contextual Aggregation with Deformable Alignment for Robust RGBT Tracking},
  author={Li, Hao and Wang, Yuhao and Hu, Xiantao and Hao, Wenning and Zhang, Pingping and Wang, Dong and Lu, Huchuan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  year={2026}
}
```
