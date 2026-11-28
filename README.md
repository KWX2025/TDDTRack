# TDDTrack: Target–Distractor Discrimination for RGB-T Tracking

**Weixin Kong, Fangmei Chen, Haoxiang Qin, Lifeng Wang, Mengyin Wang, Fasheng Wang, Haojie Li**

## Introduction

TDDTrack is a target–distractor discrimination framework for RGB-T tracking that explicitly addresses temporal distractor accumulation and cross-modal distractor interference. Instead of relying solely on target enhancement, TDDTrack jointly enhances reliable target cues and suppresses confusing distractors at both the feature and score-map levels.

## Framework

<p align="center">
  <img src="assets/framework.png" alt="Overall architecture of TDDTrack" width="100%">
</p>

<p align="center"><em>Overall framework of TDDTrack (Fig. 4 in the manuscript).</em></p>

## Method

TDDTrack introduces two core components:

- **Target–Distractor Memory (TDM):** Separately maintains target memory and distractor memory. The target memory preserves stable historical target cues to enhance current representations, while the distractor memory accumulates recurrent distractor patterns and suppresses high-risk regions at both the feature and score-map levels.
- **Distractor-guided Decoupled Fusion (DDF):** Estimates modality-specific distractor priors using peak competition, distractor density, and temporal reliability. It decouples RGB-T representations into target-shared and modality-difference cues and adaptively fuses them under distractor guidance.

The main implementation is available in [`lib/models/tddtrack/tddtrack.py`](lib/models/tddtrack/tddtrack.py).

## Benchmark Results

The following results are reported in the TDDTrack manuscript. All tracking scores are percentages.

| Dataset | PR | NPR | SR | MPR | MSR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GTOT | 96.1 | — | 78.9 | — | — |
| RGBT210 | 91.8 | — | 66.9 | — | — |
| RGBT234 | — | — | — | 92.7 | 68.4 |
| LasHeR | 78.3 | 75.7 | 62.0 | — | — |
| VTUAV-ST | — | — | — | 90.1 | 78.1 |
| VTUAV-LT | — | — | — | 61.8 | 54.2 |

### Model Efficiency

Performance and computational efficiency on LasHeR, reported on an NVIDIA RTX 4090D GPU with a batch size of 1:

| Model | Backbone | PR | NPR | SR | Params | MACs | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| TDDTrack-B | ViT-B | 78.3 | 75.7 | 62.0 | 144.1M | 77.7G | 106.0 |
| TDDTrack-S | ViT-S | 66.3 | 63.8 | 53.5 | 38.6M | 22.8G | 169.0 |
| TDDTrack-T | ViT-T | 62.2 | 59.3 | 50.5 | 11.3M | 6.86G | 170.7 |

## Qualitative Results

<p align="center">
  <img src="assets/qualitative.png" alt="Qualitative comparison on challenging LasHeR sequences" width="100%">
</p>

<p align="center"><em>Qualitative comparison with STTrack, CKD, BAT, and TBSI on challenging LasHeR sequences (Fig. 8 in the manuscript). Green boxes denote ground truth.</em></p>

## Installation

Clone the repository and create a conda environment:

```bash
git clone https://github.com/KWX2025/TDDTRack.git
cd TDDTRack
conda create -n tddtrack python=3.10
conda activate tddtrack
```

Download the upstream [Mamba installation bundle](https://pan.baidu.com/s/1Uy1cICsuEKUgv5eMODn5Aw?pwd=a4ja) and extract the source directories into:

```text
mamba_install/
├── causal-conv1d/
├── mamba-1p1p1/
└── selective_scan/
```

Install the dependencies using the installation script:

```bash
bash install_tddtrack.sh
```

If necessary, install the system dependency separately:

```bash
sudo apt-get install libturbojpeg
```

Ensure that CUDA, PyTorch, and the inherited dependencies are compatible with your environment.

## Data Preparation

Download the datasets and organize them as follows, or configure their actual paths in your local settings:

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

Generate the local environment settings:

```bash
python tracking/create_default_local_file.py \
    --workspace_dir . \
    --data_dir ./data \
    --save_dir ./output
```

Review and configure dataset paths in:

- `lib/train/admin/local.py`
- `lib/test/evaluation/local.py`
- `RGBT_workspace/test_rgbt_mgpus.py`

## Training

Download the upstream [pretrained weights](https://pan.baidu.com/s/15GjTLQboXcfJaTD5sLLRDQ?pwd=hmaa) and place the DropMAE checkpoint under `pretrained/`:

```text
pretrained/
└── DropTrack_k700_800E_alldata.pth.tar
```

Ensure that the checkpoint filename matches `MODEL.PRETRAIN_FILE` in [`experiments/tddtrack/tddtrack.yaml`](experiments/tddtrack/tddtrack.yaml).

To train TDDTrack:

```bash
bash train.sh
```

Alternatively, for single-GPU training:

```bash
python tracking/train.py \
    --script tddtrack \
    --config tddtrack \
    --save_dir ./output \
    --mode single \
    --nproc_per_node 1
```

The manuscript uses a ViT-B backbone initialized with DropMAE weights, AdamW, 20 epochs, 60,000 training pairs per epoch, a batch size of 8, and template/search resolutions of 128×128 and 256×256, respectively. Configure the training settings for your experiment accordingly.

New training checkpoints are saved under:

```text
output/checkpoints/train/tddtrack/tddtrack/TDDTrack_epXXXX.pth.tar
```

## Evaluation

Configure the dataset paths and prepare a compatible trained checkpoint before evaluation.

For example, to evaluate TDDTrack on LasHeR:

```bash
python RGBT_workspace/test_rgbt_mgpus.py \
    --script_name tddtrack \
    --yaml_name tddtrack \
    --dataset_name LasHeR \
    --threads 1 \
    --num_gpus 1 \
    --epoch 20 \
    --mode sequential
```

For multi-dataset evaluation:

```bash
bash test.sh
```

Adjust dataset names, GPU counts, and checkpoint epochs as needed. The evaluation framework supports GTOT, RGBT210, RGBT234, LasHeR, VTUAV-ST, and VTUAV-LT.

## Acknowledgments

We thank the authors of [CADTrack](https://github.com/IdolLab/CADTrack) for releasing their open-source codebase. TDDTrack reuses CADTrack's engineering infrastructure, including the training, evaluation, and data processing pipelines. Only the engineering code framework is reused; TDDTrack does not adopt the methodological innovations proposed in CADTrack. The proposed Target–Distractor Memory (TDM) and Distractor-guided Decoupled Fusion (DDF) modules are independently designed.

We also acknowledge [STTrack](https://github.com/NJU-PCALab/STTrack) and [IDEA](https://github.com/924973292/IDEA) for their contributions to the inherited codebase.

The following citation is provided to acknowledge the upstream CADTrack project:

```bibtex
@inproceedings{li2026cadtrack,
  title={CADTrack: Learning Contextual Aggregation with Deformable Alignment for Robust RGBT Tracking},
  author={Li, Hao and Wang, Yuhao and Hu, Xiantao and Hao, Wenning and Zhang, Pingping and Wang, Dong and Lu, Huchuan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  year={2026}
}
```

## License

The upstream MIT license and copyright notices are retained. Please refer to the [LICENSE](LICENSE) file for details.
