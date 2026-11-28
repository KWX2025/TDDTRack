\# TDDTrack

**Temporal Dual-Memory Disambiguation for RGB-T Tracking**

---

## Introduction

TDDTrack is an RGB-T object tracking framework designed to alleviate target ambiguity and improve tracking robustness in challenging scenarios through temporal dual-memory disambiguation and modality reliability-aware fusion.

The proposed framework incorporates target and distractor memories, modality interference priors, and temporal modality reliability estimation to guide cross-modal feature fusion and suppress interference from similar distractors.

TDDTrack reuses the engineering infrastructure of [CADTrack](https://github.com/IdolLab/CADTrack), including its training, evaluation, and data processing pipelines. However, the proposed methodological components are independently designed, and the novel modules introduced in CADTrack are not incorporated into TDDTrack.

## Method

TDDTrack consists of the following key components:

- **Temporal Dual-Memory Disambiguation:** Maintains positive target memory and negative distractor memory to enhance target representations, suppress interference, and alleviate target ambiguity.

- **Modality Interference Priors:** Estimates modality-specific ambiguity and interference through template-search feature similarity and competing responses in RGB and thermal branches.

- **Temporal Modality Reliability Estimation:** Exploits frame-level quality, historical quality statistics, temporal quality trends, and persistent degradation cues to estimate dynamic modality reliability.

- **Target-Aware Cross-Modal Fusion:** Integrates target evidence, interference priors, and temporal modality reliability to adaptively regulate cross-modal feature fusion.

The main implementation is available in:

[`lib/models/tddtrack/tddtrack.py`](lib/models/tddtrack/tddtrack.py)

## News

- The TDDTrack codebase is available.
- Trained models and benchmark results will be released after validation.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/KWX2025/TDDTRack.git
cd TDDTRack
```

### 2. Create a conda environment

```bash
conda create -n tddtrack python=3.10
conda activate tddtrack
```

### 3. Prepare Mamba dependencies

Download the [Mamba installation bundle](https://pan.baidu.com/s/1Uy1cICsuEKUgv5eMODn5Aw?pwd=a4ja) and extract the source directories into:

```text
mamba_install/
├── causal-conv1d/
├── mamba-1p1p1/
└── selective_scan/
```

Install the required dependencies:

```bash
bash install_tddtrack.sh
```

If necessary, install the system dependency manually:

```bash
sudo apt-get install libturbojpeg
```

Please ensure that your CUDA environment is compatible with the required PyTorch and Mamba versions.

## Data Preparation

The evaluation framework supports the following RGB-T tracking benchmarks:

- GTOT
- RGBT210
- RGBT234
- LasHeR
- VTUAV-ST
- VTUAV-LT

Download the corresponding datasets and organize them as follows:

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

Configure the dataset paths according to your local environment in the following files:

```text
lib/train/admin/local.py
lib/test/evaluation/local.py
RGBT_workspace/test_rgbt_mgpus.py
```

## Pretrained Models

Download the pretrained backbone weights from the [pretraining download link](https://pan.baidu.com/s/15GjTLQboXcfJaTD5sLLRDQ?pwd=hmaa).

Place the corresponding pretrained weights in:

```text
pretrained/
└── DropTrack_k700_800E_alldata.pth.tar
```

The pretrained model path can be configured through `MODEL.PRETRAIN_FILE` in:

```text
experiments/tddtrack/tddtrack.yaml
```

## Training

To train TDDTrack, run:

```bash
bash train.sh
```

Alternatively, use the following command for single-GPU training:

```bash
python tracking/train.py \
    --script tddtrack \
    --config tddtrack \
    --save_dir ./output \
    --mode single \
    --nproc_per_node 1
```

The training configuration is available at:

```text
experiments/tddtrack/tddtrack.yaml
```

The trained checkpoints will be saved in:

```text
output/checkpoints/train/tddtrack/tddtrack/
└── TDDTrack_epXXXX.pth.tar
```

## Evaluation

Before evaluation, configure the dataset paths and prepare the corresponding trained checkpoint.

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

For multi-dataset evaluation, run:

```bash
bash test.sh
```

Please adjust the dataset names, GPU settings, checkpoint paths, and evaluation epochs according to your environment.

## Benchmark Results

The quantitative results and trained models of TDDTrack will be released after validation.

| Method | LasHeR PR | LasHeR NPR | LasHeR SR | RGBT234 MPR | RGBT234 MSR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TDDTrack | - | - | - | - | - |

## Model Zoo

| Model | Configuration | Checkpoint |
| :--- | :---: | :---: |
| TDDTrack | [Config](experiments/tddtrack/tddtrack.yaml) | Coming soon |

## Acknowledgments

We sincerely thank the authors of [CADTrack](https://github.com/IdolLab/CADTrack) for making their code publicly available.

TDDTrack reuses the engineering infrastructure of CADTrack, including its training, evaluation, and data processing pipelines. The methodological components of TDDTrack are independently designed and do not incorporate the novel modules proposed in CADTrack.

We also acknowledge the contributions of the following open-source projects:

- [CADTrack](https://github.com/IdolLab/CADTrack)
- [STTrack](https://github.com/NJU-PCALab/STTrack)
- [IDEA](https://github.com/924973292/IDEA)

We appreciate their valuable contributions to the visual tracking research community.

## Upstream Citation

Please cite CADTrack when using its original methodology or codebase:

```bibtex
@inproceedings{li2026cadtrack,
  title={CADTrack: Learning Contextual Aggregation with Deformable Alignment for Robust RGBT Tracking},
  author={Li, Hao and Wang, Yuhao and Hu, Xiantao and Hao, Wenning and Zhang, Pingping and Wang, Dong and Lu, Huchuan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  year={2026}
}
```

The above citation is provided for acknowledgment of the upstream codebase and does not represent the TDDTrack publication.

## License

This project retains the upstream MIT license and copyright notices.

Please refer to the [LICENSE](LICENSE) file for more details.
