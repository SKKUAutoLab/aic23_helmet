<div align="center">

# Robust Automatic Motorcycle Helmet Violation Detection

**🥇 1st Place Solution — 2023 AI City Challenge, Track 5**

*Team 33 · Automation Lab, Sungkyunkwan University*

[![Paper](https://img.shields.io/badge/Paper-CVPRW%202023-blue)](https://ieeexplore.ieee.org/document/10208752/)
[![Challenge](https://img.shields.io/badge/AI%20City%20Challenge-Track%205-green)](https://www.aicitychallenge.org/2023-data-and-evaluation/)
[![Docker](https://img.shields.io/badge/Docker-supersugar%2Fskku__automation__lab__aic23__track__5-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/supersugar/skku_automation_lab_aic23_track_5)

</div>

---

## Overview

This repository contains the official implementation of our first-place solution to
[Track 5 of the 2023 AI City Challenge](https://www.aicitychallenge.org/2023-data-and-evaluation/),
which asks teams to detect motorcyclists who are not wearing helmets in traffic-camera video.
For each motorcycle, the system finds the driver and up to two passengers and classifies whether
each one is wearing a helmet.

The pipeline has five stages:

1. **Frame extraction**: decode the input videos into individual frames.
2. **Detection**: a YOLOv8x6 detector (1280 px input) finds motorcycles in each frame.
3. **Identification**: an ensemble of five YOLOv8x6 models (320–576 px inputs) runs on each
   motorcycle crop and classifies the riders into 7 classes: `motorbike`, `DHelmet`,
   `DNoHelmet`, `P1Helmet`, `P1NoHelmet`, `P2Helmet` and `P2NoHelmet`.
4. **Heuristic post-processing**: rule-based filtering cleans up and reconciles the
   identification results.
5. **Result writing**: the system writes the final predictions in the challenge submission format.

## Results

Our method ranked **1st** in Track 5 of the 2023 AI City Challenge.

<p align="center">
  <img src="data/aic23_track5_final_rank.png" alt="2023 AI City Challenge Track 5 final leaderboard" width="80%">
</p>

## Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Quick Start with Docker](#quick-start-with-docker)
- [Running from Source](#running-from-source)
- [Training Datasets](#training-datasets)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Repository Structure

```
aic23_helmet/
├── configs/                 # Pipeline configs and class-label definitions
├── data/                    # Input videos and outputs (mounted as a volume in Docker)
├── models_zoo/              # Pretrained weights (download separately, see below)
├── script/                  # Entry-point shell scripts
│   ├── run_track_5_s2_docker.sh
│   ├── run_build_docker.sh
│   └── run_docker.sh
├── src/
│   ├── cameras/             # Pipeline orchestration
│   ├── core/                # Shared I/O, data structures and utilities
│   ├── detectors/           # YOLOv8 detector wrappers (bundled Ultralytics)
│   ├── utils/               # Frame extraction and result visualization
│   └── main_s2.py           # Main entry point
├── Dockerfile
└── requirements.txt
```

## Quick Start with Docker

The easiest way to reproduce our results is to use the prebuilt Docker image, which includes
the pretrained weights.

**Prerequisites:** [Docker](https://docs.docker.com/get-docker/) and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
for GPU support.

### 1. Download the dataset

Download the Track 5 test set from the
[AI City Challenge website](https://www.aicitychallenge.org/2023-data-and-evaluation/) and arrange it as follows:

```
<path_to_dataset>/
└── videos/
    ├── 001.mp4
    ├── 002.mp4
    └── ...
```

### 2. Start the container

Replace `<path_to_dataset>` with the absolute path to your dataset directory:

```bash
docker run \
    --ipc=host \
    --gpus all \
    -v <path_to_dataset>:/usr/src/aic23-track_5/data \
    -it supersugar/skku_automation_lab_aic23_track_5:latest
```

### 3. Run inference

From inside the container, run:

```bash
bash script/run_track_5_s2_docker.sh
```

### 4. Collect the results

The full pipeline takes about 2–3 hours, depending on your hardware. The submission file is written to:

```
<path_to_dataset>/outputs_s2_v8_det_v8_iden/final_result_s2.txt
```

The script also writes visualizations of the intermediate and final detections to
`dets_crop_pkl_debug/` and `dets_final_debug/` in the same output directory.

> **Tip:** To build the image locally instead of pulling it, run `bash script/run_build_docker.sh`.

## Running from Source

### 1. Set up the environment

Install [Miniconda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/linux.html)
or Anaconda, then create and activate the environment:

```bash
conda create --name aic23_track_5 python=3.10
conda activate aic23_track_5
pip install -r requirements.txt
```

### 2. Prepare the data

Download the dataset from the
[AI City Challenge website](https://www.aicitychallenge.org/2023-data-and-evaluation/) and put
the videos in `data/videos/`:

```
aic23_helmet/
└── data/
    └── videos/
        ├── 001.mp4
        └── ...
```

### 3. Download the pretrained weights

Download the weights from our
[model release](https://o365skku-my.sharepoint.com/:f:/g/personal/duongtran_o365_skku_edu/Eo2nfe_g62VNocpi_6mOIjsBFPbXaDiVat1C7vaJ6HLJ_g?e=e5tjcB)
and put them in `models_zoo/`:

```
aic23_helmet/
└── models_zoo/
    └── yolov8/
        ├── yolov8x6_1280_1cls_track_5_filtered_helmet/   # Detector
        ├── yolov8x6_320_7cls_crop_both_v2/               # Identifier ensemble
        ├── yolov8x6_384_7cls_crop_both_v1/
        ├── yolov8x6_448_7cls_crop_both_v1/
        ├── yolov8x6_512_7cls_crop_both_v1/
        └── yolov8x6_576_7cls_crop_both_v1/
```

The exact checkpoint paths are listed in
[configs/solution_2_v8_det_v8_iden_image.yaml](configs/solution_2_v8_det_v8_iden_image.yaml).

### 4. Run inference

The inference script uses the Docker data path by default. Before you run it locally, open
[script/run_track_5_s2_docker.sh](script/run_track_5_s2_docker.sh) and change `DIR_DATA` to point
to your local `data/` directory:

```bash
export DIR_DATA="$DIR_TSS/data"
```

Then run the script from the repository root, because the weight paths in the config are relative to it:

```bash
bash script/run_track_5_s2_docker.sh
```

### 5. Collect the results

The submission file is written to:

```
data/outputs_s2_v8_det_v8_iden/final_result_s2.txt
```

## Training Datasets

The datasets we used to train each stage are available here:

| Component  | Description                                   | Download |
|------------|-----------------------------------------------|----------|
| Detector   | Full-frame motorcycle detection (1 class)     | [Link](https://o365skku-my.sharepoint.com/:f:/g/personal/duongtran_o365_skku_edu/Eo2nfe_g62VNocpi_6mOIjsBFPbXaDiVat1C7vaJ6HLJ_g?e=e5tjcB) |
| Identifier | Motorcycle-crop rider and helmet classification (7 classes) | [Link](https://o365skku-my.sharepoint.com/:f:/g/personal/duongtran_o365_skku_edu/Eo2nfe_g62VNocpi_6mOIjsBFPbXaDiVat1C7vaJ6HLJ_g?e=e5tjcB) |

## Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@inproceedings{tran_robust_2023,
  title     = {Robust Automatic Motorcycle Helmet Violation Detection for an Intelligent Transportation System},
  author    = {Tran, Duong Nguyen-Ngoc and Hoang Pham, Long and Jeon, Hyung-Joon and Nguyen, Huy-Hung and Jeon, Hyung-Min and Tran, Tai Huu-Phuong and Jeon, Jae Wook},
  booktitle = {2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  publisher = {IEEE},
  year      = {2023},
  month     = jun,
  pages     = {5341--5349},
  doi       = {10.1109/CVPRW59228.2023.00563},
  isbn      = {979-8-3503-0249-3},
  url       = {https://ieeexplore.ieee.org/document/10208752/}
}
```

## Acknowledgements

- [AI City Challenge](https://www.aicitychallenge.org/) organizers, for the dataset and benchmark.
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which our detector and identifier models are built on.
