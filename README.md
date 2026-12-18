# TLD-RTDETR

## 1. Project Overview

This repository provides the implementation of TLD-RTDETR, a lightweight real-time detection transformer designed for tomato leaf disease recognition in complex agricultural scenarios.

The proposed model is developed based on RT-DETR-R18 and incorporates three improvement modules:

- **PConvBlock:** A lightweight backbone module that reduces model parameters and computational complexity while maintaining feature extraction capability.
- **CA-HSFPN:** A feature fusion module that combines Coordinate Attention (CA) and Hybrid Scale Feature Pyramid Network (HSFPN) to suppress background interference and enhance multi-scale feature representation.
- **AIFI-LPE:** An encoding module that introduces learnable positional encoding to improve positional information representation and feature identification.

## 2. Dataset Information

The tomato leaf disease dataset used in this study was obtained from the Roboflow public dataset platform.

- **Dataset Name:** Tomatodiseases / tomato-village-diseases
- **Total Images:** 4,331
- **Number of Classes:** 4
- **Annotation Format:** YOLO object detection format
- **License:** CC BY 4.0

The dataset contains the following four categories:

| Class ID | Class Name |
|---|---|
| 0 | Healthy |
| 1 | Nitrogen Deficiency |
| 2 | Potassium Deficiency |
| 3 | Spotted Wilt Virus |

The dataset is used for model training, validation, and testing. Each image is annotated with bounding boxes corresponding to the tomato leaf disease categories.

## 2. Dataset Information

The tomato leaf disease dataset used in this study was obtained from the Roboflow public dataset platform:

https://universe.roboflow.com/tomatodiseases/tomato-village-diseases

The original dataset contains 4,331 images covering four typical categories: Healthy, Nitrogen Deficiency, Potassium Deficiency, and Spotted Wilt Virus. The dataset provides diverse visual characteristics in terms of lesion morphology, scale distribution, and background complexity.

### 2.1 Dataset Categories

The four categories included in the dataset are listed below:

| Class ID | Class Name |
|---|---|
| 0 | Healthy |
| 1 | Nitrogen Deficiency |
| 2 | Potassium Deficiency |
| 3 | Spotted Wilt Virus |

### 2.2 Data Augmentation

To improve the generalization ability and robustness of the model in complex agricultural environments, diverse data augmentation techniques were applied to the original images using Python and Albumentations.

The data augmentation strategy consists of four aspects:

- **Geometric Transformations:** Affine transformation, random flipping, perspective transformation, and grid distortion are applied to simulate variations in viewing angles.
- **Image Quality Enhancement:** Gaussian noise, brightness and contrast perturbations, and random shadows are introduced to simulate illumination fluctuations and sensor noise.
- **Semantic-Driven Occlusion Augmentation:** Elements such as tomato fruits, stems, water droplets, light spots, and dust are randomly overlaid on images to simulate complex backgrounds and occlusion conditions in real agricultural environments.
- **Random Mixed Augmentation:** Operations and their parameters from geometric transformations, image quality adjustments, and occlusion simulation are randomly combined to increase the diversity of augmented samples.

After data augmentation, the original dataset was expanded from 4,331 to 17,255 images.

### 2.3 Dataset Splitting

After augmentation, the resulting dataset was randomly divided into training, validation, and test sets at a ratio of 7:2:1, respectively.

The dataset distribution is summarized below:

| Dataset Split | Ratio | Number of Images |
|---|---:|---:|
| Training Set | 70% | 12,078 |
| Validation Set | 20% | 3,451 |
| Test Set | 10% | 1,726 |
| **Total** | **100%** | **17,255** |

### 2.4 Dataset Directory Structure

The dataset is organized in the following format:

```text
dataset/
│
├── data.yaml
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
└── labels/
    ├── train/
    ├── val/
    └── test/
```

All annotations are stored in YOLO object detection format, with corresponding image and label files organized into their respective subsets.

### 2.5 Dataset Configuration

The dataset configuration file is located at `dataset/data.yaml`.

An example configuration is provided below:

```yaml
path: /path/to/TLD-RTDETR/dataset

train: images/train
val: images/val
test: images/test

nc: 4

names:
  0: Healthy
  1: Nitrogen Deficiency
  2: Potassium Deficiency
  3: Spotted Wilt Virus
```

Replace `/path/to/TLD-RTDETR/dataset` with the actual absolute path to the dataset directory.

The original dataset is distributed under the CC BY 4.0 license. Please refer to the original Roboflow dataset page for access and attribution information.

## 3. Code Structure

The main files and directories of this project are organized as follows:

```text
TLD-RTDETR/
│
├── AddModel/
│   ├── AIFI_LPE.py
│   ├── CA_HSFPN.py
│   └── PConvBlock.py
│
├── yaml/
│   └── tld-rtdetr.yaml
│
├── dataset/
│   └── data.yaml
│
├── README.md
├── requirements.txt
└── train.py
```

### Description of Main Files

- `AddModel/`: Contains the implementation of the proposed improvement modules.
- `AIFI_LPE.py`: Implements learnable positional encoding for feature enhancement.
- `CA_HSFPN.py`: Implements the coordinate attention-based hybrid feature pyramid network.
- `PConvBlock.py`: Implements the lightweight partial convolution block.
- `tld-rtdetr.yaml`: Model architecture configuration file.
- `data.yaml`: Dataset configuration file, including dataset paths and class names.
- `train.py`: Model training script.
- `requirements.txt`: Required Python packages.

## 4. Environment Configuration

### 4.1 Hardware Requirements

The experimental computing infrastructure is configured as follows:

- **Operating System:** Windows 10
- **CPU:** Intel(R) Core i7-12400
- **GPU:** NVIDIA GeForce RTX 3090
- **GPU Memory:** 24 GB

### 4.2 Software Dependencies

The core software requirements are listed below:

| Component | Version |
|---|---|
| Python | 3.10.14 |
| PyTorch | 2.2.2+cu121 |
| Torchvision | 0.17.2+cu121 |
| timm | 1.0.7 |
| MMCV | 2.2.0 |
| MMEngine | 0.10.4 |
| Triton | 3.2.0 |

Other dependencies are listed in `requirements.txt`.

### 4.3 Environment Setup

Create and activate the Conda environment:

```bash
conda create -n tld-rtdetr python=3.10.14
conda activate tld-rtdetr
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Ensure that the installed PyTorch, Torchvision, and CUDA versions are compatible with the NVIDIA GPU environment.

## 5. Implementation and Usage

### 5.1 Model Configuration

The proposed TLD-RTDETR architecture is configured in:

```text
yaml/tld-rtdetr.yaml
```

The model is developed based on RT-DETR-R18 and integrates the three proposed modules: PConvBlock, CA-HSFPN, and AIFI-LPE.

### 5.2 Dataset Preparation

Before training, prepare the tomato leaf disease dataset according to the directory structure described in Section 2.

Modify the dataset paths in:

```text
dataset/data.yaml
```

Ensure that the training, validation, and testing image directories and their corresponding YOLO-format annotation files are correctly configured.

### 5.3 Model Training

The training script `train.py` is provided below:

```python
import warnings
import os

warnings.filterwarnings('ignore')

from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR(
        'yaml/tld-rtdetr.yaml'
    )

    # Load pretrained weights if necessary
    # model.load('')

    model.train(
        data='dataset/data.yaml',
        cache=False,
        imgsz=640,
        epochs=300,
        batch=4,
        workers=4,
        # device='0,1',
        # resume='last.pt',
        project='runs/train',
        name='exp',
    )
```

Run the training script:

```bash
python train.py
```

The main training parameters are summarized below:

| Parameter | Value |
|---|---|
| Input Image Size | 640 × 640 |
| Epochs | 300 |
| Batch Size | 4 |
| Workers | 4 |
| Cache | False |
| Project Directory | runs/train |
| Experiment Name | exp |

The training results and model weights are saved in:

```text
runs/train/exp/
```

### 5.4 Model Evaluation

The trained model is evaluated using the customized evaluation script `val.py`.

Before evaluation, configure the model weight path and dataset configuration path in the script.

Run the following command:

```bash
python val.py
```

The evaluation dataset can be selected by setting the `EVAL_SPLIT` parameter to `train`, `val`, or `test`.

The evaluation script reports the following metrics:

- Detection performance: Precision, Recall, F1-score, mAP@0.5, mAP@0.75, and mAP@0.5:0.95.
- Model complexity: Number of parameters and GFLOPs.
- Inference performance: Preprocessing time, inference time, postprocessing time, and FPS.
- Model storage: Weight file size.

The evaluation results are automatically saved in `paper_data.txt` under the corresponding output directory.
## 6. Methodology and Evaluation

### 6.1 Evaluation Metrics

The proposed model is evaluated using the following object detection metrics:

- **Precision (P):** Measures the proportion of correctly predicted positive samples among all predicted positive samples.
- **Recall (R):** Measures the proportion of correctly detected objects among all ground-truth objects.
- **mAP@0.5:** Mean Average Precision at an IoU threshold of 0.5.
- **mAP@0.5:0.95:** Mean Average Precision averaged over IoU thresholds from 0.5 to 0.95.
- **Parameters (Params):** Measures the model parameter complexity.
- **GFLOPs:** Measures the computational complexity.
- **Model Size:** Measures the storage requirements of the model.

### 6.2 Ablation Experiments

Ablation experiments are conducted on the tomato leaf disease dataset using RT-DETR-R18 as the baseline to evaluate the contributions of the three proposed modules: PConvBlock (M1), CA-HSFPN (M2), and AIFI-LPE (M3). The modules are progressively integrated to investigate their individual and combined effects on detection accuracy and model complexity. The evaluation metrics include Precision, Recall, mAP50, mAP50-95, FLOPs, parameters, and model size.

The corresponding experimental code is available in the [`Ablation_Experiments`](./Ablation_Experiments/) directory.

### 6.3 Lightweight Module Comparison

To evaluate the lightweighting capability and detection performance of PConvBlock, comparative experiments are conducted with several representative lightweight modules, including MobileNetV4, GhostNet, CGNet, DualConv, and AKConv. All modules are evaluated based on the RT-DETR-R18 baseline. The comparisons focus on model parameters, computational complexity, model size, Recall, and mAP50 to assess the trade-off between model efficiency and detection accuracy.

The corresponding experimental code is available in the [`Lightweight_Comparison`](./Lightweight_Comparison/) directory.
### 6.4 Robustness Evaluation

To investigate the robustness of the proposed model, four types of image degradation are introduced into the tomato leaf disease test dataset:

- Gaussian noise
- Salt-and-pepper noise
- Blur noise
- Weather-related degradation

Multiple degradation severity levels are used to evaluate the model under different image quality conditions.

The mAP@0.5 metric is used to compare the detection performance of TLD-RTDETR and the baseline RT-DETR-R18 under different degradation conditions.

## 7. Experimental Results

The proposed TLD-RTDETR achieves the following performance on the tomato leaf disease detection dataset:

| Metric | TLD-RTDETR |
|---|---:|
| Precision | 94.23% |
| Recall | 87.6% |
| mAP@0.5 | 92.94% |
| Parameters | 12.31M |
| GFLOPs | 39.2G |

Compared with the baseline RT-DETR-R18, the proposed model achieves improved detection performance while reducing model parameters and computational complexity.

## 8. Limitations

Although the proposed model achieves promising detection performance and robustness under simulated image degradation conditions, several limitations remain.

First, the robustness experiments are conducted using simulated image degradation, which cannot fully represent the complexity and variability of real agricultural field environments. Second, further validation under diverse real-world field conditions is needed to assess the generalization ability of the proposed model.

Future work will focus on improving the adaptability and practical deployment of the proposed model in complex agricultural environments.

## 9. Citation

If you use this code in your research, please cite the corresponding paper:

**TLD-RTDETR: An Improved Lightweight Tomato Leaf Disease Detection Algorithm.**

The complete bibliographic information will be updated after publication.

## 10. License and Acknowledgements

The tomato leaf disease dataset used in this study is distributed under the CC BY 4.0 license. Please refer to the original dataset source for its terms of use and attribution requirements.

We acknowledge the contributors of the public dataset and the developers of the RT-DETR framework for providing valuable resources for this research.
