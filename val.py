import os
import warnings
from pathlib import Path

import numpy as np
from prettytable import PrettyTable
from ultralytics import RTDETR
from ultralytics.utils.torch_utils import model_info

warnings.filterwarnings("ignore")

MODEL_PATH = "runs/train/exp/weights/best.pt"
DATA_CONFIG = "dataset/data.yaml"
IMAGE_SIZE = 640
BATCH_SIZE = 4
WORKERS = 4
# Choose from: train, val, test
EVAL_SPLIT = "test"
OUTPUT_DIR = "runs/evaluation"
EXPERIMENT_NAME = "tld_rtdetr_test"

# ==================== Utility Functions ====================

def get_file_size(file_path):
    """Return model file size in MB."""
    size_bytes = os.path.getsize(file_path)
    return size_bytes / (1024 * 1024)

def get_model_statistics(model, weight_path, result):
    """Collect model complexity and inference speed."""
    _, parameters, _, flops = model_info(model.model)

    preprocess_ms = result.speed["preprocess"]
    inference_ms = result.speed["inference"]
    postprocess_ms = result.speed["postprocess"]
    total_ms = preprocess_ms + inference_ms + postprocess_ms
    table = PrettyTable()
    table.title = "Model Complexity and Inference Performance"
    table.field_names = [
        "GFLOPs",
        "Parameters",
        "Preprocess Time",
        "Inference Time",
        "Postprocess Time",
        "FPS (Total)",
        "FPS (Inference)",
        "Model Size (MB)"
    ]
    table.add_row([
        f"{flops:.2f}",
        f"{parameters:,}",
        f"{preprocess_ms / 1000:.6f}s",
        f"{inference_ms / 1000:.6f}s",
        f"{postprocess_ms / 1000:.6f}s",
        f"{1000 / total_ms:.2f}",
        f"{1000 / inference_ms:.2f}",
        f"{get_file_size(weight_path):.2f}"
    ])
    return table

def get_detection_metrics(result):
    """Summarize detection metrics for each category and the whole dataset."""
    box_metrics = result.box
    class_names = result.names
    num_classes = box_metrics.p.size
    table = PrettyTable()
    table.title = "Detection Performance"
    table.field_names = [
        "Class",
        "Precision",
        "Recall",
        "F1-Score",
        "mAP50",
        "mAP75",
        "mAP50-95"
    ]
    for class_id in range(num_classes):
        table.add_row([
            class_names[class_id],
            f"{box_metrics.p[class_id]:.4f}",
            f"{box_metrics.r[class_id]:.4f}",
            f"{box_metrics.f1[class_id]:.4f}",
            f"{box_metrics.ap50[class_id]:.4f}",
            f"{box_metrics.all_ap[class_id, 5]:.4f}",
            f"{box_metrics.ap[class_id]:.4f}"
        ])
    table.add_row([
        "Overall",
        f"{result.results_dict['metrics/precision(B)']:.4f}",
        f"{result.results_dict['metrics/recall(B)']:.4f}",
        f"{np.mean(box_metrics.f1[:num_classes]):.4f}",
        f"{result.results_dict['metrics/mAP50(B)']:.4f}",
        f"{np.mean(box_metrics.all_ap[:num_classes, 5]):.4f}",
        f"{result.results_dict['metrics/mAP50-95(B)']:.4f}"
    ])
    return table

# ==================== Evaluation Process ====================

def main():
    weight_file = Path(MODEL_PATH)
    data_file = Path(DATA_CONFIG)

    if not weight_file.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {weight_file}"
        )

    if not data_file.is_file():
        raise FileNotFoundError(
            f"Dataset configuration not found: {data_file}"
        )

    if EVAL_SPLIT not in ("train", "val", "test"):
        raise ValueError(
            "EVAL_SPLIT must be train, val, or test."
        )

    detector = RTDETR(str(weight_file))

    evaluation = detector.val(
        data=str(data_file),
        split=EVAL_SPLIT,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        project=OUTPUT_DIR,
        name=EXPERIMENT_NAME,
        plots=True
    )
    if detector.task != "detect":
        raise ValueError("This evaluation script supports detection tasks only.")

    complexity_table = get_model_statistics(
        detector,
        str(weight_file),
        evaluation
    )
    metrics_table = get_detection_metrics(evaluation)
    print("\n" + "=" * 65)
    print("TLD-RTDETR Evaluation Summary")
    print("=" * 65)
    print(f"Evaluation split: {EVAL_SPLIT}")
    print(f"Model weights: {weight_file}")
    print(f"Dataset configuration: {data_file}")
    print("\n", complexity_table)
    print("\n", metrics_table)
    output_path = Path(evaluation.save_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    report_file = output_path / "paper_data.txt"
    with open(report_file, "w", encoding="utf-8") as file:
        file.write("TLD-RTDETR Evaluation Report\n")
        file.write(f"Evaluation split: {EVAL_SPLIT}\n\n")
        file.write(str(complexity_table))
        file.write("\n\n")
        file.write(str(metrics_table))
        file.write("\n")
    print(f"\nEvaluation report saved to: {report_file}")
if __name__ == "__main__":
    main()
