import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import confusion_matrix

MODELS = [
    ("baseline", "ResNet-18 (Baseline)"),
    ("augmented", "ResNet-18 (Augmented)"),
    ("bg_random", "ResNet-18 (BG Random)"),
    ("convnext_aug", "ConvNeXt-Tiny (Augmented)"),
]

SHORT_NAMES = {
    "Tomato_Bacterial_spot": "Bacterial spot",
    "Tomato_Early_blight": "Early blight",
    "Tomato_Late_blight": "Late blight",
    "Tomato_Leaf_Mold": "Leaf mold",
    "Tomato_Septoria_leaf_spot": "Septoria spot",
    "Tomato_Spider_mites": "Spider mites",
    "Tomato_Yellow_Leaf_Curl_Virus": "Yellow curl virus",
    "Tomato_healthy": "Healthy",
    "Tomato_mosaic_virus": "Mosaic virus",
}


def load_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def build_overall_table(summaries: list[tuple[str, str, dict]]) -> pd.DataFrame:
    rows = []
    for _, label, d in summaries:
        pv = d["plantvillage_test"]
        pd_res = d["plantdoc_test"]
        rows.append({
            "Model": label,
            "PV_Acc": pv["accuracy"],
            "PV_Macro_F1": pv["macro_f1"],
            "PlantDoc_Acc": pd_res["accuracy"],
            "PlantDoc_Macro_F1": pd_res["macro_f1"],
            "Acc_Gap": pv["accuracy"] - pd_res["accuracy"],
            "Macro_F1_Gap": pv["macro_f1"] - pd_res["macro_f1"],
        })
    return pd.DataFrame(rows)


def build_per_class_table(summaries: list[tuple[str, str, dict]], classes: list[str]) -> pd.DataFrame:
    rows = []
    first = summaries[0][2]
    for cls in classes:
        row = {
            "Class": SHORT_NAMES.get(cls, cls),
            "PV_Support": int(first["plantvillage_test"]["report"][cls]["support"]),
            "PD_Support": int(first["plantdoc_test"]["report"][cls]["support"]),
        }
        for key, _, d in summaries:
            row[f"{key}_PV_Recall"] = d["plantvillage_test"]["report"][cls]["recall"]
            row[f"{key}_PD_Recall"] = d["plantdoc_test"]["report"][cls]["recall"]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_per_class_gap(df: pd.DataFrame, summaries: list[tuple[str, str, dict]], out_path: Path) -> None:
    x = np.arange(len(df))
    n = len(summaries)
    w = 0.8 / n
    colors = ["#4C72B0", "#55A868", "#DD8452", "#8172B3"]

    fig, ax = plt.subplots(figsize=(12, 5.2))
    for i, (key, label, _) in enumerate(summaries):
        offset = (i - (n - 1) / 2) * w
        ax.bar(x + offset, df[f"{key}_PD_Recall"], width=w, label=label, color=colors[i % len(colors)])

    ax.set_xticks(x)
    ax.set_xticklabels(df["Class"], rotation=30, ha="right")
    ax.set_ylabel("PlantDoc Recall")
    ax.set_ylim(0, 1.08)
    ax.set_title("Per-Class Out-of-Domain Recall on PlantDoc (All Models >94% In-Domain)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrices(preds_list: list[tuple[str, pd.DataFrame]], classes: list[str], title: str, out_path: Path) -> None:
    labels = [SHORT_NAMES.get(c, c) for c in classes]
    cols = 2
    rows = int(np.ceil(len(preds_list) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 6.2 * rows))
    axes = np.array(axes).reshape(-1)

    for ax in axes[len(preds_list):]:
        ax.axis("off")

    for ax, (name, df) in zip(axes, preds_list):
        cm = confusion_matrix(df["true_label"], df["pred_label"], labels=classes, normalize="true")
        sns.heatmap(
            cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
            xticklabels=labels, yticklabels=labels, ax=ax, cbar=False
        )
        ax.set_title(f"{name} - {title} (Row-Normalized)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=40)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_training_curves(summaries: list[tuple[str, str, dict]], out_path: Path) -> None:
    markers = ["o", "s", "^", "D"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for i, (_, label, d) in enumerate(summaries):
        hist = pd.DataFrame(d["history"])
        m = markers[i % len(markers)]
        axes[0].plot(hist["epoch"], hist["train_loss"], marker=m, markersize=4, label=label)
        axes[1].plot(hist["epoch"], hist["val_macro_f1"], marker=m, markersize=4, label=label)

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.4)

    axes[1].set_title("Validation Macro-F1 (PlantVillage)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.85, 1.01)
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_error_examples(preds_df: pd.DataFrame, model_name: str, data_root: Path, out_path: Path, n: int = 8) -> None:
    errors = preds_df[preds_df["true_label"] != preds_df["pred_label"]].copy()
    if errors.empty:
        return
    errors = errors.sort_values("confidence", ascending=False).head(n)
    cols = 4
    rows = int(np.ceil(len(errors) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.6 * rows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")

    for ax, (_, row) in zip(axes, errors.iterrows()):
        img_path = data_root / row["rel_path"]
        if img_path.exists():
            with Image.open(img_path) as img:
                ax.imshow(img.convert("RGB"))
        t_lbl = SHORT_NAMES.get(row["true_label"], row["true_label"])
        p_lbl = SHORT_NAMES.get(row["pred_label"], row["pred_label"])
        ax.set_title(f"True: {t_lbl}\nPred: {p_lbl} ({row['confidence']:.2f})", fontsize=9)
    fig.suptitle(f"Top High-Confidence PlantDoc Misclassifications ({model_name})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()

    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for key, label in MODELS:
        p = args.results_dir / f"{key}_summary.json"
        if p.exists():
            summaries.append((key, label, load_json(p)))
    if not summaries:
        raise FileNotFoundError(f"No *_summary.json files found in {args.results_dir}")

    classes = sorted([c for c in summaries[0][2]["plantvillage_test"]["report"].keys() if c.startswith("Tomato_")])

    overall_df = build_overall_table(summaries)
    per_class_df = build_per_class_table(summaries, classes)

    overall_df.to_csv(args.results_dir / "overall_metrics.csv", index=False)
    per_class_df.to_csv(args.results_dir / "per_class_gap.csv", index=False)

    print("\n=== OVERALL METRICS ===")
    print(overall_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PER-CLASS RECALL (PLANTDOC) ===")
    pd_cols = ["Class", "PD_Support"] + [f"{k}_PD_Recall" for k, _, _ in summaries]
    print(per_class_df[pd_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_per_class_gap(per_class_df, summaries, fig_dir / "per_class_gap.png")
    plot_training_curves(summaries, fig_dir / "training_curves.png")

    pd_preds = [(label, pd.read_csv(args.results_dir / f"{key}_plantdoc_test_preds.csv")) for key, label, _ in summaries]
    pv_preds = [(label, pd.read_csv(args.results_dir / f"{key}_pv_test_preds.csv")) for key, label, _ in summaries]

    plot_confusion_matrices(pd_preds, classes, "PlantDoc Test", fig_dir / "cm_plantdoc.png")
    plot_confusion_matrices(pv_preds, classes, "PlantVillage Test", fig_dir / "cm_plantvillage.png")

    best_label, best_pd = pd_preds[-1]
    plot_error_examples(best_pd, best_label, args.data_root, fig_dir / "plantdoc_errors.png")
    print(f"\nSaved all figures to {fig_dir}")


if __name__ == "__main__":
    main()
