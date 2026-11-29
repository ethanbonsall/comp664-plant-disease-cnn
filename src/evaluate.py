import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import confusion_matrix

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


def build_overall_table(base: dict, aug: dict) -> pd.DataFrame:
    rows = []
    for name, d in [("Baseline", base), ("Augmented", aug)]:
        pv = d["plantvillage_test"]
        pd_res = d["plantdoc_test"]
        rows.append({
            "Model": name,
            "PV_Acc": pv["accuracy"],
            "PV_Macro_F1": pv["macro_f1"],
            "PlantDoc_Acc": pd_res["accuracy"],
            "PlantDoc_Macro_F1": pd_res["macro_f1"],
            "Acc_Gap": pv["accuracy"] - pd_res["accuracy"],
            "Macro_F1_Gap": pv["macro_f1"] - pd_res["macro_f1"],
        })
    return pd.DataFrame(rows)


def build_per_class_table(base: dict, aug: dict, classes: list[str]) -> pd.DataFrame:
    rows = []
    for cls in classes:
        b_pv = base["plantvillage_test"]["report"][cls]
        b_pd = base["plantdoc_test"]["report"][cls]
        a_pv = aug["plantvillage_test"]["report"][cls]
        a_pd = aug["plantdoc_test"]["report"][cls]
        rows.append({
            "Class": SHORT_NAMES.get(cls, cls),
            "PV_Support": int(b_pv["support"]),
            "PD_Support": int(b_pd["support"]),
            "Base_PV_Recall": b_pv["recall"],
            "Base_PD_Recall": b_pd["recall"],
            "Base_Recall_Gap": b_pv["recall"] - b_pd["recall"],
            "Aug_PV_Recall": a_pv["recall"],
            "Aug_PD_Recall": a_pd["recall"],
            "Aug_Recall_Gap": a_pv["recall"] - a_pd["recall"],
            "PD_Recall_Gain": a_pd["recall"] - b_pd["recall"],
        })
    return pd.DataFrame(rows)


def plot_per_class_gap(df: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(df))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w, df["Base_PV_Recall"], width=w, label="Baseline (PlantVillage)", color="#4C72B0")
    ax.bar(x, df["Base_PD_Recall"], width=w, label="Baseline (PlantDoc)", color="#DD8452")
    ax.bar(x + w, df["Aug_PD_Recall"], width=w, label="Augmented (PlantDoc)", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Class"], rotation=30, ha="right")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.08)
    ax.set_title("Per-Class Recall: In-Domain vs. Out-of-Domain (PlantDoc)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrices(base_df: pd.DataFrame, aug_df: pd.DataFrame, classes: list[str], title: str, out_path: Path) -> None:
    labels = [SHORT_NAMES.get(c, c) for c in classes]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, df, name in [(axes[0], base_df, "Baseline"), (axes[1], aug_df, "Augmented")]:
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


def plot_training_curves(base: dict, aug: dict, out_path: Path) -> None:
    b_hist = pd.DataFrame(base["history"])
    a_hist = pd.DataFrame(aug["history"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(b_hist["epoch"], b_hist["train_loss"], marker="o", label="Baseline")
    axes[0].plot(a_hist["epoch"], a_hist["train_loss"], marker="s", label="Augmented")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.4)

    axes[1].plot(b_hist["epoch"], b_hist["val_macro_f1"], marker="o", label="Baseline")
    axes[1].plot(a_hist["epoch"], a_hist["val_macro_f1"], marker="s", label="Augmented")
    axes[1].set_title("Validation Macro-F1 (PlantVillage)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_error_examples(preds_df: pd.DataFrame, data_root: Path, out_path: Path, n: int = 8) -> None:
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
    fig.suptitle("Top High-Confidence PlantDoc Misclassifications (Augmented Model)", fontsize=12)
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

    base = load_json(args.results_dir / "baseline_summary.json")
    aug = load_json(args.results_dir / "augmented_summary.json")

    classes = sorted([c for c in base["plantvillage_test"]["report"].keys() if c.startswith("Tomato_")])

    overall_df = build_overall_table(base, aug)
    per_class_df = build_per_class_table(base, aug, classes)

    overall_df.to_csv(args.results_dir / "overall_metrics.csv", index=False)
    per_class_df.to_csv(args.results_dir / "per_class_gap.csv", index=False)

    print("\n=== OVERALL METRICS ===")
    print(overall_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== PER-CLASS RECALL & DOMAIN GAP ===")
    print(per_class_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_per_class_gap(per_class_df, fig_dir / "per_class_gap.png")
    plot_training_curves(base, aug, fig_dir / "training_curves.png")

    base_pd = pd.read_csv(args.results_dir / "baseline_plantdoc_test_preds.csv")
    aug_pd = pd.read_csv(args.results_dir / "augmented_plantdoc_test_preds.csv")
    plot_confusion_matrices(base_pd, aug_pd, classes, "PlantDoc Test", fig_dir / "cm_plantdoc.png")

    base_pv = pd.read_csv(args.results_dir / "baseline_pv_test_preds.csv")
    aug_pv = pd.read_csv(args.results_dir / "augmented_pv_test_preds.csv")
    plot_confusion_matrices(base_pv, aug_pv, classes, "PlantVillage Test", fig_dir / "cm_plantvillage.png")

    plot_error_examples(aug_pd, args.data_root, fig_dir / "plantdoc_errors.png")
    print(f"\nSaved all figures to {fig_dir}")


if __name__ == "__main__":
    main()
