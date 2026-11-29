import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

# Format: canonical_label -> (PlantVillage folder, PlantDoc folder)
CLASS_MAP = {
    "Tomato_healthy": (
        "Tomato___healthy",
        "Tomato leaf",
    ),
    "Tomato_Early_blight": (
        "Tomato___Early_blight",
        "Tomato Early blight leaf",
    ),
    "Tomato_Bacterial_spot": (
        "Tomato___Bacterial_spot",
        "Tomato leaf bacterial spot",
    ),
    "Tomato_Late_blight": (
        "Tomato___Late_blight",
        "Tomato leaf late blight",
    ),
    "Tomato_mosaic_virus": (
        "Tomato___Tomato_mosaic_virus",
        "Tomato leaf mosaic virus",
    ),
    "Tomato_Yellow_Leaf_Curl_Virus": (
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato leaf yellow virus",
    ),
    "Tomato_Leaf_Mold": (
        "Tomato___Leaf_Mold",
        "Tomato mold leaf",
    ),
    "Tomato_Septoria_leaf_spot": (
        "Tomato___Septoria_leaf_spot",
        "Tomato Septoria leaf spot",
    ),
    "Tomato_Spider_mites": (
        "Tomato___Spider_mites Two-spotted_spider_mite",
        "Tomato two spotted spider mites leaf",
    ),
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_leaf_map(pv_root: Path) -> dict:
    for candidate in [
        pv_root / "leaf_grouping" / "leaf-map.json",
        pv_root / "leaf-map.json",
    ]:
        if candidate.exists():
            with open(candidate, "r") as f:
                raw = json.load(f)
            return {k.lower().strip(): v for k, v in raw.items()}
    raise FileNotFoundError(f"Could not find leaf-map.json under {pv_root}")


def get_leaf_id(filename: str, pv_folder: str, leaf_map: dict) -> tuple[str, bool]:
    """Match official PlantVillage leaf-grouping lookup logic."""
    ident = filename.replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    for ext in [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]:
        ident = ident.replace(ext, "")
    lookup_key = ident.lower().strip()

    if lookup_key in leaf_map:
        val = leaf_map[lookup_key]
        if isinstance(val, list) and len(val) > 0:
            leaf_id = str(val[0])
        else:
            leaf_id = str(val)
        return f"{pv_folder}::{leaf_id}", True

    return f"{pv_folder}::fallback_{lookup_key}", False


def is_valid_image(path: Path, verify_pil: bool = False) -> bool:
    if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
        return False
    if path.stat().st_size == 0:
        return False
    if verify_pil:
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception:
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Directory containing PlantVillage-Dataset and PlantDoc-Dataset",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("manifests/dataset_manifest.csv"),
        help="Path to save the processed file list CSV",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pv_root = args.data_root / "PlantVillage-Dataset"
    pv_color = pv_root / "raw" / "color"
    pd_root = args.data_root / "PlantDoc-Dataset"

    leaf_map = load_leaf_map(pv_root)
    canonical_names = list(CLASS_MAP.keys())
    class_to_id = {name: idx for idx, name in enumerate(canonical_names)}

    # 1. Index PlantVillage (9 mapped tomato classes only)
    pv_rows = []
    matched_count = 0
    for canonical, (pv_folder, _) in CLASS_MAP.items():
        folder_path = pv_color / pv_folder
        if not folder_path.exists():
            raise FileNotFoundError(f"Missing PlantVillage folder: {folder_path}")

        for img_path in sorted(folder_path.iterdir()):
            if not is_valid_image(img_path, verify_pil=False):
                continue
            leaf_id, matched = get_leaf_id(img_path.name, pv_folder, leaf_map)
            matched_count += int(matched)
            pv_rows.append(
                {
                    "rel_path": str(img_path.relative_to(args.data_root)),
                    "dataset": "plantvillage",
                    "split": "",
                    "original_label": pv_folder,
                    "canonical_label": canonical,
                    "class_id": class_to_id[canonical],
                    "leaf_id": leaf_id,
                }
            )

    pv_df = pd.DataFrame(pv_rows)

    # 2. Leaf-grouped stratified split: 64% train / 16% val / 20% test
    sgkf_test = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    trainval_idx, test_idx = next(
        sgkf_test.split(pv_df, pv_df["class_id"], pv_df["leaf_id"])
    )

    pv_df.loc[test_idx, "split"] = "pv_test"
    tv_df = pv_df.iloc[trainval_idx].reset_index(drop=True)

    sgkf_val = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    tr_sub_idx, val_sub_idx = next(
        sgkf_val.split(tv_df, tv_df["class_id"], tv_df["leaf_id"])
    )

    pv_df.loc[trainval_idx[tr_sub_idx], "split"] = "pv_train"
    pv_df.loc[trainval_idx[val_sub_idx], "split"] = "pv_val"

    # Verify zero leaf leakage across PlantVillage splits
    train_leaves = set(pv_df.loc[pv_df["split"] == "pv_train", "leaf_id"])
    val_leaves = set(pv_df.loc[pv_df["split"] == "pv_val", "leaf_id"])
    test_leaves = set(pv_df.loc[pv_df["split"] == "pv_test", "leaf_id"])
    assert train_leaves.isdisjoint(val_leaves), "Leaf leakage between train and val!"
    assert train_leaves.isdisjoint(test_leaves), "Leaf leakage between train and test!"
    assert val_leaves.isdisjoint(test_leaves), "Leaf leakage between val and test!"

    # 3. Index PlantDoc (combine train + test as external OOD test set)
    pd_rows = []
    skipped_pd = 0
    for canonical, (_, pd_folder) in CLASS_MAP.items():
        for sub in ["train", "test"]:
            folder_path = pd_root / sub / pd_folder
            if not folder_path.exists():
                continue
            for img_path in sorted(folder_path.iterdir()):
                if not is_valid_image(img_path, verify_pil=True):
                    skipped_pd += 1
                    continue
                pd_rows.append(
                    {
                        "rel_path": str(img_path.relative_to(args.data_root)),
                        "dataset": "plantdoc",
                        "split": "plantdoc_test",
                        "original_label": f"{sub}/{pd_folder}",
                        "canonical_label": canonical,
                        "class_id": class_to_id[canonical],
                        "leaf_id": f"plantdoc::{sub}/{pd_folder}/{img_path.name}",
                    }
                )

    pd_df = pd.DataFrame(pd_rows)
    manifest = pd.concat([pv_df, pd_df], ignore_index=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False)

    print(f"Saved manifest to {args.output} ({len(manifest)} total images)")
    print(
        f"PlantVillage leaf-map match rate: {matched_count}/{len(pv_df)} "
        f"({100.0 * matched_count / len(pv_df):.1f}%)"
    )
    print(f"Unique PlantVillage leaf groups: {pv_df['leaf_id'].nunique()}")
    if skipped_pd:
        print(f"Skipped {skipped_pd} non-image or corrupted files in PlantDoc")
    print("\nClass counts by split:")
    print(
        pd.crosstab(manifest["canonical_label"], manifest["split"])[
            ["pv_train", "pv_val", "pv_test", "plantdoc_test"]
        ]
    )


if __name__ == "__main__":
    main()
