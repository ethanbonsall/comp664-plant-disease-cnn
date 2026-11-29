import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, ResNet18_Weights, convnext_tiny, resnet18

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_segmented_lookup(data_root: Path) -> dict[tuple[str, str], Path]:
    """Map (class_folder, lowercase_stem) -> segmented image path."""
    seg_root = data_root / "PlantVillage-Dataset" / "raw" / "segmented"
    lookup = {}
    if not seg_root.exists():
        return lookup
    for folder in seg_root.iterdir():
        if not folder.is_dir():
            continue
        for p in folder.iterdir():
            if not p.is_file():
                continue
            stem = p.stem.lower().replace("_final_masked", "")
            lookup[(folder.name, stem)] = p
    return lookup


def make_random_background(h: int, w: int) -> np.ndarray:
    """Generate a synthetic cluttered background (random base + patches + noise)."""
    base_color = np.random.randint(0, 256, size=(1, 1, 3), dtype=np.int16)
    bg = np.broadcast_to(base_color, (h, w, 3)).copy()

    # Add 3-8 random colored blocks to mimic foliage, soil, sky, and shadows
    for _ in range(random.randint(3, 8)):
        y1 = random.randint(0, h - 1)
        x1 = random.randint(0, w - 1)
        y2 = min(h, y1 + random.randint(h // 8, h // 2))
        x2 = min(w, x1 + random.randint(w // 8, w // 2))
        patch_color = np.random.randint(0, 256, size=(1, 1, 3), dtype=np.int16)
        bg[y1:y2, x1:x2] = patch_color

    noise = np.random.normal(0, 18, size=(h, w, 3)).astype(np.int16)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


class LeafDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Path,
        transform,
        bg_random: bool = False,
        seg_lookup: dict | None = None,
        bg_prob: float = 0.8,
    ):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.transform = transform
        self.bg_random = bg_random
        self.seg_lookup = seg_lookup or {}
        self.bg_prob = bg_prob

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.data_root / row["rel_path"]

        use_seg = self.bg_random and (random.random() < self.bg_prob)
        seg_path = None
        if use_seg:
            seg_path = self.seg_lookup.get((img_path.parent.name, img_path.stem.lower()))

        if seg_path is not None:
            with Image.open(seg_path) as seg_img:
                arr = np.array(seg_img.convert("RGB"))
            # In PlantVillage segmented images, removed background pixels are near-black
            bg_mask = arr.max(axis=2) < 12
            if bg_mask.any():
                bg = make_random_background(arr.shape[0], arr.shape[1])
                arr[bg_mask] = bg[bg_mask]
            img = Image.fromarray(arr)
            x = self.transform(img)
        else:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                x = self.transform(img)

        return x, int(row["class_id"]), row["rel_path"]


def get_transforms(mode: str):
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    if mode == "baseline":
        train_tf = eval_tf
    elif mode in ("augmented", "bg_random", "convnext_aug"):
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return train_tf, eval_tf


@torch.no_grad()
def evaluate(model, loader, device, id_to_label):
    model.eval()
    all_true, all_pred, all_conf, all_paths = [], [], [], []
    for x, y, paths in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        conf, preds = probs.max(dim=1)
        all_true.extend(y.tolist())
        all_pred.extend(preds.cpu().tolist())
        all_conf.extend(conf.cpu().tolist())
        all_paths.extend(paths)

    acc = accuracy_score(all_true, all_pred)
    macro_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
    labels = list(range(len(id_to_label)))
    target_names = [id_to_label[i] for i in labels]
    report = classification_report(
        all_true,
        all_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    preds_df = pd.DataFrame({
        "rel_path": all_paths,
        "true_id": all_true,
        "pred_id": all_pred,
        "true_label": [id_to_label[i] for i in all_true],
        "pred_label": [id_to_label[i] for i in all_pred],
        "confidence": all_conf,
    })
    return acc, macro_f1, report, preds_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "augmented", "bg_random", "convnext_aug"], required=True)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/dataset_manifest.csv"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running mode={args.mode} on device={device}", flush=True)

    df = pd.read_csv(args.manifest)
    id_to_label = (
        df[["class_id", "canonical_label"]]
        .drop_duplicates()
        .set_index("class_id")["canonical_label"]
        .to_dict()
    )
    num_classes = len(id_to_label)

    seg_lookup = build_segmented_lookup(args.data_root) if args.mode == "bg_random" else {}
    if args.mode == "bg_random":
        print(f"Indexed {len(seg_lookup)} segmented PlantVillage images", flush=True)

    train_tf, eval_tf = get_transforms(args.mode)
    train_ds = LeafDataset(
        df[df["split"] == "pv_train"],
        args.data_root,
        train_tf,
        bg_random=(args.mode == "bg_random"),
        seg_lookup=seg_lookup,
    )
    val_ds = LeafDataset(df[df["split"] == "pv_val"], args.data_root, eval_tf)
    pv_test_ds = LeafDataset(df[df["split"] == "pv_test"], args.data_root, eval_tf)
    pd_test_ds = LeafDataset(df[df["split"] == "plantdoc_test"], args.data_root, eval_tf)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )
    pv_test_loader = DataLoader(
        pv_test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )
    pd_test_loader = DataLoader(
        pd_test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    if args.mode == "convnext_aug":
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    else:
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1 if args.mode == "bg_random" else 0.0)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.checkpoint_dir / f"resnet18_{args.mode}_best.pt"

    best_val_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        val_acc, val_f1, _, _ = evaluate(model, val_loader, device, id_to_label)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
        })
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}",
            flush=True,
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    pv_acc, pv_f1, pv_report, pv_preds = evaluate(model, pv_test_loader, device, id_to_label)
    pd_acc, pd_f1, pd_report, pd_preds = evaluate(model, pd_test_loader, device, id_to_label)

    print("\n=== FINAL TEST RESULTS ===", flush=True)
    print(f"[{args.mode}] PlantVillage Test -> acc={pv_acc:.4f}, macro_f1={pv_f1:.4f}")
    print(f"[{args.mode}] PlantDoc Test     -> acc={pd_acc:.4f}, macro_f1={pd_f1:.4f}")
    print(f"[{args.mode}] Domain Gap        -> acc_drop={pv_acc - pd_acc:.4f}, f1_drop={pv_f1 - pd_f1:.4f}")

    pv_preds.to_csv(args.results_dir / f"{args.mode}_pv_test_preds.csv", index=False)
    pd_preds.to_csv(args.results_dir / f"{args.mode}_plantdoc_test_preds.csv", index=False)

    summary = {
        "mode": args.mode,
        "best_val_macro_f1": best_val_f1,
        "plantvillage_test": {"accuracy": pv_acc, "macro_f1": pv_f1, "report": pv_report},
        "plantdoc_test": {"accuracy": pd_acc, "macro_f1": pd_f1, "report": pd_report},
        "history": history,
    }
    with open(args.results_dir / f"{args.mode}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
