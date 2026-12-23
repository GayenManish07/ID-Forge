from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import Optional


def _default_data_dir() -> str:
    return os.environ.get("ID_FORGE_DATA_DIR", ".")


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
@dataclass
class InferConfig:
    data_dir: str = field(default_factory=_default_data_dir)
    test_dir: Optional[str] = None
    weights_path: str = os.path.join("checkpoints", "best_model_vit_deepsets_domain_adaptation.pth")
    sample_sub_path: str = "sample_submission.csv"
    output_path: str = "deep_sets_submission.csv"

    # Must match training configuration
    image_size: int = 224
    backbone: str = "vit_base_patch16_224"
    pool_type: str = "sum"
    num_templates: int = 3  # Must match the 3 source domains (Guinea, Benin, Mozambique)
    hidden_dim: int = 512
    embed_dim: int = 256

    batch_size: int = 32
    num_workers: int = 0

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args() -> InferConfig:
    parser = argparse.ArgumentParser(
        description="Run ViT + Deep Sets inference on FREUID test images and generate a Kaggle submission CSV."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=_default_data_dir(),
        help="Root directory containing test/ and sample_submission.csv (default: $ID_FORGE_DATA_DIR or '.').",
    )
    parser.add_argument(
        "--test-dir",
        type=str,
        default=None,
        help="Optional explicit path to test images directory (defaults to <data-dir>/test).",
    )
    parser.add_argument(
        "--weights-path",
        type=str,
        default=os.path.join("checkpoints", "best_model_vit_deepsets_domain_adaptation.pth"),
        help="Path to trained ViTDeepSets checkpoint (.pth).",
    )
    parser.add_argument(
        "--sample-sub-path",
        type=str,
        default="sample_submission.csv",
        help="Sample submission CSV filename relative to --data-dir (or absolute path).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="deep_sets_submission.csv",
        help="Destination path for the formatted submission CSV.",
    )
    parser.add_argument("--backbone", type=str, default="vit_base_patch16_224", help="timm ViT backbone name.")
    parser.add_argument(
        "--pool-type",
        type=str,
        choices=["sum", "mean", "max"],
        default="sum",
        help="Deep Sets pooling mode matching training.",
    )
    parser.add_argument("--num-templates", type=int, default=3, help="Number of source training templates.")
    parser.add_argument("--image-size", type=int, default=224, help="Input image resolution.")
    parser.add_argument("--hidden-dim", type=int, default=512, help="Deep Sets hidden dimension.")
    parser.add_argument("--embed-dim", type=int, default=256, help="Document embedding dimension.")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes (0 is recommended on Windows).",
    )

    args = parser.parse_args()
    return InferConfig(
        data_dir=args.data_dir,
        test_dir=args.test_dir,
        weights_path=args.weights_path,
        sample_sub_path=args.sample_sub_path,
        output_path=args.output,
        image_size=args.image_size,
        backbone=args.backbone,
        pool_type=args.pool_type,
        num_templates=args.num_templates,
        hidden_dim=args.hidden_dim,
        embed_dim=args.embed_dim,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__" and any(flag in sys.argv[1:] for flag in ("-h", "--help")):
    parse_args()

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ==============================================================================
# 2. MODEL ARCHITECTURE (Copied for standalone execution)
# ==============================================================================
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.neg() * ctx.alpha, None


class ViTDeepSets(nn.Module):
    def __init__(self, model_name: str, pool_type: str, num_templates: int,
                 hidden_dim: int, embed_dim: int):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        self.patch_dim = self.backbone.embed_dim

        self.phi = nn.Sequential(
            nn.Linear(self.patch_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.pool_type = pool_type.lower()

        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embed_dim)
        )
        self.forgery_head = nn.Linear(embed_dim, 1)
        self.template_head = nn.Linear(embed_dim, num_templates)

    def forward(self, x: torch.Tensor, alpha: float = 1.0):
        features = self.backbone.forward_features(x)
        patches = features[:, 1:, :]

        phi_out = self.phi(patches)

        if self.pool_type == 'sum':
            pooled = phi_out.sum(dim=1)
        elif self.pool_type == 'mean':
            pooled = phi_out.mean(dim=1)
        elif self.pool_type == 'max':
            pooled = phi_out.max(dim=1)[0]
        else:
            raise ValueError(f"Unknown pool type: {self.pool_type}")

        doc_embed = self.rho(pooled)
        forgery_logits = self.forgery_head(doc_embed)

        # We don't actually need template logits during inference, but we keep the structure intact
        reversed_embed = GradientReversal.apply(doc_embed, alpha)
        template_logits = self.template_head(reversed_embed)

        return forgery_logits, template_logits, doc_embed


# ==============================================================================
# 3. TEST DATASET
# ==============================================================================
class DeepSetsTestDataset(Dataset):
    def __init__(self, test_dir: str, image_size: int = 224):
        self.test_dir = test_dir

        # Discover images
        supported_exts = ('.jpeg', '.jpg', '.png', '.JPEG', '.JPG', '.PNG')
        self.filenames = [f for f in os.listdir(test_dir) if f.endswith(supported_exts)]

        self.transform = T.Compose([
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int):
        filename = self.filenames[idx]
        img_path = os.path.join(self.test_dir, filename)
        img_id = os.path.splitext(filename)[0]

        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except Exception:
            # Fallback for corrupted images
            image = torch.zeros((3, 224, 224))

        return image, img_id


# ==============================================================================
# 4. INFERENCE SCRIPT
# ==============================================================================
def run_inference(cfg: InferConfig):
    print(f"Initializing Deep Sets Inference on {cfg.device}...")

    # 1. Check Paths
    test_dir = cfg.test_dir if cfg.test_dir is not None else os.path.join(cfg.data_dir, 'test')
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Test directory not found at {test_dir}")
    if not os.path.exists(cfg.weights_path):
        raise FileNotFoundError(f"Weights not found at {cfg.weights_path}. Did you run training?")

    # 2. Load Model
    model = ViTDeepSets(
        model_name=cfg.backbone,
        pool_type=cfg.pool_type,
        num_templates=cfg.num_templates,
        hidden_dim=cfg.hidden_dim,
        embed_dim=cfg.embed_dim
    )

    print(f"Loading weights from {cfg.weights_path}...")
    model.load_state_dict(torch.load(cfg.weights_path, map_location=cfg.device, weights_only=True))
    model.to(cfg.device)
    model.eval()

    # 3. Dataloader
    # num_workers=0 is recommended on Windows to avoid freezing during quick inference loops
    dataset = DeepSetsTestDataset(test_dir, image_size=cfg.image_size)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    print(f"Found {len(dataset)} valid test images.")

    # 4. Predict
    img_ids, probabilities = [], []

    with torch.no_grad():
        for images, batch_ids in tqdm(loader, desc="Generating Predictions"):
            images = images.to(cfg.device)

            # Use AMP for faster inference
            with torch.amp.autocast(cfg.device.type):
                f_logits, _, _ = model(images)
                probs = torch.sigmoid(f_logits).squeeze(-1)

            # Handle batch_size=1 edge case
            if probs.ndim == 0:
                probs = probs.unsqueeze(0)

            probabilities.extend(probs.cpu().numpy())
            img_ids.extend(batch_ids)

    # 5. Format Submission
    print("\nFormatting final submission...")
    pred_df = pd.DataFrame({'id': img_ids, 'label': probabilities})
    pred_df['id'] = pred_df['id'].astype(str)

    # Load template
    sample_sub_full_path = (
        cfg.sample_sub_path
        if os.path.isabs(cfg.sample_sub_path)
        else os.path.join(cfg.data_dir, cfg.sample_sub_path)
    )
    try:
        sub_df = pd.read_csv(sample_sub_full_path)
    except FileNotFoundError:
        # Fallback to test.csv if sample_submission is missing
        sub_df = pd.read_csv(os.path.join(cfg.data_dir, 'test.csv'))

    sub_df['id'] = sub_df['id'].astype(str)
    if 'label' in sub_df.columns:
        sub_df = sub_df.drop(columns=['label'])

    # Merge and identify missing instances
    final_sub = pd.merge(sub_df, pred_df, on='id', how='left')
    missing_mask = final_sub['label'].isna()
    num_missing = missing_mask.sum()

    print(f"Padding {num_missing} missing/extra test instances with exactly 0.000000...")

    # Safely convert to float64 to prevent Pandas precision errors and fill with 0.0
    final_sub['label'] = final_sub['label'].astype('float64')
    final_sub.loc[missing_mask, 'label'] = 0.0

    # 6. Save with strict formatting (No scientific notation)
    out_dir = os.path.dirname(cfg.output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    final_sub.to_csv(cfg.output_path, index=False, float_format='%.6f')

    print(f"Success! Submission saved to '{cfg.output_path}'.")
    print(final_sub.head())


if __name__ == '__main__':
    cfg = parse_args()
    run_inference(cfg)
