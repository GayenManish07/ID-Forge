from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


def _default_data_dir() -> str:
    return os.environ.get("ID_FORGE_DATA_DIR", ".")


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
@dataclass
class Config:
    experiment_name: str = "vit_deepsets_domain_adaptation"
    data_dir: str = field(default_factory=_default_data_dir)
    csv_file: str = "train.csv"
    checkpoint_dir: str = "checkpoints"
    plot_path: str = os.path.join("assets", "target_domain_embeddings.png")

    # Domain Setup (Train on Source, Evaluate on Target)
    train_domains: List[str] = field(default_factory=lambda: ["guinea", "benin", "mozambique"])
    test_domains: List[str] = field(default_factory=lambda: ["egypt", "mauritius"])

    # Model Hyperparameters
    image_size: int = 224
    backbone: str = "vit_base_patch16_224"
    freeze_backbone: bool = True
    pool_type: str = "sum"  # 'sum', 'mean', or 'max'
    hidden_dim: int = 512
    embed_dim: int = 256

    # Training Hyperparameters
    batch_size: int = 32
    num_workers: int = 4
    epochs: int = 30
    learning_rate: float = 1.0e-4
    weight_decay: float = 1.0e-4
    patience: int = 5
    lambda_template: float = 1.0  # Weight for adversarial GRL loss
    mixed_precision: bool = True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def num_templates(self) -> int:
        return len(self.train_domains)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Train ViT + Deep Sets + Adversarial GRL for cross-domain ID document forgery detection."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=_default_data_dir(),
        help="Root directory containing train.csv and image folders (default: $ID_FORGE_DATA_DIR or '.').",
    )
    parser.add_argument(
        "--csv-file",
        type=str,
        default="train.csv",
        help="Training metadata CSV filename relative to --data-dir (default: train.csv).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory to save model checkpoints (default: checkpoints).",
    )
    parser.add_argument(
        "--plot-path",
        type=str,
        default=os.path.join("assets", "target_domain_embeddings.png"),
        help="Output path for the target-domain UMAP/t-SNE embedding plot.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="vit_deepsets_domain_adaptation",
        help="Experiment name used for checkpoint naming.",
    )
    parser.add_argument(
        "--train-domains",
        nargs="+",
        default=["guinea", "benin", "mozambique"],
        help="Source country domains used for training.",
    )
    parser.add_argument(
        "--test-domains",
        nargs="+",
        default=["egypt", "mauritius"],
        help="Unseen target country domains used for validation.",
    )
    parser.add_argument("--backbone", type=str, default="vit_base_patch16_224", help="timm ViT backbone name.")
    parser.add_argument(
        "--pool-type",
        type=str,
        choices=["sum", "mean", "max"],
        default="sum",
        help="Permutation-invariant Deep Sets pooling operation.",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Input image resolution.")
    parser.add_argument("--hidden-dim", type=int, default=512, help="Deep Sets hidden dimension.")
    parser.add_argument("--embed-dim", type=int, default=256, help="Document embedding dimension.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--epochs", type=int, default=30, help="Maximum training epochs.")
    parser.add_argument("--lr", type=float, default=1.0e-4, help="AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1.0e-4, help="AdamW weight decay.")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience on target AUC.")
    parser.add_argument("--lambda-template", type=float, default=1.0, help="Adversarial GRL loss weight.")
    parser.add_argument(
        "--unfreeze-backbone",
        action="store_true",
        help="Fine-tune the ViT backbone instead of keeping it frozen.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision.",
    )

    args = parser.parse_args()
    return Config(
        experiment_name=args.experiment_name,
        data_dir=args.data_dir,
        csv_file=args.csv_file,
        checkpoint_dir=args.checkpoint_dir,
        plot_path=args.plot_path,
        train_domains=args.train_domains,
        test_domains=args.test_domains,
        image_size=args.image_size,
        backbone=args.backbone,
        freeze_backbone=not args.unfreeze_backbone,
        pool_type=args.pool_type,
        hidden_dim=args.hidden_dim,
        embed_dim=args.embed_dim,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        lambda_template=args.lambda_template,
        mixed_precision=not args.no_amp,
    )


if __name__ == "__main__" and any(flag in sys.argv[1:] for flag in ("-h", "--help")):
    parse_args()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import timm
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("Warning: umap-learn not found. Defaulting to t-SNE for visualization.")


# ==============================================================================
# 2. DATASET
# ==============================================================================
class CrossDomainIDDataset(Dataset):
    """
    Dataset for Cross-Domain Forgery Detection.
    Assigns a template_id based on the domain/country.
    """
    def __init__(self, data_dir: str, csv_file: str, domains: List[str],
                 is_train: bool = True, image_size: int = 224, domain_to_id: dict = None):
        self.data_dir = data_dir
        self.domains = [d.lower() for d in domains]
        self.is_train = is_train

        # Load and filter dataframe by specified domains
        df = pd.read_csv(os.path.join(data_dir, csv_file)).dropna(subset=['label'])

        # Assuming the 'type' column format is 'COUNTRY/DOCUMENT_TYPE' (e.g., 'EGYPT/DL')
        df['domain'] = df['type'].apply(lambda x: str(x).split('/')[0].lower())
        self.df = df[df['domain'].isin(self.domains)].reset_index(drop=True)

        # Map domain strings to integer template IDs.
        # For target datasets, we map to 0 as dummy labels, since they aren't used for GRL updates.
        if domain_to_id is not None:
            self.domain_to_id = domain_to_id
        else:
            self.domain_to_id = {domain: idx for idx, domain in enumerate(self.domains)}

        self.transform = T.Compose([
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float, int]:
        row = self.df.iloc[idx]
        img_path = os.path.normpath(os.path.join(self.data_dir, str(row['image_path'])))

        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except Exception:
            # Fallback for corrupted images to prevent dataloader crashes
            image = torch.zeros((3, 224, 224))

        label = float(row['label'])
        template_id = self.domain_to_id.get(row['domain'], 0)

        return image, label, template_id


# ==============================================================================
# 3. MODEL ARCHITECTURE
# ==============================================================================
class GradientReversal(torch.autograd.Function):
    """
    Gradient Reversal Layer (GRL).
    Passes features forward identically, but flips the sign of gradients during backprop.
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        output = grad_output.neg() * ctx.alpha
        return output, None


class ViTDeepSets(nn.Module):
    """
    Deep Sets formulation over ViT patch embeddings for Template-Invariant Document Forgery Detection.
    Formula: z = ρ( Σ φ(x_i) )
    """
    def __init__(self, model_name: str = 'vit_base_patch16_224', pool_type: str = 'sum',
                 num_templates: int = 3, freeze_backbone: bool = True,
                 hidden_dim: int = 512, embed_dim: int = 256):
        super().__init__()

        # 1. ViT Backbone
        self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.patch_dim = self.backbone.embed_dim

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 2. Deep Sets: φ (Local Patch Processing)
        self.phi = nn.Sequential(
            nn.Linear(self.patch_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 3. Deep Sets: Aggregation Mechanism
        self.pool_type = pool_type.lower()

        # 4. Deep Sets: ρ (Global Document Processing)
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embed_dim)
        )

        # 5. Task Heads
        self.forgery_head = nn.Linear(embed_dim, 1)  # Binary classification
        self.template_head = nn.Linear(embed_dim, num_templates)  # Adversarial classification

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # --- Feature Extraction ---
        features = self.backbone.forward_features(x)
        # Drop the CLS token (index 0) to get purely spatial patches
        patches = features[:, 1:, :]  # Shape: [B, 196, 768]

        # --- Deep Sets: Apply φ ---
        phi_out = self.phi(patches)  # Shape: [B, 196, hidden_dim]

        # --- Deep Sets: Aggregation ---
        if self.pool_type == 'sum':
            pooled = phi_out.sum(dim=1)
        elif self.pool_type == 'mean':
            pooled = phi_out.mean(dim=1)
        elif self.pool_type == 'max':
            pooled = phi_out.max(dim=1)[0]
        else:
            raise ValueError(f"Unknown pool type: {self.pool_type}")

        # --- Deep Sets: Apply ρ ---
        doc_embed = self.rho(pooled)  # Shape: [B, embed_dim]

        # --- Classification Heads ---
        forgery_logits = self.forgery_head(doc_embed)

        reversed_embed = GradientReversal.apply(doc_embed, alpha)
        template_logits = self.template_head(reversed_embed)

        return forgery_logits, template_logits, doc_embed


# ==============================================================================
# 4. LOSS & EVALUATION
# ==============================================================================
class AdversarialDeepSetsLoss(nn.Module):
    def __init__(self, lambda_template: float = 1.0):
        super().__init__()
        self.lambda_template = lambda_template
        self.forgery_criterion = nn.BCEWithLogitsLoss()
        self.template_criterion = nn.CrossEntropyLoss()

    def forward(self, forgery_logits: torch.Tensor, template_logits: torch.Tensor,
                forgery_labels: torch.Tensor, template_labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        forgery_logits = forgery_logits.view(-1)
        loss_forgery = self.forgery_criterion(forgery_logits, forgery_labels)
        loss_template = self.template_criterion(template_logits, template_labels)
        total_loss = loss_forgery + (self.lambda_template * loss_template)

        return total_loss, loss_forgery, loss_template


def compute_metrics(y_true: np.ndarray, y_pred_probs: np.ndarray) -> Dict[str, float]:
    y_pred_binary = (y_pred_probs >= 0.5).astype(int)
    try:
        auc = roc_auc_score(y_true, y_pred_probs)
    except ValueError:
        auc = 0.5  # Failsafe for batches with only 1 class

    acc = accuracy_score(y_true, y_pred_binary)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred_binary, average='binary', zero_division=0)

    return {'auc': auc, 'accuracy': acc, 'precision': precision, 'recall': recall, 'f1': f1}


@torch.no_grad()
def evaluate_model(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss, total_f_loss, total_t_loss = 0.0, 0.0, 0.0
    all_f_probs, all_f_labels = [], []

    for images, f_labels, t_labels in dataloader:
        images = images.to(device)
        f_labels = f_labels.float().to(device)
        t_labels = t_labels.long().to(device)

        f_logits, t_logits, _ = model(images)
        loss, f_loss, t_loss = criterion(f_logits, t_logits, f_labels, t_labels)

        total_loss += loss.item()
        total_f_loss += f_loss.item()
        total_t_loss += t_loss.item()

        probs = torch.sigmoid(f_logits).squeeze().cpu().numpy()
        if probs.ndim == 0:
            probs = np.expand_dims(probs, 0)

        all_f_probs.extend(probs)
        all_f_labels.extend(f_labels.cpu().numpy())

    metrics = compute_metrics(np.array(all_f_labels), np.array(all_f_probs))
    metrics['loss'] = total_loss / len(dataloader)
    metrics['forgery_loss'] = total_f_loss / len(dataloader)
    metrics['template_loss'] = total_t_loss / len(dataloader)
    return metrics


# ==============================================================================
# 5. VISUALIZATION
# ==============================================================================
def plot_embeddings(embeddings: np.ndarray, forgery_labels: np.ndarray, template_labels: np.ndarray,
                    method: str = 'umap', save_path: str = 'embeddings_plot.png'):
    print(f"Reducing embeddings using {method.upper()}...")

    if method.lower() == 'umap' and HAS_UMAP:
        reducer = umap.UMAP(n_components=2, random_state=42)
    else:
        if method.lower() == 'umap':
            print("UMAP not found, falling back to t-SNE.")
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)

    reduced_embeds = reducer.fit_transform(embeddings)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"Document Embeddings ({method.upper()})", fontsize=16, fontweight='bold')

    # 1. Colored by Forgery Label
    scatter1 = axes[0].scatter(reduced_embeds[:, 0], reduced_embeds[:, 1],
                               c=forgery_labels, cmap='coolwarm', alpha=0.7, edgecolors='w', s=50)
    axes[0].set_title("Colored by Authenticity\n(0 = Genuine, 1 = Forged)")
    fig.colorbar(scatter1, ax=axes[0])

    # 2. Colored by Template ID (Country)
    scatter2 = axes[1].scatter(reduced_embeds[:, 0], reduced_embeds[:, 1],
                               c=template_labels, cmap='viridis', alpha=0.7, edgecolors='w', s=50)
    axes[1].set_title("Colored by Document Template (Domain)")
    fig.colorbar(scatter2, ax=axes[1], ticks=np.unique(template_labels))

    plt.tight_layout()
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"Saved visualization to {save_path}")


# ==============================================================================
# 6. TRAINING PIPELINE
# ==============================================================================
def train_pipeline(config: Config):
    print(f"Training on {config.device}")
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(config.checkpoint_dir, f"best_model_{config.experiment_name}.pth")

    # --- Data Loading ---
    train_dataset = CrossDomainIDDataset(config.data_dir, config.csv_file, config.train_domains,
                                         is_train=True, image_size=config.image_size)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)

    # We assign dummy IDs for target domains since we don't use them for adversarial updates
    dummy_mapping = {domain: 0 for domain in config.test_domains}
    val_dataset = CrossDomainIDDataset(config.data_dir, config.csv_file, config.test_domains,
                                       is_train=False, image_size=config.image_size, domain_to_id=dummy_mapping)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    print(f"Source Domains: {config.train_domains} ({len(train_dataset)} samples)")
    print(f"Target Domains (Validation): {config.test_domains} ({len(val_dataset)} samples)")

    # --- Model & Loss ---
    model = ViTDeepSets(
        model_name=config.backbone,
        pool_type=config.pool_type,
        num_templates=config.num_templates,
        freeze_backbone=config.freeze_backbone,
        hidden_dim=config.hidden_dim,
        embed_dim=config.embed_dim
    ).to(config.device)

    criterion = AdversarialDeepSetsLoss(lambda_template=config.lambda_template)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    scaler = torch.amp.GradScaler('cuda') if config.mixed_precision and config.device.type == 'cuda' else None

    # --- Training Loop ---
    best_auc = 0.0
    patience_counter = 0

    for epoch in range(config.epochs):
        model.train()
        train_loss, train_f_loss, train_t_loss = 0.0, 0.0, 0.0

        # Dynamic alpha for GRL: Scales 0 -> 1 over the course of training to ease in the adversarial penalty
        p = float(epoch) / config.epochs
        alpha = 2. / (1. + np.exp(-10 * p)) - 1

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs}")
        for images, f_labels, t_labels in loop:
            images = images.to(config.device)
            f_labels = f_labels.float().to(config.device)
            t_labels = t_labels.long().to(config.device)

            optimizer.zero_grad()

            with torch.amp.autocast(config.device.type, enabled=config.mixed_precision):
                f_logits, t_logits, _ = model(images, alpha=alpha)
                loss, f_loss, t_loss = criterion(f_logits, t_logits, f_labels, t_labels)

            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            train_loss += loss.item()
            train_f_loss += f_loss.item()
            train_t_loss += t_loss.item()

            loop.set_postfix(Loss=loss.item(), F_Loss=f_loss.item(), T_Loss=t_loss.item())

        # --- Validation ---
        val_metrics = evaluate_model(model, val_loader, criterion, config.device)
        scheduler.step(val_metrics['auc'])

        print(f"\n[Epoch {epoch+1} Val on Targets] AUC: {val_metrics['auc']:.4f} | F1: {val_metrics['f1']:.4f} | "
              f"Acc: {val_metrics['accuracy']:.4f} | Val Loss: {val_metrics['loss']:.4f}")

        # --- Early Stopping & Checkpointing ---
        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            print("--> Saved new best target-domain model!")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

    # --- Final Feature Visualization ---
    print("\nTraining complete. Loading best model for visualization extraction...")
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model.eval()

    all_embeddings, all_f_labels, all_t_labels = [], [], []
    with torch.no_grad():
        for images, f_labels, t_labels in tqdm(val_loader, desc="Extracting Validation Embeddings"):
            _, _, embeds = model(images.to(config.device))
            all_embeddings.append(embeds.cpu().numpy())
            all_f_labels.append(f_labels.numpy())
            all_t_labels.append(t_labels.numpy())

    plot_embeddings(
        np.vstack(all_embeddings),
        np.concatenate(all_f_labels),
        np.concatenate(all_t_labels),
        method='umap',
        save_path=config.plot_path
    )


if __name__ == '__main__':
    cfg = parse_args()
    train_pipeline(cfg)
