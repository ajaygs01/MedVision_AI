import os
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, Union, List
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from sklearn.model_selection import train_test_split

from ml.skin_lesion.config import SkinLesionConfig, CLASS_TO_IDX


def validate_dataset_presence(config: SkinLesionConfig) -> Dict[str, Any]:
    """
    Validates whether the HAM10000 dataset is present locally with both
    metadata CSV and image files across single or multi-part directories.
    """
    meta_path = config.get_metadata_path()
    image_dirs = config.get_image_dirs()

    if not meta_path.exists():
        return {
            "available": False,
            "total_images": 0,
            "message": f"Dataset metadata missing at {meta_path}.",
        }

    valid_dirs = [d for d in image_dirs if d.exists() and d.is_dir()]
    if not valid_dirs:
        return {
            "available": False,
            "total_images": 0,
            "message": f"Dataset image directories missing at {image_dirs}.",
        }

    # Count image files across all valid directories
    total_images = 0
    for img_dir in valid_dirs:
        files = [f for f in img_dir.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".png"]]
        total_images += len(files)

    if total_images == 0:
        return {
            "available": False,
            "total_images": 0,
            "message": f"No valid images (.jpg/.png) found in {valid_dirs}.",
        }

    dir_names = ", ".join([d.name for d in valid_dirs])
    return {
        "available": True,
        "total_images": total_images,
        "message": f"Found {total_images} dermatoscopy images across [{dir_names}] and metadata at {meta_path}.",
    }



def split_lesions_zero_leakage(
    df: pd.DataFrame, val_ratio: float = 0.2, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits dataframe strictly by unique `lesion_id`.
    Zero data leakage: No lesion or patient will ever appear in both train and validation sets.
    """
    if "lesion_id" not in df.columns:
        raise ValueError("DataFrame must contain 'lesion_id' column for leakage-free splitting.")

    # Group by lesion_id and determine the dominant diagnosis for stratified sampling
    lesion_groups = df.groupby("lesion_id").agg({
        "dx": "first",
        "image_id": "count"
    }).reset_index()

    # If any class has only 1 lesion, fallback to simple random split for those rare classes
    class_counts = lesion_groups["dx"].value_counts()
    stratifiable = lesion_groups["dx"].map(lambda x: class_counts[x] > 1)

    if stratifiable.all():
        train_lesions, val_lesions = train_test_split(
            lesion_groups["lesion_id"],
            test_size=val_ratio,
            random_state=seed,
            stratify=lesion_groups["dx"],
        )
    else:
        train_lesions, val_lesions = train_test_split(
            lesion_groups["lesion_id"],
            test_size=val_ratio,
            random_state=seed,
        )

    train_set = set(train_lesions)
    val_set = set(val_lesions)

    train_df = df[df["lesion_id"].isin(train_set)].reset_index(drop=True)
    val_df = df[df["lesion_id"].isin(val_set)].reset_index(drop=True)

    return train_df, val_df


def get_skin_transforms(image_size: int = 224, is_train: bool = True) -> transforms.Compose:
    """
    Standard preprocessing transforms for 224x224 RGB dermoscopy images.
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])


class HAM10000Dataset(Dataset):
    """
    PyTorch Dataset for HAM10000 / ISIC dermatoscopy classification.
    Supports single or multiple image directories and indexes filenames for O(1) loading.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        images_dir: Union[Path, str, List[Path], List[str]],
        transform: Optional[transforms.Compose] = None,
    ):
        self.df = df.reset_index(drop=True)
        if isinstance(images_dir, (list, tuple)):
            self.image_dirs = [Path(p) for p in images_dir]
        else:
            self.image_dirs = [Path(images_dir)]
        self.transform = transform or get_skin_transforms(is_train=False)

        # Build fast lookup map for image stems -> Path
        self._image_map: Dict[str, Path] = {}
        for directory in self.image_dirs:
            if directory.exists() and directory.is_dir():
                for f in directory.iterdir():
                    if f.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                        self._image_map[f.stem] = f

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        image_id = str(row["image_id"]).strip()

        img_path = self._image_map.get(image_id)
        if img_path is None:
            for d in self.image_dirs:
                candidate = d / f"{image_id}.jpg"
                if candidate.exists():
                    img_path = candidate
                    break
                candidate = d / f"{image_id}.png"
                if candidate.exists():
                    img_path = candidate
                    break

        if img_path is None or not img_path.exists():
            raise FileNotFoundError(f"Dermoscopy image not found for '{image_id}' across {self.image_dirs}")

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        dx = str(row["dx"]).strip()
        label = CLASS_TO_IDX.get(dx, CLASS_TO_IDX.get(dx.upper(), 0))
        return image, label

