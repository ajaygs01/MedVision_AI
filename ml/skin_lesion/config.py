import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict

HAM10000_CLASSES: List[str] = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

CLASS_NAMES: Dict[str, str] = {
    "MEL": "Melanoma (Malignant)",
    "NV": "Melanocytic Nevus (Benign Mole)",
    "BCC": "Basal Cell Carcinoma (Malignant)",
    "AKIEC": "Actinic Keratosis / Intraepithelial Carcinoma (Pre-cancerous)",
    "BKL": "Benign Keratosis (Solar Lentigo / Seborrheic)",
    "DF": "Dermatofibroma (Benign)",
    "VASC": "Vascular Lesion (Angioma / Hemangioma)",
}

CLASS_TO_IDX: Dict[str, int] = {
    **{cls: idx for idx, cls in enumerate(HAM10000_CLASSES)},
    **{cls.lower(): idx for idx, cls in enumerate(HAM10000_CLASSES)},
}
IDX_TO_CLASS: List[str] = HAM10000_CLASSES


def _default_dataset_dir() -> Path:
    env_dir = os.getenv("HAM10000_DATASET_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)
    # Check default download folder
    user_home = Path.home()
    download_candidate = user_home / "Downloads" / "archive (1)"
    if download_candidate.exists():
        return download_candidate
    download_candidate_alt = user_home / "Downloads" / "archive"
    if download_candidate_alt.exists():
        return download_candidate_alt
    return Path(__file__).resolve().parents[2] / "datasets" / "ham10000"


@dataclass
class SkinLesionConfig:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    dataset_dir: Path = field(default_factory=_default_dataset_dir)
    artifacts_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2] / "backend" / "model_artifacts" / "skin_lesion")
    
    # Image & Training Hyperparameters (optimized for CPU execution and <=2GB free RAM)
    image_size: int = 224
    batch_size: int = 2
    num_workers: int = 0
    lr: float = 1e-4
    epochs: int = 5
    num_classes: int = 7
    device: str = "cpu"

    # Preprocessing constants (ImageNet standard)
    mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])

    def get_image_dirs(self) -> List[Path]:
        """
        Returns all candidate image directories (handling both part_1/part_2 splits and merged images/ folder).
        """
        dirs = []
        for candidate in ["HAM10000_images_part_1", "HAM10000_images_part_2", "images"]:
            p = self.dataset_dir / candidate
            if p.exists() and p.is_dir():
                dirs.append(p)
        if not dirs:
            dirs.append(self.dataset_dir / "images")
        return dirs

    def get_images_dir(self) -> Path:
        dirs = self.get_image_dirs()
        return dirs[0]

    def get_metadata_path(self) -> Path:
        direct = self.dataset_dir / "HAM10000_metadata.csv"
        if direct.exists():
            return direct
        for p in self.dataset_dir.rglob("HAM10000_metadata.csv"):
            if p.is_file():
                return p
        return direct

    def get_checkpoint_path(self) -> Path:
        return self.artifacts_dir / "efficientnet_best.pth"

    def get_metrics_path(self) -> Path:
        return self.artifacts_dir / "metrics.json"

