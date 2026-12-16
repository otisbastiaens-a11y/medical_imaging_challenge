import io
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedGroupKFold
from torchvision import transforms
import h5py
from PIL import Image

def read_metadata(path, training=True):
    """Read metadata and return a pandas DataFrame.

    Required columns:
        Training: isic_id, patient_id, target
        Test: isic_id
    """
    # TODO: Read the CSV file.
    df = pd.read_csv(path)

    # TODO: Check required columns and missing identifiers.
    if training:
        required_cols = ["isic_id", "patient_id", "target"]
    else:
        required_cols = ["isic_id"]
    missing_cols = []
    for col in required_cols:
        if col not in df.columns:
            missing_cols.append(col)
    if missing_cols:
        raise ValueError("Missing required columns")

    if training:
        id_cols = ["isic_id", "patient_id"]
    else:
        id_cols = ["isic_id"]
    for col in id_cols:
        if df[col].isna().sum() > 0:
            raise ValueError("Missing identifiers")

    # TODO: Check that training targets contain only 0 and 1.
    if training:
        if df["target"].isin([0,1]).sum() != len(df):
            raise ValueError("Training targets don't contain only 0 and 1")

    return df


def split_metadata(metadata, seed=42):
    """Return training and validation DataFrames.

    Requirements:
        - No patient appears in both splits.
        - Both splits contain both target classes.
        - Every input row belongs to exactly one split.
        - The split is reproducible.
    """
    # TODO: Split the data using patient_id as the grouping variable.
    # Hint: Consider sklearn.model_selection.StratifiedGroupKFold.
    model = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(model.split(metadata, metadata["target"], metadata["patient_id"]))
    train_idx, val_idx = splits[0]

    train_df = metadata.iloc[train_idx].reset_index(drop=True)
    val_df = metadata.iloc[val_idx].reset_index(drop=True)

    # TODO: Check patient overlap and class distributions.
    patient_overlap = set(train_df["patient_id"]).intersection(set(val_df["patient_id"]))
    if patient_overlap:
        raise ValueError("Train and validation data must not have a patient overlap")
    if (train_df["target"]==0).sum()==0 or (train_df["target"]==1).sum()==0:
        raise ValueError("Train split must contain both 0 and 1")
    if (val_df["target"]==0).sum()==0 or (val_df["target"]==1).sum()==0:
        raise ValueError("Validation split must contain both 0 and 1")

    if len(train_df) + len(val_df) != len(metadata):
        raise ValueError("Every input row must belong to exactly one split")

    return train_df, val_df


def build_transforms(image_size=224, training=True):
    """Return a transform mapping an RGB PIL image to a tensor [3, H, W]."""
    # TODO: Resize the image.
    # TODO: Apply augmentation only during training.
    # TODO: Convert to a tensor and normalize.
    if training:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


class ISICDataset(Dataset):
    """Load images from a competition HDF5 file.

    Each item must contain:
        image: float32 tensor with shape [3, H, W]
        isic_id: string

    Training items must also contain:
        target: scalar float32 tensor

    After batching, images have shape [B, 3, H, W] and targets have
    shape [B].
    """


    def __init__(self, metadata, image_path, transform, training=True):
        self.metadata = metadata.reset_index(drop=True).copy()
        self.image_path = Path(image_path)
        self.transform = transform
        self.training = training
        self._hdf5_file = None


    def __len__(self):
        return len(self.metadata)


    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        isic_id = row["isic_id"]

        # TODO: Open the HDF5 file using h5py.File.
        if self._hdf5_file is None:
            self._hdf5_file = h5py.File(self.image_path, "r")
        image_bytes = self._hdf5_file[isic_id][()]

        # TODO: Read the encoded image bytes using isic_id as the key.
        # Hint: Decode the bytes using io.BytesIO and PIL.Image.
        # TODO: Convert the image to RGB and apply self.transform.
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = self.transform(image)

        # TODO: Return a dictionary following the contract above.
        item = {"image": image, "isic_id": isic_id}
        # Include target only when self.training is True.
        if self.training:
            item["target"] = torch.tensor(row["target"]).float()

        # Use a context manager for the HDF5 file. Do not share an
        # open file handle between DataLoader workers.

        return item
