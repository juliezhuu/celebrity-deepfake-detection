"""
Data loading and preprocessing utilities for the deepfake detection pipeline.

Handles frame extraction from videos, image transforms, dataset creation,
as well as stratified train/validation/test splitting.
"""


import os
import glob
import numpy as np
import cv2
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


# ImageNet normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Default image size for ViT
IMAGE_SIZE = 224


def get_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """
    Create the image preprocessing pipeline.

    Args:
        image_size: Target image size (square).

    Returns:
        A torchvision Compose transform.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def extract_frames(
    video_path: str,
    output_dir: str,
    label: str,
    frames_per_video: int = 30,
) -> int:
    """
    Extract evenly-spaced frames from a video file.

    Frames are saved as JPEG images under ``output_dir/label/``.

    Args:
        video_path: Path to the input video file.
        output_dir: Base directory for frame output.
        label: Subdirectory name ('real' or 'fake').
        frames_per_video: Number of frames to sample per video.

    Returns:
        Number of frames successfully extracted.
    """
    video_name = os.path.basename(video_path).split(".")[0]
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_count <= 0:
        cap.release()
        return 0

    label_dir = os.path.join(output_dir, label)
    os.makedirs(label_dir, exist_ok=True)

    # Uniformly sample frame indices
    step = max(frame_count // frames_per_video, 1)
    frame_indices = set(np.arange(0, frame_count, step)[:frames_per_video].tolist())

    frames_extracted = 0
    for i in range(frame_count):
        ret, frame = cap.read()
        if not ret:
            break
        if i in frame_indices:
            filename = os.path.join(label_dir, f"{video_name}_frame_{i:04d}.jpg")
            cv2.imwrite(filename, frame)
            frames_extracted += 1

    cap.release()
    return frames_extracted


def extract_all_frames(
    real_video_dir: str,
    fake_video_dir: str,
    output_dir: str,
    frames_per_video: int = 30,
) -> None:
    """
    Extract frames from all videos in the real and fake directories.

    Args:
        real_video_dir: Directory containing real celebrity videos.
        fake_video_dir: Directory containing deepfake videos.
        output_dir: Base directory for frame output.
        frames_per_video: Number of frames per video.
    """
    video_exts = ("*.mp4", "*.avi", "*.mov")

    real_videos = [p for ext in video_exts for p in glob.glob(os.path.join(real_video_dir, ext))]
    fake_videos = [p for ext in video_exts for p in glob.glob(os.path.join(fake_video_dir, ext))]

    print(f"Found {len(real_videos)} real videos and {len(fake_videos)} fake videos")

    print("Extracting frames from real videos...")
    for video in tqdm(real_videos):
        extract_frames(video, output_dir, "real", frames_per_video)

    print("Extracting frames from fake videos...")
    for video in tqdm(fake_videos):
        extract_frames(video, output_dir, "fake", frames_per_video)


def load_dataset(
    frame_dir: str,
    image_size: int = IMAGE_SIZE,
    subset_size: int | None = 5000,
) -> tuple:
    """
    Load the frame dataset with optional balanced subsampling.

    Args:
        frame_dir: Directory containing 'real/' and 'fake/' subdirectories.
        image_size: Target image size.
        subset_size: If set, subsample to this size (balanced per class).

    Returns:
        Tuple of (dataset, targets_array).
    """
    transform = get_transforms(image_size)
    full_dataset = datasets.ImageFolder(root=frame_dir, transform=transform)
    all_targets = np.array(full_dataset.targets)

    print(f"Classes: {full_dataset.classes}")
    print(f"Total frames: {len(full_dataset)}")

    if subset_size is not None and len(full_dataset) > subset_size:
        all_indices = np.arange(len(full_dataset))
        unique_classes = np.unique(all_targets)
        samples_per_class = subset_size // len(unique_classes)

        subset_indices = []
        for cls in unique_classes:
            cls_indices = all_indices[all_targets == cls]
            if len(cls_indices) >= samples_per_class:
                selected = np.random.choice(cls_indices, size=samples_per_class, replace=False)
            else:
                selected = cls_indices
            subset_indices.extend(selected)

        subset_indices = np.array(subset_indices)
        np.random.shuffle(subset_indices)

        dataset = Subset(full_dataset, subset_indices)
        targets = all_targets[subset_indices]
        print(f"Using balanced subset: {len(subset_indices)} frames")
    else:
        dataset = full_dataset
        targets = all_targets

    # Print class distribution
    unique, counts = np.unique(targets, return_counts=True)
    for cls, count in zip(unique, counts):
        cls_name = (full_dataset.classes[cls] if not isinstance(dataset, Subset)
                    else dataset.dataset.classes[cls])
        print(f"  {cls_name}: {count} ({count / len(targets) * 100:.1f}%)")

    return dataset, targets


def create_splits(
    dataset,
    targets: np.ndarray,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_state: int = 42,
) -> tuple[Subset, Subset, Subset]:
    """
    Create stratified train/validation/test splits.

    Args:
        dataset: The full dataset (or Subset).
        targets: Array of target labels.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (train_data, val_data, test_data).
    """
    indices = np.arange(len(dataset))

    train_indices, val_test_indices = train_test_split(
        indices, train_size=train_ratio, stratify=targets, random_state=random_state,
    )

    val_test_targets = targets[val_test_indices]
    val_size_relative = val_ratio / (val_ratio + test_ratio)

    val_indices, test_indices = train_test_split(
        val_test_indices, train_size=val_size_relative,
        stratify=val_test_targets, random_state=random_state,
    )

    train_data = Subset(dataset, train_indices)
    val_data = Subset(dataset, val_indices)
    test_data = Subset(dataset, test_indices)

    print(f"Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")
    return train_data, val_data, test_data


def create_dataloaders(
    train_data: Subset,
    val_data: Subset,
    test_data: Subset,
    batch_size: int = 256,
    num_workers: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for training, validation, and testing.

    Args:
        train_data: Training subset.
        val_data: Validation subset.
        test_data: Test subset.
        batch_size: Batch size for all loaders.
        num_workers: Number of data loading workers (auto-detected if None).

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    if num_workers is None:
        num_workers = min(8, os.cpu_count() or 1)

    common_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    train_loader = DataLoader(train_data, shuffle=True, **common_kwargs)
    val_loader = DataLoader(val_data, shuffle=False, **common_kwargs)
    test_loader = DataLoader(test_data, shuffle=False, **common_kwargs)

    print(f"Batches — Train: {len(train_loader)} | Val: {len(val_loader)} | Test: {len(test_loader)}")
    return train_loader, val_loader, test_loader
