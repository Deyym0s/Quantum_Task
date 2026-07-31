import json
import torch
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from torch.utils.data import Dataset, DataLoader
import kornia.feature as KF
from tqdm.auto import tqdm


class Sentinel2SyntheticDataset(Dataset):
    """
    PyTorch Dataset for loading synthetic Sentinel-2 image pairs and ground-truth homographies.
    """
    def __init__(self, metadata_path: str, img_size: Tuple[int, int] = (512, 512)):
        self.img_size = img_size
        with open(metadata_path, "r") as f:
            self.pairs: List[Dict] = json.load(f)

    def __len__(self) -> int:
        return len(self.pairs)

    def _read_grayscale_tensor(self, path: str) -> torch.Tensor:
        """
        Read image from disk, convert to grayscale, resize, and normalize to [0, 1] tensor.
        """
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise IOError(f"Failed to load image at {path}")

        img = cv2.resize(img, self.img_size)
        tensor = torch.from_numpy(img).float() / 255.0

        return tensor.unsqueeze(0)  # (1, H, W)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.pairs[idx]
        img_a = self._read_grayscale_tensor(item["image_a"])
        img_b = self._read_grayscale_tensor(item["image_b"])
        homography = torch.tensor(item["homography_a_to_b"], dtype=torch.float32)

        return {
            "image0": img_a,
            "image1": img_b,
            "homography": homography,
            "pair_idx": idx,
        }


def compute_reprojection_error(pts0: np.ndarray,
                               pts1: np.ndarray,
                               H: np.ndarray
                               ) -> float:
    """
    Calculate mean reprojection error (in pixels) between predicted matches and GT homography.
    """
    if len(pts0) == 0:
        return float("inf")

    pts0_hom = np.concatenate([pts0, np.ones((len(pts0), 1))], axis=-1)
    projected_hom = (H @ pts0_hom.T).T
    projected = projected_hom[:, :2] / (projected_hom[:, 2:] + 1e-8)

    errors = np.linalg.norm(projected - pts1, axis=-1)
    return float(np.mean(errors))


def evaluate_baseline(model: torch.nn.Module,
                      dataloader: DataLoader,
                      device: torch.device,
                      confidence_threshold: float = 0.5,
                      ) -> Dict[str, float]:
    """
    Run baseline validation loop over synthetic dataset and compute matching metrics.
    """
    model.eval()
    total_matches = 0
    valid_reproj_errors = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating baseline"):
            img0 = batch["image0"].to(device)
            img1 = batch["image1"].to(device)
            H_gt = batch["homography"][0].cpu().numpy()

            input_dict = {"image0": img0, "image1": img1}
            correspondences = model(input_dict)

            # Filter by model confidence
            mask = correspondences["confidence"] >= confidence_threshold
            kpts0 = correspondences["keypoints0"][mask].cpu().numpy()
            kpts1 = correspondences["keypoints1"][mask].cpu().numpy()

            num_matches = len(kpts0)
            total_matches += num_matches

            if num_matches >= 4:
                error = compute_reprojection_error(kpts0, kpts1, H_gt)
                valid_reproj_errors.append(error)

    mean_matches = total_matches / len(dataloader)
    mean_error = (
        float(np.mean(valid_reproj_errors)) if valid_reproj_errors else float("inf")
    )

    return {
        "mean_matches_per_pair": mean_matches,
        "mean_reprojection_error_px": mean_error,
        "evaluated_pairs": len(dataloader),
    }


def main():
    """
    Entry point for baseline model setup, validation, and models saving.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running algorithm evaluation on device: {device}")

    # Paths configuration
    project_root = Path(__file__).resolve().parent.parent
    metadata_path = project_root / "data" / "processed" / "metadata" / "synthetic_pairs.json"
    weights_output_dir = project_root / "models"
    weights_output_dir.mkdir(exist_ok=True)

    # Initialize Dataset and DataLoader
    dataset = Sentinel2SyntheticDataset(str(metadata_path), img_size=(512, 512))
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    # Load pretrained LoFTR (Outdoor models work best for satellite imagery)
    matcher = KF.LoFTR(pretrained="outdoor").to(device)

    # Evaluate baseline performance
    metrics = evaluate_baseline(matcher, dataloader, device, confidence_threshold=0.6)

    print("\n--- Baseline Evaluation Results ---")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Save model checkpoint / architecture state for submission requirement
    weights_path = weights_output_dir / "sentinel2_loftr_baseline.pth"
    torch.save(matcher.state_dict(), weights_path)
    print(f"\nSaved algorithm models -> {weights_path}")


if __name__ == "__main__":
    main()