import torch
import cv2
import numpy as np
from typing import Dict, Optional
import kornia.feature as KF


class Sentinel2Matcher:
    """
    Wrapper for pre-trained LoFTR feature matcher with geometric outlier rejection.
    """
    def __init__(self, weights_path: Optional[str] = None, device: Optional[str] = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.matcher = KF.LoFTR(pretrained="outdoor").to(self.device)

        if weights_path:
            state_dict = torch.load(weights_path, map_location=self.device)
            self.matcher.load_state_dict(state_dict)

        self.matcher.eval()

    def _prepare_image_tensor(self, img_bgr: np.ndarray) -> torch.Tensor:
        """
        Convert BGR numpy array to normalized grayscale tensor (1, 1, H, W).
        """
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        tensor = torch.from_numpy(gray).float() / 255.0

        return tensor.unsqueeze(0).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def match(self,
              img0_bgr: np.ndarray,
              img1_bgr: np.ndarray,
              confidence_thresh: float = 0.5,
              use_ransac: bool = True,
              ransac_thresh_px: float = 3.0,
              ) -> Dict[str, np.ndarray]:
        """
        Predict keypoint correspondences between two BGR images and apply RANSAC filtering.
        """
        t0 = self._prepare_image_tensor(img0_bgr)
        t1 = self._prepare_image_tensor(img1_bgr)

        batch = {"image0": t0, "image1": t1}
        output = self.matcher(batch)

        mask = output["confidence"] >= confidence_thresh
        kpts0 = output["keypoints0"][mask].cpu().numpy()
        kpts1 = output["keypoints1"][mask].cpu().numpy()
        confidences = output["confidence"][mask].cpu().numpy()

        if len(kpts0) < 4:
            return {
                "keypoints0": kpts0,
                "keypoints1": kpts1,
                "confidence": confidences,
                "inlier_mask": np.zeros(len(kpts0), dtype=bool),
                "homography": np.eye(3),
            }

        inlier_mask = np.ones(len(kpts0), dtype=bool)
        homography = np.eye(3)

        if use_ransac:
            homography, mask_ransac = cv2.findHomography(
                kpts0, kpts1, cv2.USAC_MAGSAC, ransac_thresh_px
            )
            if mask_ransac is not None:
                inlier_mask = mask_ransac.ravel().astype(bool)

        return {
            "keypoints0": kpts0,
            "keypoints1": kpts1,
            "confidence": confidences,
            "inlier_mask": inlier_mask,
            "homography": homography if homography is not None else np.eye(3),
        }


def draw_matches(img0: np.ndarray,
                 img1: np.ndarray,
                 kpts0: np.ndarray,
                 kpts1: np.ndarray,
                 inlier_mask: np.ndarray,
                 max_draw: int = 150,
                 ) -> np.ndarray:
    """
    Render side-by-side matches with green lines for inliers and red lines for outliers.
    """
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]

    canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0 : w0 + w1] = img1

    indices = np.arange(len(kpts0))
    if len(indices) > max_draw:
        indices = np.random.choice(indices, size=max_draw, replace=False)

    for i in indices:
        pt0 = (int(kpts0[i][0]), int(kpts0[i][1]))
        pt1 = (int(kpts1[i][0]) + w0, int(kpts1[i][1]))

        color = (0, 255, 0) if inlier_mask[i] else (0, 0, 255)
        thickness = 2 if inlier_mask[i] else 1

        cv2.circle(canvas, pt0, 3, color, -1)
        cv2.circle(canvas, pt1, 3, color, -1)
        cv2.line(canvas, pt0, pt1, color, thickness, cv2.LINE_AA)

    return canvas
