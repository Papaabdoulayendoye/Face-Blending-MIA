from typing import Optional, Tuple

import numpy as np

# Prefer face_alignment (FAN) to avoid dlib shape predictor requirements
try:
    import face_alignment
    _FA_AVAILABLE = True
except Exception:
    _FA_AVAILABLE = False

try:
    import dlib  # Optional fallback if predictor path is provided by user
    _DLIB_AVAILABLE = True
except Exception:
    _DLIB_AVAILABLE = False


class LandmarkDetector:
    def __init__(self, device: str = 'cpu', dlib_predictor_path: Optional[str] = None):
        self.device = device
        self.fa = None
        self.detector = None
        self.shape_predictor = None
        if _FA_AVAILABLE:
            # Use 2D landmarks (TWO_D in current face_alignment API)
            self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, device=device)
        elif _DLIB_AVAILABLE and dlib_predictor_path:
            self.detector = dlib.get_frontal_face_detector()
            self.shape_predictor = dlib.shape_predictor(dlib_predictor_path)
        else:
            raise ImportError("No landmark backend available. Install 'face-alignment' or provide dlib predictor path.")

    def get_landmarks(self, img_rgb: np.ndarray) -> Optional[np.ndarray]:
        """
        Returns 68x2 landmarks for the largest detected face, or None if failed.
        img_rgb: HxWx3 numpy array (RGB)
        """
        if self.fa is not None:
            lms = self.fa.get_landmarks_from_image(img_rgb)
            if not lms:
                return None
            # choose largest face by convex hull area
            areas = []
            for pts in lms:
                hull = cv2.convexHull(pts.astype(np.float32))
                areas.append(cv2.contourArea(hull))
            idx = int(np.argmax(areas))
            return lms[idx].astype(np.float32)
        else:
            # dlib path
            img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            dets = self.detector(img_gray, 1)
            if len(dets) == 0:
                return None
            # largest rect
            areas = [d.area() for d in dets]
            d = dets[int(np.argmax(areas))]
            shape = self.shape_predictor(img_gray, d)
            pts = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], dtype=np.float32)
            return pts


# Required import for cv2 used above
import cv2  # keep at end to avoid circular import warnings
