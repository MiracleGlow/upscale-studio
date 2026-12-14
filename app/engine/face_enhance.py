"""Face detection (OpenCV YuNet) and restoration (GFPGAN v1.4 ONNX)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from app.engine.session_cache import SessionInfo
from app.engine.tiling import JobCancelledError

# Standard FFHQ 5-point alignment template at 512x512
# Order: right_eye, left_eye, nose_tip, right_mouth, left_mouth
FFHQ_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def _create_soft_face_mask(size: int = 512, inset: int = 36) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.float32)
    mask[inset : size - inset, inset : size - inset] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=20.0, sigmaY=20.0)
    return np.clip(mask, 0.0, 1.0)


_BASE_FACE_MASK = _create_soft_face_mask(512, 36)


def enhance_faces(
    img_rgb_uint8: np.ndarray,
    detector_path: Path,
    gfpgan_session: SessionInfo,
    weight: float = 0.75,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, int]:
    """Detect faces with YuNet and restore them with GFPGANv1.4.onnx."""
    h, w, _ = img_rgb_uint8.shape
    weight = float(np.clip(weight, 0.1, 1.0))

    # Downscale copy for fast CPU face detection
    max_det_side = 1024
    det_scale = min(1.0, max_det_side / max(h, w))
    det_w = max(32, int(round(w * det_scale)))
    det_h = max(32, int(round(h * det_scale)))

    img_bgr_full = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2BGR)
    if det_scale < 1.0:
        det_bgr = cv2.resize(img_bgr_full, (det_w, det_h), interpolation=cv2.INTER_AREA)
    else:
        det_bgr = img_bgr_full

    detector = cv2.FaceDetectorYN.create(
        str(detector_path),
        "",
        (det_w, det_h),
        score_threshold=0.65,
        nms_threshold=0.3,
        top_k=50,
    )
    _, raw_faces = detector.detect(det_bgr)
    if raw_faces is None or len(raw_faces) == 0:
        return img_rgb_uint8, 0

    inv_scale = 1.0 / det_scale
    valid_faces = []
    for row in raw_faces:
        bw = float(row[2]) * inv_scale
        bh = float(row[3]) * inv_scale
        if bw < 24.0 or bh < 24.0:
            continue
        landmarks = np.array(
            [
                [row[4] * inv_scale, row[5] * inv_scale],
                [row[6] * inv_scale, row[7] * inv_scale],
                [row[8] * inv_scale, row[9] * inv_scale],
                [row[10] * inv_scale, row[11] * inv_scale],
                [row[12] * inv_scale, row[13] * inv_scale],
            ],
            dtype=np.float32,
        )
        valid_faces.append((float(row[0]) * inv_scale, landmarks))

    if not valid_faces:
        return img_rgb_uint8, 0

    valid_faces.sort(key=lambda item: item[0])
    total_faces = len(valid_faces)
    canvas = img_rgb_uint8.astype(np.float32)
    restored_count = 0

    for idx, (_, src_pts) in enumerate(valid_faces):
        if cancel_check and cancel_check():
            raise JobCancelledError("Dibatalkan oleh pengguna.")

        M, _ = cv2.estimateAffinePartial2D(src_pts, FFHQ_TEMPLATE_512, method=cv2.LMEDS)
        if M is None:
            continue

        aligned = cv2.warpAffine(
            img_rgb_uint8,
            M,
            (512, 512),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        # GFPGANv1.4.onnx expects RGB [-1.0, 1.0] in NCHW [1, 3, 512, 512]
        inp = ((aligned.astype(np.float32) / 255.0) - 0.5) * 2.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        if gfpgan_session.input_dtype == np.float16:
            inp = inp.astype(np.float16)

        out = gfpgan_session.session.run(None, {gfpgan_session.input_name: inp})[0]
        out = np.squeeze(out, axis=0)
        out = np.transpose(out, (1, 2, 0)).astype(np.float32)
        restored_512 = np.clip(((out + 1.0) / 2.0) * 255.0, 0.0, 255.0)

        M_inv = cv2.invertAffineTransform(M)
        warped_face = cv2.warpAffine(
            restored_512,
            M_inv,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        warped_mask = cv2.warpAffine(
            _BASE_FACE_MASK * weight,
            M_inv,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )[:, :, None]

        canvas = canvas * (1.0 - warped_mask) + warped_face * warped_mask
        restored_count += 1
        if progress_cb:
            progress_cb(idx + 1, total_faces)

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8), restored_count
