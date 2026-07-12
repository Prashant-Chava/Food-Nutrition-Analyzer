import os

import cv2
import numpy as np

import config


def is_supported_image(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in config.ALLOWED_EXTENSIONS


def draw_detections(image: np.ndarray, detections) -> np.ndarray:

    annotated = image.copy()

    for detection in detections:

        x1, y1, x2, y2 = detection.box

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            config.BOUNDING_BOX_COLOR,
            config.BOUNDING_BOX_THICKNESS,
        )

        label = f"{detection.label} {detection.confidence:.2f}"

        (w, h), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            1,
        )

        cv2.rectangle(
            annotated,
            (x1, max(0, y1 - h - 8)),
            (x1 + w + 4, y1),
            config.BOUNDING_BOX_COLOR,
            -1,
        )

        cv2.putText(
            annotated,
            label,
            (x1 + 2, max(12, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated