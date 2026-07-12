# """
# Detection layer built on a fine-tuned YOLO11 model.
# Responsible for loading the model once and running inference on an image,
# returning clean, confidence-filtered detections.
# """

# from dataclasses import dataclass
# from typing import List

# import cv2
# import numpy as np
# from ultralytics import YOLO

# import config


# @dataclass
# class Detection:
#     label: str
#     confidence: float
#     box: tuple  # (x1, y1, x2, y2) in pixel coordinates


# class FoodDetector:
#     """Loads a fine-tuned YOLO11 checkpoint and performs food detection."""

#     def __init__(self, model_path: str = config.MODEL_PATH):
#         self.model_path = model_path
#         self.model = YOLO(self.model_path)
#         self.class_names = self.model.names

#     def detect(self, image: np.ndarray) -> List[Detection]:
#         """
#         Run inference on a single RGB numpy array (e.g. from PIL.Image).
#         Converts to BGR before prediction since Ultralytics expects the same
#         channel order it gets from cv2.imread, which is what the model was
#         trained on.
#         Returns detections above the configured confidence threshold.
#         Predictions below the threshold are discarded, not just hidden,
#         which also satisfies the "ignore non-food / low-confidence" requirement
#         since the model is fine-tuned exclusively on food classes.
#         """
#         bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

#         results = self.model.predict(
#             source=bgr_image,
#             conf=config.CONFIDENCE_THRESHOLD,
#             iou=config.IOU_THRESHOLD,
#             imgsz=config.IMAGE_SIZE,
#             verbose=False,
#         )

#         detections: List[Detection] = []
#         result = results[0]

#         for box in result.boxes:
#             confidence = float(box.conf[0])
#             if confidence < config.CONFIDENCE_THRESHOLD:
#                 continue

#             class_id = int(box.cls[0])
#             label = self.class_names[class_id]
#             x1, y1, x2, y2 = box.xyxy[0].tolist()

#             detections.append(
#                 Detection(
#                     label=label,
#                     confidence=confidence,
#                     box=(int(x1), int(y1), int(x2), int(y2)),
#                 )
#             )

#         return detections














from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from ultralytics import YOLO

import config


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple


class FoodDetector:

    def __init__(self, model_path=config.MODEL_PATH):
        self.model = YOLO(model_path)
        self.class_names = self.model.names

    def detect(self, image: np.ndarray) -> List[Detection]:

        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        results = self.model.predict(
            source=image,
            conf=config.CONFIDENCE_THRESHOLD,
            iou=config.IOU_THRESHOLD,
            imgsz=config.IMAGE_SIZE,
            verbose=False
        )

        # DEBUG: Print all detections
        print("\n------ Predictions ------")
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            print(self.class_names[cls], conf)
        print("-------------------------\n")


        detections = []

        for box in results[0].boxes:

            confidence = float(box.conf[0])

            if confidence < config.CONFIDENCE_THRESHOLD:
                continue

            class_id = int(box.cls[0])
            label = self.class_names[class_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            width = x2 - x1
            height = y2 - y1

            # Ignore very small detections (usually false positives)
            if width < config.MIN_BOX_SIZE or height < config.MIN_BOX_SIZE:
                continue

            detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    box=(x1, y1, x2, y2)
                )
            )

        return detections