from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.detector import FoodDetector
from src.nutrition import NutritionLookup, MealSummary
from src.utils import draw_detections


NO_FOOD_MESSAGE = "No food items detected."


@dataclass
class AnalysisResult:
    success: bool
    message: str
    annotated_image: Optional[np.ndarray] = None
    meal_summary: Optional[MealSummary] = None


class FoodAnalysisPipeline:

    def __init__(self):
        self.detector = FoodDetector()
        self.nutrition_lookup = NutritionLookup()

    def analyze_image(self, image: np.ndarray) -> AnalysisResult:

        detections = self.detector.detect(image)

        if not detections:
            return AnalysisResult(
                success=False,
                message=NO_FOOD_MESSAGE
            )

        annotated_image = draw_detections(image, detections)
        meal_summary = self.nutrition_lookup.build_meal_summary(detections)

        return AnalysisResult(
            success=True,
            message="Food items detected successfully.",
            annotated_image=annotated_image,
            meal_summary=meal_summary,
        )