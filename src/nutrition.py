from dataclasses import dataclass
from typing import List

import pandas as pd

import config
from src.detector import Detection


@dataclass
class NutritionInfo:
    label: str
    confidence: float
    calories: float
    protein: float
    carbs: float
    fat: float


@dataclass
class MealSummary:
    items: List[NutritionInfo]
    total_calories: float
    total_protein: float
    total_carbs: float
    total_fat: float


class NutritionLookup:

    def __init__(self, csv_path=config.NUTRITION_CSV_PATH):
        self.table = pd.read_csv(csv_path)
        self.table["Food"] = self.table["Food"].str.strip().str.lower()
        self.table = self.table.set_index("Food")

    def lookup(self, label: str) -> dict:

        key = label.strip().lower()

        if key not in self.table.index:
            return {
                "calories": 0.0,
                "protein": 0.0,
                "carbs": 0.0,
                "fat": 0.0,
            }

        row = self.table.loc[key]

        return {
            "calories": float(row["Calories"]),
            "protein": float(row["Protein"]),
            "carbs": float(row["Carbs"]),
            "fat": float(row["Fat"]),
        }

    def build_meal_summary(self, detections: List[Detection]) -> MealSummary:

        items = []

        for detection in detections:
            values = self.lookup(detection.label)

            items.append(
                NutritionInfo(
                    label=detection.label,
                    confidence=detection.confidence,
                    calories=values["calories"],
                    protein=values["protein"],
                    carbs=values["carbs"],
                    fat=values["fat"],
                )
            )

        return MealSummary(
            items=items,
            total_calories=sum(item.calories for item in items),
            total_protein=sum(item.protein for item in items),
            total_carbs=sum(item.carbs for item in items),
            total_fat=sum(item.fat for item in items),
        )