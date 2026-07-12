import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "best.pt")
BASE_MODEL_NAME = "yolo11n.pt"

DATA_DIR = os.path.join(BASE_DIR, "data")
NUTRITION_CSV_PATH = os.path.join(DATA_DIR, "nutrition.csv")

TRAIN_DATA_DIR = os.path.join(BASE_DIR, "train")
TRAIN_DATA_YAML = os.path.join(TRAIN_DATA_DIR, "dataset", "data.yaml")

SAMPLE_IMAGES_DIR = os.path.join(BASE_DIR, "sample_images")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

CONFIDENCE_THRESHOLD = 0.45
IOU_THRESHOLD = 0.45
IMAGE_SIZE = 640
MIN_BOX_SIZE = 20

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}

TRAIN_EPOCHS = 50
TRAIN_BATCH_SIZE = 16
TRAIN_IMAGE_SIZE = 640
TRAIN_PATIENCE = 15
TRAIN_RUN_NAME = "food_yolo11n"

APP_TITLE = "Food Nutrition Analyzer"

BOUNDING_BOX_COLOR = (46, 204, 113)
BOUNDING_BOX_THICKNESS = 2