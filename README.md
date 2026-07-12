# AI-Powered Food Nutrition Analyzer

This project is a Python and Streamlit based application that detects food items in an uploaded image using a fine-tuned YOLO11 model and estimates the nutritional information of the detected meal.

The project was developed as part of an assignment that required fine-tuning a pretrained vision model and building an end-to-end food analysis application.

---

## Features

- Upload food images (.jpg, .jpeg, .png)
- Detect multiple food items using a fine-tuned YOLO11 model
- Display bounding boxes with confidence scores
- Estimate nutrition values using a CSV-based lookup
- Calculate total meal nutrition
- Handle images with no food items

---

## Project Workflow

```text
Input Image
      │
      ▼
Fine-tuned YOLO11n
      │
      ▼
Food Detection
      │
      ▼
Nutrition Lookup (CSV)
      │
      ▼
Meal Nutrition Summary
      │
      ▼
Streamlit Interface
```

---

## Project Structure

```text
Food_Analysis_Project/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
│
├── models/
│   └── best.pt
│
├── data/
│   └── nutrition.csv
│
├── src/
│   ├── detector.py
│   ├── nutrition.py
│   ├── inference.py
│   └── utils.py
│
├── train/
│   └── train.py
│
├── sample_images/
│
└── outputs/
```

---

## Installation

Clone the repository

```bash
git clone <repository-url>
cd Food_Analysis_Project
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the environment

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset

The model was fine-tuned on the **Fast Food Finder** dataset from Roboflow.

https://universe.roboflow.com/algebra/fast-food-finder

### Dataset Summary

- Approximately 1957 images
- 10 food categories
- YOLO11 format

### Supported Classes

- Baked Potato
- Burger
- Crispy Chicken
- Donut
- Fries
- Hot Dog
- Pizza
- Sandwich
- Taco
- Taquito

### Dataset Setup

Download the dataset in YOLO11 format and place it in the following structure:

```text
train/dataset/
├── data.yaml
├── train/
├── valid/
└── test/
```

Ensure that the class names in `data.yaml` match the food names used in `nutrition.csv`.

---

## Model Training

The model was fine-tuned using the Google Colab notebook
`Final_notebook.ipynb`.

The notebook includes:

- Dataset download from Roboflow
- Negative sample integration
- YOLO11n training
- Model evaluation
- Downloading the best model weights

### Default Training Parameters

| Parameter | Value |
|-----------|------:|
| Epochs | 80 |
| Batch Size | 16 |
| Image Size | 640 |
| Patience | 15 |

After training, the best model is automatically copied to:

```text
models/best.pt
```

### Training Result

| Metric | Value |
|---------|-------|
| Model | YOLO11n |
| mAP50 | ~80% |
| Image Size | 640 × 640 |
| Batch Size | 16 |

---

## Model Details

- YOLO11s  (Nano)
- Transfer Learning using pretrained weights
- Confidence Threshold: **0.45**
- IoU Threshold: **0.45**
- Image Size: **640 × 640**

---

## Running the Application

```bash
streamlit run app.py
```

Open your browser and navigate to:

```
http://localhost:8501
```

Upload an image and the application will detect food items and estimate nutrition.

---

## Edge Case Handling

| Scenario | Behaviour |
|----------|-----------|
| Image contains no food | Displays **"No food items detected."** |
| Empty plate | Displays **"No food items detected."** |
| Low-confidence detections | Ignored automatically |
| Non-food images | Returns **"No food items detected."** if no valid food detection is found |
| Unsupported file type | Shows an upload error |

---

## Sample Results

The application has been tested with:

- Pizza
- Burger
- Crispy Chicken
- Fries
- Taco
- Multiple food items
- Empty plate
- Non-food images

Detected food items are displayed with bounding boxes, confidence scores, and estimated nutrition values.

---

## Limitations

- The model currently supports **10 food categories**.
- Nutrition values are estimated from predefined values in `nutrition.csv`.
- Portion size is not estimated.
- Performance may decrease on images with poor lighting or unusual viewing angles.

---

## Future Improvements

- Support additional food categories.
- Estimate nutrition based on portion size.
- Improve model generalization with a larger dataset.
- Add Docker support.
- Add automated unit tests.

---

## Technologies Used

- Python
- YOLO11 (Ultralytics)
- OpenCV
- Streamlit
- Pandas
- NumPy

---

## Author

**Prashant Chavan**

AI & Data Science Project