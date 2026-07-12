"""
Streamlit UI for the Food Nutrition Analyzer.
Handles file upload, triggers the inference pipeline, and renders results.
"""

import numpy as np
import streamlit as st
from PIL import Image

import config
from src.inference import FoodAnalysisPipeline
from src.utils import is_supported_image

st.set_page_config(page_title=config.APP_TITLE, page_icon="🍽️", layout="wide")


@st.cache_resource
def load_pipeline() -> FoodAnalysisPipeline:
    return FoodAnalysisPipeline()


def render_header():
    st.title("🍽️ Food Nutrition Analyzer")
    st.caption("Upload a meal photo to detect food items and estimate nutrition.")


def render_item_table(items):
    st.subheader("Detected Items")
    rows = [
        {
            "Food": item.label.title(),
            "Confidence": f"{item.confidence:.2f}",
            "Calories": f"{item.calories:.0f} kcal",
            "Protein": f"{item.protein:.1f} g",
            "Carbs": f"{item.carbs:.1f} g",
            "Fat": f"{item.fat:.1f} g",
        }
        for item in items
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)


def render_totals(summary):
    st.subheader("Total Meal Nutrition")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Calories", f"{summary.total_calories:.0f} kcal")
    col2.metric("Protein", f"{summary.total_protein:.1f} g")
    col3.metric("Carbs", f"{summary.total_carbs:.1f} g")
    col4.metric("Fat", f"{summary.total_fat:.1f} g")


def main():
    render_header()
    pipeline = load_pipeline()

    uploaded_file = st.file_uploader(
        "Upload a meal image", type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is None:
        st.info("Upload an image to begin analysis.")
        return

    if not is_supported_image(uploaded_file.name):
        st.error("Unsupported file type. Please upload a .jpg, .jpeg, or .png image.")
        return

    pil_image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(pil_image)

    with st.spinner("Analyzing image..."):
        result = pipeline.analyze_image(image_array)

    if not result.success:
        st.warning(result.message)
        st.image(pil_image, caption="Uploaded Image", use_container_width=True)
        return

    left, right = st.columns([1, 1])
    with left:
        st.image(result.annotated_image, caption="Detected Food Items", use_container_width=True)
    with right:
        render_item_table(result.meal_summary.items)
        st.divider()
        render_totals(result.meal_summary)


if __name__ == "__main__":
    main()
