
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# Page Configuration
st.set_page_config(
    page_title="Smoker Detection",
    page_icon="🔍",
    layout="centered"
)

# Load Trained Model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "smoker_model_2.keras"
    return tf.keras.models.load_model(model_path)

model = load_model()

# Application Title
st.title("🚬 Smoker Detection System")
st.write("Upload an image to predict whether the person is a smoker or non-smoker.")

# Image Upload
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display Uploaded Image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width="stretch")

    # Prediction Button
    if st.button("Predict"):

        # Preprocess Image
        input_shape = model.input_shape
        height, width = input_shape[1], input_shape[2]

        image = image.resize((width, height))
        image_array = np.array(image)

        # Apply same scaling used during training
        image_array = image_array.astype("float32") / 255.0

        image_array = np.expand_dims(image_array, axis=0)

        # Model Prediction
        prediction = model.predict(image_array)

        predicted_class = np.argmax(prediction[0])
        confidence = np.max(prediction[0]) * 100

        # Display Result
        st.subheader("Prediction Result")

        if predicted_class == 1:
            st.error("Prediction: Smoker")
        else:
            st.success("Prediction: Non-Smoker")

        st.write(f"Confidence: {confidence:.2f}%")
