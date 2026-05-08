#app.py

# streamlit run Göran_ML_CNN_sparad.py

import streamlit as st
import numpy as np

from PIL import Image
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model

# -----------------------------
# Läs accuracy
# -----------------------------
with open("accuracy.txt", "r") as f:
    accuracy = f.read()
    

# -----------------------------
# Ladda modell
# -----------------------------
model = load_model("mnist_cnn.keras")

st.title("MNIST CNN Digit Recognizer")

st.write(f"Model Accuracy: {float(accuracy)*100:.2f}%")

st.write("Rita en siffra mellan 0 och 9")

# -----------------------------
# Canvas
# -----------------------------
canvas_result = st_canvas(
    fill_color="white",
    stroke_width=18,
    stroke_color="white",
    background_color="black",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="canvas",
)

# -----------------------------
# Om något ritats
# -----------------------------
if canvas_result.image_data is not None:

    img = canvas_result.image_data

    # Kontrollera tom canvas
    if np.sum(img) > 0:

        # RGBA -> grayscale
        img = Image.fromarray(
            (img[:, :, 0]).astype(np.uint8)
        )

        # Resize till 28x28
        img = img.resize((28, 28))

        # PIL -> numpy
        img_array = np.array(img)

        # Normalisera
        img_array = img_array.astype("float32") / 255.0

        # Visa inputbild
        # st.image(img_array, width=150)

        # CNN behöver shape:
        # (1,28,28,1)
        img_input = img_array.reshape(1, 28, 28, 1)

        # Prediktion
        prediction = model.predict(img_input)

        predicted_digit = np.argmax(prediction)

        probabilities = prediction[0]

        st.header(f"Gissning: {predicted_digit}")

        st.subheader("Sannolikheter")

        for i, prob in enumerate(probabilities):
            st.write(f"{i}: {prob:.2%}")

        st.bar_chart(probabilities)