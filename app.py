import streamlit as st
import cv2
import numpy as np
from PIL import Image

# Page config
st.set_page_config(page_title="Image Filter App", page_icon="🎨", layout="centered")
st.title("🎨 Image Processing Web App")
st.write("Upload an image and apply different filters to it!")

# ---- Upload Image ----
uploaded_file = st.file_uploader("Upload your image", type=["jpg", "jpeg", "png"])

# ---- Filter selection ----
filter_type = st.selectbox(
    "Choose a filter to apply:",
    [
        "Grayscale",
        "Blur",
        "Edge Detection",
        "Invert Colors",
        "Sepia",
        "Sharpen",
        "Pencil Sketch",
        "Cartoonify",
        "Ghibli Style (easy)"
    ]
)

# ---- Function to apply filter ----
def apply_filter(img, filter_type):
    if filter_type == "Grayscale":
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif filter_type == "Blur":
        return cv2.GaussianBlur(img, (15, 15), 0)
    elif filter_type == "Edge Detection":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.Canny(gray, 100, 200)
    elif filter_type == "Invert Colors":
        return cv2.bitwise_not(img)
    elif filter_type == "Sepia":
        sepia_filter = np.array([[0.272, 0.534, 0.131],
                                 [0.349, 0.686, 0.168],
                                 [0.393, 0.769, 0.189]])
        sepia_img = cv2.transform(img, sepia_filter)
        return np.clip(sepia_img, 0, 255).astype(np.uint8)
    elif filter_type == "Sharpen":
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        return cv2.filter2D(img, -1, kernel)
    elif filter_type == "Pencil Sketch":
        gray, sketch = cv2.pencilSketch(img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
        return sketch
    elif filter_type == "Cartoonify":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(img, 9, 250, 250)
        return cv2.bitwise_and(color, color, mask=edges)
    elif filter_type == "Ghibli Style (easy)":
        color = cv2.bilateralFilter(img, 15, 80, 80)
        edges = cv2.Canny(color, 100, 200)
        edges = cv2.bitwise_not(edges)
        edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(color, 0.8, edges_colored, 0.2, 0)
    else:
        return img

# ---- Process image ----
if uploaded_file is not None:
    # Convert uploaded file to OpenCV format
    image = np.array(Image.open(uploaded_file).convert('RGB'))
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    if st.button("Apply Filter"):
        processed_img = apply_filter(image, filter_type)

        # Convert for display
        if len(processed_img.shape) == 2:
            st.image(processed_img, caption=f"Processed Image ({filter_type})", use_container_width=True)
        else:
            st.image(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB),
                     caption=f"Processed Image ({filter_type})", use_container_width=True)

        st.success(f"✅ Filter applied: {filter_type}")
