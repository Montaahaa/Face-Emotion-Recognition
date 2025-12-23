import streamlit as st
from deepface import DeepFace
from PIL import Image
import numpy as np
import cv2
import time

st.set_page_config(page_title="Face Emotion Recognition", layout="centered")
st.title("Face Emotion Recognition App")

# Image Upload Section

st.header("Upload an Image")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file)
    img_array = np.array(img)

    st.image(img, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Analyzing..."):
        try:
            result = DeepFace.analyze(img_array, actions=['emotion'], enforce_detection=False)
            emotion = result[0]['dominant_emotion']
            st.success(f"Detected Emotion: {emotion}")
        except Exception as e:
            st.error(f"Error: {e}")


# Webcam Section

st.header("Use Webcam for Real-Time Detection")

start_webcam = st.button("Start Webcam")
stop_webcam = st.button("Stop Webcam")

# Placeholder for live webcam feed
placeholder = st.empty()

# Only run webcam loop if Start button is pressed
if start_webcam:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot access webcam")
    else:
        st.info("Press Stop Webcam to exit")
        while True:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to grab frame")
                break

            try:
                result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
                emotion = result[0]['dominant_emotion']
                # Show emotion on frame
                cv2.putText(frame, emotion, (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 0), 2)
            except:
                pass

            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            placeholder.image(frame_rgb, channels="RGB")

            # Stop button check
            if stop_webcam:
                break

            time.sleep(0.05)  # control FPS

        cap.release()
        cv2.destroyAllWindows()
        placeholder.empty()  
