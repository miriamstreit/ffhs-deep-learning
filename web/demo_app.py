import cv2
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from tensorflow import keras
import time

model = YOLO('yolov8n-pose.pt')

# not sure if this is the correct order
expression_list = ['Anger', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
expression_emojis = ['😠', '🤢', '😱', '😄', '😐', '😢', '😲']

hagrid_list = ["Call", "Dislike", "Like", "Peace", "Rock"]
hagrid_emotes = ["🤙", "👎", "👍", "✌🏻", "🤘"]

def capture_webcam():
    cap = cv2.VideoCapture(0)
    frame_placeholder = st.empty()
    emoji = st.empty()

    frame_count = 0  # Add a frame counter

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            st.write("Video Capture Ended")
            break

        frame_count += 1
        if frame_count % 10 != 0:
            continue

        results = model(source=frame, save=False)

        (face_expression_text, face_expression_emoji, hagrid_predict) = predict_face(frame)

        results[0].names[0] = face_expression_text + " " + str(hagrid_predict)
        #results[0].names[1] = face_expression_emoji
        emoji.write(face_expression_emoji + " " + str(hagrid_predict))

        #print("probs:", results[0].probs)
        # results[0].boxes = None

        annoted_image = results[0].plot()

        frame = cv2.cvtColor(np.array(annoted_image), cv2.COLOR_RGB2BGR)

        frame_placeholder.image(frame,channels="RGB")

        #clean console
        print("\033[H\033[J")

    cap.release()
    cv2.destroyAllWindows()

def predict_face(frame):
    model = keras.models.load_model('./models/model_optimal.h5')
    model.load_weights('./models/model_weights.h5')

    # load hagrid model using a .zip file
    hagrid_model = tf.keras.models.load_model('./models/hagrid/new_model_hagrid_reduced_5p_202312081729.tf')
    hagrid_model.load_weights('./models/hagrid/hagrid_new_weights/new_weights_hagrid_reduced_5p_202312081729.tf')

    # resize image to shape=(None, 48, 48, 1) and grayscale and image resclae 1 / 255.0
    fer_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fer_frame = cv2.resize(fer_frame, (48, 48))
    fer_frame = np.expand_dims(fer_frame, axis=-1)
    fer_frame = fer_frame / 255.0

    # face_expression_predict = model.predict(np.array([fer_frame]))
    face_expression_predict = 1
    expression_text = expression_list[np.argmax(face_expression_predict)]
    expression_emoji = expression_emojis[np.argmax(face_expression_predict)]

    # predict hagrid
    resized_input = cv2.resize(frame, (128, 128))
    expanded_input = np.expand_dims(resized_input, axis=0)
    hagrid_predict = hagrid_model.predict(expanded_input)

    # return expression with confidence
    return expression_text,  expression_emoji, hagrid_list[np.argmax(hagrid_predict)]

def main():
    st.title("SentAIment App")
    st.text("Pose Estimation Projekt im Rahmen des Moduls Deep Learning")
    st.text("von: James, Miriam und Nico")

    st.markdown("---")

    capture_webcam()

if __name__ == '__main__':
    main()