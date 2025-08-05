import streamlit as st
import pandas as pd
import numpy as np

from PIL import Image
import shutil
import os

from keras import saving
from keras import utils
import tensorflow as tf
from ultralytics import YOLO


yolo_path = '/Users/raky/Documents/M2 Health AI/Project/codev2/checkpoints/best.pt'
cnn_path = '/Users/raky/Documents/M2 Health AI/Project/codev2/checkpoints/cnn.keras'
yolo_result_path = '/Users/raky/Documents/M2 Health AI/Project/codev2/data/test_cnn'

st.set_page_config(page_title='Sickle Cell Prediction', layout="wide")

def centered_subheader(text):
    st.markdown(f"<h4 style='text-align: center;'>{text}</h4>", unsafe_allow_html=True)

#@st.cache_resource
def get_yolo_model(path):
    yolo_model = YOLO(path)
    return yolo_model

#@st.cache_resource
def get_cnn_model(path):
    cnn_model = saving.load_model(path)
    return cnn_model

def get_data(path):
    return utils.image_dataset_from_directory(
                path,
                labels="inferred",
                label_mode="int",
                batch_size=1,
                image_size=(80, 80),
                shuffle=False,
                interpolation="bilinear",
                verbose=True
            )   

def display_result(dataset, pred_labels = None):
    # Separate images by classes
    # Pred labels is for the CNN
    circular = []
    elongated = []
    other = []
    for i, (image, label) in enumerate(dataset.as_numpy_iterator()):
        img = tf.squeeze(image, axis=0).numpy().astype('uint8')
        match(pred_labels[i] if pred_labels is not None else int(label)):
            case 0 :
                circular.append(img)
            case 1 :
                elongated.append(img)
            case 2 :
                other.append(img)

    print(len(circular))
    
    # Display data with columns
    subcol1, subcol2, subcol3 = st.columns(3, border=True)
    with subcol1:
        centered_subheader('Circular')
        if circular:
            st.image(circular, clamp=True, width=80)
    with subcol2:
        centered_subheader('Elongated')
        if elongated:
            st.image(elongated, clamp=True, width=80)
    with subcol3:
        centered_subheader('Other')
        if other:
            st.image(other, clamp=True, width=80)


def infer_on_image():
    uploaded_img = st.session_state.get("uploaded_img")

    if uploaded_img is not None :
        yolo_model = get_yolo_model(yolo_path)
        cnn_model = get_cnn_model(cnn_path)

        img = Image.open(uploaded_img)

        # WITH YOLO
        results_yolo = yolo_model.predict(
            img, 
            conf = 0.5, 
        ) 
        yolo_result = results_yolo[0]
        if os.path.exists(yolo_result_path) and os.path.isdir(yolo_result_path):
            shutil.rmtree(yolo_result_path)
        yolo_result.save_crop(yolo_result_path)

        # WITH CNN
        yolo_result_data = get_data(yolo_result_path)
        cnn_result = cnn_model.predict(
            yolo_result_data,
            batch_size = 1,
            verbose = 2
        )
        y_cnn = cnn_result.argmax(axis=1)  # Get the index of the highest probability for each prediction

        # DISPLAY RESULTS
        prediction = 'POSITIVE' if 1 in y_cnn else 'NEGATIVE'
        centered_subheader(f'Sickle Cell Prediction : {prediction}')
        _, center, _ = st.columns(3)
        with center:
            st.image(yolo_result.plot(font_size=0.2, line_width=1), width=500)
        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            centered_subheader('Classification with YOLOV11')
            display_result(yolo_result_data)
        with col2:
            centered_subheader('Classification with CNN')
            display_result(yolo_result_data, y_cnn)


    else : 
        e =  FileNotFoundError('Please choose an image')
        st.warning(e)

uploaded_img = st.file_uploader('Choose an image', type=["jpg", "png"], key="uploaded_img", on_change = infer_on_image)

if uploaded_img is not None :
    infer_on_image()