import streamlit as st
import numpy as np, tensorflow as tf
from PIL import Image

NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("brain_model.keras")

def brain_tab():
    file = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png"])
    if file is None:
        return
    img = np.array(Image.open(file).convert("RGB"))
    img = tf.image.resize(img, (224, 224)).numpy()
    model = load_model()
    grad_model = tf.keras.Model(model.input, [model.get_layer("top_activation").output, model.output])

    with tf.GradientTape() as tape:
        conv, preds = grad_model(img[None], training=False)
        i = int(tf.argmax(preds[0]))
        score = preds[:, i]
    weights = tf.reduce_mean(tape.gradient(score, conv), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    heat = tf.image.resize(cam[..., None], (224, 224)).numpy()
    overlay = img * (1 - 0.5 * heat) + np.array([255, 0, 0]) * 0.5 * heat

    conf = float(preds[0][i])
    label = "no tumor detected" if NAMES[i] == "notumor" else f"a possible {NAMES[i]} tumor"
    st.session_state.setdefault("results", {})["Brain MRI"] = f"model predicts {label}, score {conf:.0%}"
    st.subheader(f"Prediction: {NAMES[i]} (model score {conf:.0%})")
    if conf < 0.7:
        st.warning("The model is unsure about this image.")
    left, right = st.columns(2)
    left.image(img.astype("uint8"), caption="Uploaded scan")
    right.image(overlay.astype("uint8"), caption="Grad-CAM: areas behind the prediction")
    st.caption("Not a diagnosis. A 'notumor' result does not rule out a tumor.")