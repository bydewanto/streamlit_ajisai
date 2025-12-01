import streamlit as st
from PIL import Image
import torch
import joblib
import numpy as np

from utils.transforms import preprocess_image
from utils.model_loader import load_encoder, load_classifier

st.set_page_config(page_title="Ajisai - Leaf Disease Classifier", layout="centered")

st.title("🌿 Ajisai: Self-Supervised Leaf Disease Classifier")

# Load models once (cached)
@st.cache_resource
def load_all_models():
    encoder = load_encoder("models/ajisai_encoder.pth")
    clf = load_classifier("models/logreg.pkl")
    return encoder, clf

encoder, clf = load_all_models()

uploaded = st.file_uploader("Upload leaf image", type=["jpg", "png", "jpeg"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Processing with Ajisai encoder..."):
        x = preprocess_image(img)          # (1, 3, H, W)
        with torch.no_grad():
            feat = encoder(x).cpu().numpy()  # (1, feature_dim)

        pred = clf.predict(feat)[0]
        prob = clf.predict_proba(feat)[0].max()

    st.subheader("Prediction Result")
    st.write(f"**Class:** {pred}")
    st.write(f"**Confidence:** {prob:.2f}")
