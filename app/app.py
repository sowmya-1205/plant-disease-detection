import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import json
import os
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="centered"
)

# ── Paths — adjust if your folder structure is different ─────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(BASE_DIR, '..', 'model', 'mobilenetv2_best.pth')
CLASSES_PATH  = os.path.join(BASE_DIR, '..', 'model', 'class_names.json')
TREATMENT_PATH= os.path.join(BASE_DIR, 'treatment_db.json')

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'DM Serif Display', serif !important;
    }
    .main { background-color: #f7faf7; }

    .result-box {
        background: white;
        border-radius: 16px;
        padding: 24px 28px;
        margin: 16px 0;
        border: 1px solid #e0ede0;
        box-shadow: 0 2px 12px rgba(0,0,0,0.05);
    }
    .disease-name {
        font-family: 'DM Serif Display', serif;
        font-size: 26px;
        color: #1a3a1a;
        margin: 0 0 4px;
    }
    .confidence-bar-bg {
        background: #e8f5e8;
        border-radius: 8px;
        height: 10px;
        margin: 8px 0 4px;
    }
    .badge {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 500;
        margin: 4px 0;
    }
    .badge-none     { background: #e8f5e8; color: #2d6a2d; }
    .badge-mild     { background: #fff8e1; color: #8a6000; }
    .badge-moderate { background: #fff3e0; color: #bf5a00; }
    .badge-severe   { background: #fdecea; color: #b71c1c; }
    .badge-unknown  { background: #f0f0f0; color: #555; }
    .treatment-text {
        font-size: 14px;
        color: #444;
        line-height: 1.7;
        margin-top: 10px;
        padding: 12px 16px;
        background: #f7faf7;
        border-left: 3px solid #4caf50;
        border-radius: 0 8px 8px 0;
    }
    .warning-box {
        background: #fff8e1;
        border: 1px solid #ffe082;
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 14px;
        color: #7a5c00;
        margin-top: 12px;
    }
    .footer {
        text-align: center;
        font-size: 12px;
        color: #999;
        margin-top: 40px;
        padding-top: 20px;
        border-top: 1px solid #e0ede0;
    }
</style>
""", unsafe_allow_html=True)

# ── Load resources ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open(CLASSES_PATH) as f:
        class_names = json.load(f)
    num_classes = len(class_names)

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    return model, class_names

@st.cache_data
def load_treatment_db():
    with open(TREATMENT_PATH) as f:
        return json.load(f)

# ── Transforms ────────────────────────────────────────────────────────────────
val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ── Severity badge helper ─────────────────────────────────────────────────────
def severity_badge(severity):
    cls_map = {
        'None':     'badge-none',
        'Mild':     'badge-mild',
        'Moderate': 'badge-moderate',
        'Severe':   'badge-severe',
    }
    cls = cls_map.get(severity, 'badge-unknown')
    return f'<span class="badge {cls}">⚠ Severity: {severity}</span>'

# ── Prediction + Grad-CAM ─────────────────────────────────────────────────────
def predict(image: Image.Image, model, class_names):
    raw_np = np.array(image.resize((224, 224))) / 255.0
    tensor = val_transforms(image).unsqueeze(0)

    # Unfreeze for Grad-CAM
    for param in model.parameters():
        param.requires_grad = True

    model.eval()
    out   = model(tensor)
    probs = torch.softmax(out, dim=1)
    conf, pred_idx = probs.max(dim=1)

    pred_class = class_names[pred_idx.item()]
    confidence = conf.item() * 100

    # Grad-CAM
    target_layer = model.features[18][0]
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        targets       = [ClassifierOutputTarget(pred_idx.item())]
        grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]

    cam_image = show_cam_on_image(
        raw_np.astype(np.float32), grayscale_cam, use_rgb=True
    )

    # Refreeze
    for param in model.features.parameters():
        param.requires_grad = False

    return pred_class, confidence, cam_image

# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("# 🌿 Plant Disease Detector")
st.markdown("Upload a leaf photo to instantly identify the disease, see where it is on the leaf, and get treatment advice.")
st.markdown("---")

# Load model
with st.spinner("Loading model..."):
    model, class_names = load_model()
    treatment_db       = load_treatment_db()

# Upload
uploaded = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"],
    help="Take a clear photo of a single leaf in good lighting"
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")

    with st.spinner("Analysing leaf..."):
        pred_class, confidence, cam_image = predict(image, model, class_names)

    # Get treatment info
    info = treatment_db.get(pred_class, {
        "severity": "Unknown",
        "treatment": "Consult a local agricultural expert."
    })
    severity  = info["severity"]
    treatment = info["treatment"]

    # Display
    col1, col2 = st.columns(2)
    with col1:
        st.image(image,     caption="Original leaf",       use_column_width=True)
    with col2:
        st.image(cam_image, caption="Grad-CAM — disease focus area", use_column_width=True)

    st.markdown("---")

    # Format disease name nicely
    display_name = pred_class.replace("___", " — ").replace("_", " ")

    # Result box
    st.markdown(f"""
    <div class="result-box">
        <p class="disease-name">{display_name}</p>
        {severity_badge(severity)}
        <div class="confidence-bar-bg">
            <div style="width:{confidence:.1f}%; background:#4caf50; height:10px; border-radius:8px;"></div>
        </div>
        <p style="font-size:13px; color:#666; margin:0;">Confidence: <strong>{confidence:.1f}%</strong></p>
        <div class="treatment-text">
            <strong>Recommended action:</strong><br>{treatment}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Low confidence warning
    if confidence < 70:
        st.markdown("""
        <div class="warning-box">
            ⚠️ <strong>Low confidence prediction.</strong>
            Please take a clearer photo in better lighting, or consult a local agricultural expert.
        </div>
        """, unsafe_allow_html=True)

    # Raw class name for reference
    with st.expander("Technical details"):
        st.write(f"**Raw class name:** `{pred_class}`")
        st.write(f"**Confidence:** `{confidence:.2f}%`")
        st.write(f"**Model:** MobileNetV2 — trained on PlantVillage dataset (38 classes)")
        st.write(f"**Paper:** Mohanty et al. 2016 — arXiv:1604.03169")

st.markdown("""
<div class="footer">
    Plant Disease Detector · Based on Mohanty et al. 2016 ·
    Model: MobileNetV2 · Dataset: PlantVillage (38 classes) · Accuracy: 94.38%
</div>
""", unsafe_allow_html=True)