# pages/MRI_operations.py

import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import torchvision.models as models
import matplotlib.pyplot as plt
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# -------------------------------
# DEVICE
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# GENERATOR DEFINITION
# -------------------------------
class Generator(nn.Module):
    def __init__(self, z_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, x):
        return self.net(x)

# -------------------------------
# LOAD MODELS
# -------------------------------
@st.cache_resource
def load_classifier():
    model = models.resnet18(weights=None)  # new future-proof argument
    model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(
        torch.load("models/base_classifier.pth", map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()
    return model

@st.cache_resource
def load_generator():
    gen = Generator()
    gen.load_state_dict(
        torch.load("models/generator_final.pth", map_location=device, weights_only=True)
    )
    gen.to(device)
    gen.eval()
    return gen

classifier = load_classifier()
generator = load_generator()

# -------------------------------
# IMAGE TRANSFORMS
# -------------------------------
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# -------------------------------
# PAGE LAYOUT
# -------------------------------
st.title("MRI Operations | GAN Augmentation")
st.markdown(
    """
    Upload a real MRI slice to see:
    - Classification result immediately
    - Optionally generate a GAN-based synthetic MRI side by side
    - Image statistics (mean, std, histogram)
    """
)
st.divider()

# Sidebar upload
uploaded_file = st.sidebar.file_uploader(
    "Upload MRI Slice (PNG/JPG)", type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    # ------------------------
    # Convert to grayscale & preprocess
    # ------------------------
    image = Image.open(uploaded_file).convert("L")
    input_tensor = transform(image).unsqueeze(0).to(device)

    # ------------------------
    # Classification (immediate)
    # ------------------------
    with torch.no_grad():
        outputs = classifier(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    class_names = ["CN", "EMCI"]

    # ------------------------
    # Optional GAN Generation
    # ------------------------
    generate_gan = st.checkbox("Generate GAN Synthetic MRI")
    if generate_gan:
        noise = torch.randn(1, 128, 1, 1).to(device)
        with torch.no_grad():
            fake = generator(noise)
        fake_img = fake.squeeze().cpu().numpy()
        display_fake = (fake_img + 1) / 2  # convert [-1,1] -> [0,1]

    # ------------------------
    # Layout Columns
    # ------------------------
    if generate_gan:
        col1, col2, col3 = st.columns([4, 4, 3])
        with col1:
            st.subheader("Original MRI")
            st.image(image, width='stretch')
        with col2:
            st.subheader("GAN-Generated MRI")
            st.image(display_fake, clamp=True, width='stretch')
        with col3:
            st.subheader("Classification Result")
            st.metric("Predicted Class", class_names[predicted.item()])
            st.metric("Confidence", f"{confidence.item()*100:.2f}%")
    else:
        col1, col2 = st.columns([4, 3])
        with col1:
            st.subheader("Original MRI")
            st.image(image, width='stretch')
        with col2:
            st.subheader("Classification Result")
            st.metric("Predicted Class", class_names[predicted.item()])
            st.metric("Confidence", f"{confidence.item()*100:.2f}%")

    st.divider()

    # ------------------------
    # Image Statistics
    # ------------------------
    st.subheader("Image Statistics")
    img_array = np.array(image)
    mean_val = img_array.mean()
    std_val = img_array.std()
    st.markdown(f"- Mean Intensity: {mean_val:.2f}")
    st.markdown(f"- Standard Deviation: {std_val:.2f}")

    # Histogram
    fig, ax = plt.subplots()
    ax.hist(img_array.flatten(), bins=50, color='skyblue', edgecolor='black')
    ax.set_title("Pixel Intensity Histogram")
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Count")
    st.pyplot(fig)

    st.divider()

    # ------------------------
    # Research Context
    # ------------------------
    st.subheader("Research Context")
    st.markdown(
        """
        - **Dataset:** Alzheimer’s Disease Neuroimaging Initiative (ADNI)  
        - **Imaging:** T1-weighted MRI (MPRAGE)  
        - **Task:** CN vs EMCI  
        - **Motivation:** GAN-based augmentation for early-stage detection  

        ⚠️ *For research demonstration only — not for clinical use.*
        """
    )