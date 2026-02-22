import streamlit as st
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="GAN-Based MRI Augmentation | AD Detection",
    layout="wide"
)

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home"])

# -------------------------------
# HOME PAGE
# -------------------------------
if page == "Home":
    st.title("GAN-Based Synthetic MRI Augmentation")
    st.subheader("Early Detection of Alzheimer’s Disease (AD)")
    st.markdown("---")

    # -------------------------------
    # Introduction
    # -------------------------------
    st.markdown(
        """
        Welcome to this research demonstration of **GAN-based MRI augmentation**.  
        The project aims to explore **synthetic MRI generation** to improve early-stage AD detection, focusing particularly on **Cognitively Normal (CN) vs Early Mild Cognitive Impairment (EMCI)** classification.

        Early detection of AD is extremely challenging because structural brain changes are subtle at the EMCI stage.  
        GANs can help by generating realistic synthetic MRI slices, increasing dataset diversity, and supporting more robust machine learning models.
        """
    )

    # -------------------------------
    # Project Motivation
    # -------------------------------
    with st.expander("🔍 Motivation"):
        st.markdown(
            """
            - Detecting EMCI early is crucial for timely interventions.  
            - Traditional MRI analysis struggles with subtle and spatially distributed brain changes.  
            - Public datasets are limited and imbalanced, making deep learning models prone to overfitting.  
            - GAN-based augmentation offers a way to enrich training data while preserving neuroanatomical plausibility.
            """
        )

    # -------------------------------
    # How It Works
    # -------------------------------
    with st.expander("⚡ How This Demo Works"):
        st.markdown(
            """
            1. Upload a single MRI slice (PNG/JPG) on the **MRI Operations** page.  
            2. The system classifies the slice as **CN** or **EMCI** using a pre-trained ResNet18 model.  
            3. Optionally, generate a GAN-based synthetic MRI slice for visualization and data augmentation.  
            4. Observe classification confidence and explore potential patterns captured by GANs.
            """
        )

    # -------------------------------
    # Call to Action
    # -------------------------------
    st.markdown("---")
    st.info(
        "⚡ Navigate to the **'MRI Operations'** page from the sidebar to upload MRI slices, see classification results, "
        "and optionally generate GAN-augmented images. This is a research demo and not intended for clinical use."
    )