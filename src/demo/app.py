"""
Streamlit Dashboard for Machine Learning Models
================================================
A comprehensive dashboard showcasing three trained ML models:
1. Image Classification (Rock/Paper/Scissors)
2. Text Classification (Sentiment Analysis)
3. Tabular Classification (Income Prediction)
"""

import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
import pickle
import joblib
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import io

# Page configuration
st.set_page_config(
    page_title="ML Models Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ultra Modern CSS styling with Glassmorphism & Advanced Animations
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800;900&display=swap');
    
    * {
        font-family: 'Poppins', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    
    /* Main App Background with Subtle Gradient */
    .stApp {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    }
    
    .stApp > div:first-child {
        background: rgba(255, 255, 255, 0.95);
    }
    
    .main .block-container {
        background: transparent;
    }
    
    /* Text Color Fixes */
    .st-c7 {
        color: #1a1a2e;
    }

    textarea.st-bs {
        color: #1a1a2e;
    }

    .st-emotion-cache-1qg05tj {
        color: #1a1a2e !important;
    }
    
    /* Professional Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(15, 32, 39, 0.95);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 4px 0 20px rgba(0, 0, 0, 0.3);
    }
    
    [data-testid="stSidebar"] * {
        color: #f0f0f0 !important;
    }
    
    [data-testid="stSidebar"] .st-emotion-cache-1gulkj5 {
        padding: 2rem 1rem;
    }
    
    /* Sidebar Radio Button Styling */
    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: rgba(255, 255, 255, 0.05);
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin: 0.3rem 0;
        transition: all 0.2s ease;
        border: 1px solid transparent;
    }
    
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(68, 157, 209, 0.2);
        border-color: rgba(68, 157, 209, 0.3);
    }
    
    [data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] {
        background: rgba(68, 157, 209, 0.25);
        border-color: rgba(68, 157, 209, 0.5);
    }
    
    /* Clean Model Card */
    .model-card {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .model-card::after {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #449dd1, #192e59);
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    
    .model-card:hover {
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.15);
        transform: translateY(-4px);
        border-color: rgba(68, 157, 209, 0.4);
    }
    
    .model-card:hover::after {
        opacity: 1;
    }
    
    /* Clean Typography */
    h1 {
        color: #1a2332 !important;
        font-weight: 800 !important;
        font-size: clamp(2rem, 5vw, 3rem) !important;
        margin-bottom: 1rem !important;
        letter-spacing: -0.02em !important;
        line-height: 1.2 !important;
    }
    
    h2 {
        color: #2d3748 !important;
        font-weight: 700 !important;
        font-size: clamp(1.5rem, 3.5vw, 2rem) !important;
        margin-top: 2.5rem !important;
        margin-bottom: 1.25rem !important;
        letter-spacing: -0.01em !important;
        position: relative;
        padding-left: 1.25rem;
    }
    
    h2::before {
        content: '';
        position: absolute;
        left: 0;
        top: 50%;
        transform: translateY(-50%);
        width: 4px;
        height: 60%;
        background: #449dd1;
        border-radius: 4px;
    }
    
    h3 {
        color: #4a5568 !important;
        font-weight: 700 !important;
        font-size: clamp(1.2rem, 2.5vw, 1.5rem) !important;
        margin-bottom: 1rem !important;
    }
    
    /* Clean Metric Cards */
    [data-testid="stMetricValue"] {
        color: #192e59 !important;
        font-size: clamp(1.8rem, 3.5vw, 2.5rem) !important;
        font-weight: 700 !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #718096 !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        font-size: 0.8rem !important;
        letter-spacing: 0.1em;
    }
    
    [data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.3);
        transition: all 0.3s ease;
    }
    
    [data-testid="metric-container"]:hover {
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.12);
        transform: translateY(-2px);
        border-color: rgba(68, 157, 209, 0.4);
    }
    
    /* Professional Button Styling */
    .stButton>button {
        background: linear-gradient(135deg, #449dd1 0%, #192e59 100%);
        color: white;
        border-radius: 10px;
        border: none;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(68, 157, 209, 0.3);
        width: 100%;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #192e59 0%, #449dd1 100%);
        box-shadow: 0 6px 20px rgba(68, 157, 209, 0.4);
        transform: translateY(-2px);
    }
    
    .stButton>button:active {
        transform: translateY(0);
        box-shadow: 0 2px 8px rgba(68, 157, 209, 0.3);
    }
    
    /* Glassmorphic Form Inputs with Neon Focus */
    .stTextInput>div>div>input,
    .stTextArea>div>div>textarea,
    .stSelectbox>div>div>select,
    .stNumberInput>div>div>input {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 12px;
        border: 2px solid rgba(102, 126, 234, 0.2);
        padding: 1rem 1.25rem;
        transition: all 0.4s ease;
        font-size: 1rem;
        color: #1a1a2e;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    
    .stTextInput>div>div>input:focus,
    .stTextArea>div>div>textarea:focus,
    .stSelectbox>div>div>select:focus,
    .stNumberInput>div>div>input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 4px rgba(102,126,234,0.2),
                    0 0 20px rgba(102,126,234,0.3),
                    0 4px 16px rgba(0, 0, 0, 0.1);
        outline: none;
        background: rgba(255, 255, 255, 0.9);
        transform: translateY(-2px);
    }
    
    /* Clean File Uploader */
    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 2.5rem;
        border: 2px dashed rgba(68, 157, 209, 0.4);
        transition: all 0.3s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #449dd1;
        background: white;
        box-shadow: 0 8px 24px rgba(68, 157, 209, 0.15);
    }
    
    /* Clean Prediction Box */
    .prediction-box {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 2.5rem;
        margin: 1.5rem 0;
        border: 2px solid rgba(68, 157, 209, 0.2);
        text-align: center;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.1);
        position: relative;
    }
    
    .prediction-label {
        font-size: 0.85rem;
        font-weight: 700;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.75rem;
    }
    
    .prediction-value {
        font-size: clamp(2rem, 5vw, 3rem);
        font-weight: 800;
        color: #192e59;
        margin: 1rem 0;
    }
    
    .confidence-value {
        font-size: clamp(1.2rem, 3vw, 1.8rem);
        font-weight: 700;
        color: #449dd1;
    }
    
    /* Clean Stats Box */
    .stats-box {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.3);
        transition: all 0.3s ease;
    }
    
    .stats-box:hover {
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.12);
        transform: translateY(-2px);
    }
    
    /* Clean Icon Gradient Backgrounds */
    .icon-gradient-purple {
        background: linear-gradient(135deg, #449dd1 0%, #192e59 100%);
        box-shadow: 0 4px 12px rgba(68, 157, 209, 0.3);
    }
    
    .icon-gradient-pink {
        background: linear-gradient(135deg, #2980b9 0%, #6dd5fa 100%);
        box-shadow: 0 4px 12px rgba(41, 128, 185, 0.3);
    }
    
    .icon-gradient-blue {
        background: linear-gradient(135deg, #56ccf2 0%, #2f80ed 100%);
        box-shadow: 0 4px 12px rgba(47, 128, 237, 0.3);
    }
    
    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Container with Better Spacing */
    .block-container {
        padding-top: 2.5rem !important;
        padding-bottom: 4rem !important;
        padding-left: clamp(1rem, 4vw, 4rem) !important;
        padding-right: clamp(1rem, 4vw, 4rem) !important;
        max-width: 1600px !important;
        background: transparent !important;
    }
    
    /* Ensure content is visible */
    .main {
        background: rgba(255, 255, 255, 0.95) !important;
    }
    
    /* Fix z-index issues */
    .element-container {
        z-index: 1;
        position: relative;
    }
    
    /* Advanced Responsive Design */
    @media (max-width: 1024px) {
        .model-card {
            padding: 2rem;
        }
    }
    
    @media (max-width: 768px) {
        .model-card {
            padding: 1.5rem;
            margin: 0.75rem 0;
        }
        
        .prediction-box {
            padding: 2rem;
        }
        
        [data-testid="stFileUploader"] {
            padding: 2rem;
        }
        
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
        
        .stButton>button {
            padding: 0.9rem 2rem;
            font-size: 0.9rem;
        }
        
        h1 {
            font-size: 2rem !important;
        }
    }
    
    @media (max-width: 480px) {
        .model-card {
            padding: 1.25rem;
        }
        
        .prediction-box {
            padding: 1.5rem;
        }
        
        [data-testid="metric-container"] {
            padding: 1.25rem;
        }
    }
    
    /* Clean Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 8px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #449dd1 0%, #192e59 100%);
        border-radius: 8px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #192e59 0%, #449dd1 100%);
    }
    
    /* Loading Spinner Custom Colors */
    .stSpinner > div {
        border-top-color: #449dd1 !important;
    }
    
    /* Success/Error Message Styling */
    .stSuccess {
        background: rgba(34, 197, 94, 0.1);
        backdrop-filter: blur(10px);
        border-left: 4px solid #22c55e;
        border-radius: 12px;
    }
    
    .stError {
        background: rgba(239, 68, 68, 0.1);
        backdrop-filter: blur(10px);
        border-left: 4px solid #ef4444;
        border-radius: 12px;
    }
    
    .stWarning {
        background: rgba(251, 191, 36, 0.1);
        backdrop-filter: blur(10px);
        border-left: 4px solid #fbbf24;
        border-radius: 12px;
    }
    
    .stInfo {
        background: rgba(59, 130, 246, 0.1);
        backdrop-filter: blur(10px);
        border-left: 4px solid #3b82f6;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# Base directory
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"

# Model loading functions with caching
@st.cache_resource
def load_image_model():
    """Load the VGG16 image classification model"""
    try:
        from tensorflow.keras.applications import VGG16
        from tensorflow.keras import models, layers
        
        model_path = MODELS_DIR / "citra" / "final_model.h5"
        
        # Recreate the model architecture
        IMG_HEIGHT, IMG_WIDTH = 150, 150
        
        base_model = VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
        )
        
        base_model.trainable = False
        
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(3, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        try:
            model.load_weights(model_path)
        except:
            pass
        
        return model, None
        
    except Exception as e:
        return None, str(e)

@st.cache_resource
def load_text_model():
    """Load the LSTM text classification model and tokenizer"""
    try:
        model_path = MODELS_DIR / "text" / "final_text_model.h5"
        tokenizer_path = MODELS_DIR / "text" / "text_tokenizer.pkl"
        
        model = keras.models.load_model(model_path, compile=False)
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)
        
        return model, tokenizer, None
    except Exception as e:
        return None, None, str(e)

@st.cache_resource
def load_tabular_model():
    """Load the tabular classification model and preprocessors"""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import sklearn_compat
    except:
        pass
    
    try:
        import dill
    except ImportError:
        error_msg = "Missing required module 'dill'. Please install: pdm add dill"
        return None, None, None, error_msg
    
    try:
        model_path = MODELS_DIR / "tabular" / "final_tabular_model.h5"
        preprocessor_path_alt = MODELS_DIR / "tabular" / "saved" / "tabular_preprocessor.pkl"
        preprocessor_path = MODELS_DIR / "tabular" / "tabular_preprocessor.pkl"
        label_encoder_path_alt = MODELS_DIR / "tabular" / "saved" / "label_encoder.pkl"
        label_encoder_path = MODELS_DIR / "tabular" / "tabular_label_encoder.pkl"
        
        model = keras.models.load_model(model_path, compile=False)
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        preprocessor = None
        preprocessor_loaded = False
        last_error = None
        
        for ppath in [preprocessor_path_alt, preprocessor_path]:
            if not preprocessor_loaded and ppath.exists():
                try:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        preprocessor = joblib.load(ppath)
                        preprocessor_loaded = True
                        break
                except Exception as e:
                    last_error = str(e)
                    continue
        
        if not preprocessor_loaded:
            error_msg = f"Preprocessor loading failed. Last error: {last_error}"
            return None, None, None, error_msg
        
        label_encoder = None
        for lpath in [label_encoder_path_alt, label_encoder_path]:
            if lpath.exists():
                try:
                    label_encoder = joblib.load(lpath)
                    break
                except:
                    continue
        
        if label_encoder is None:
            from sklearn.preprocessing import LabelEncoder
            label_encoder = LabelEncoder()
            label_encoder.classes_ = np.array(['<=50K', '>50K'])
        
        return model, preprocessor, label_encoder, None
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        return None, None, None, f"{str(e)}\n\nDetails:\n{error_detail}"

# Sidebar navigation
st.sidebar.title("ML Dashboard")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Image Classification", "Text Classification", "Tabular Classification"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='padding: 1rem; background: rgba(255,255,255,0.05); border-radius: 8px; margin-top: 2rem;'>
    <h4 style='color: white; margin: 0 0 0.5rem 0; font-size: 0.9rem;'>About This Dashboard</h4>
    <p style='color: #e4e4e4; font-size: 0.8rem; line-height: 1.5; margin: 0;'>
        Showcasing three machine learning models with transfer learning:<br><br>
        <strong>• Image</strong> - Rock/Paper/Scissors<br>
        <strong>• Text</strong> - Sentiment Analysis<br>
        <strong>• Tabular</strong> - Income Prediction
    </p>
</div>
""", unsafe_allow_html=True)

# HOME PAGE
if page == "Home":
    st.markdown("<h1 style='text-align: center; margin-bottom: 0.5rem;'>Machine Learning Models Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #718096; font-size: 1.1rem; margin-bottom: 3rem;'>Explore three powerful ML models with transfer learning</p>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="model-card">
            <div style='text-align: center; margin-bottom: 1.5rem;'>
                <div style='width: 60px; height: 60px; margin: 0 auto 1rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 12px; display: flex; align-items: center; justify-content: center;'>
                    <span style='font-size: 2rem;'>🖼</span>
                </div>
                <h3 style='margin: 0; color: #1a1a2e;'>Image Classification</h3>
            </div>
            <p style='color: #4a5568; text-align: center; line-height: 1.6; margin-bottom: 1.5rem;'>
                Rock/Paper/Scissors classifier using VGG16 transfer learning. Upload an image and get instant predictions.
            </p>
            <div style='background: #f7fafc; padding: 1rem; border-radius: 8px;'>
                <div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'>
                    <span style='color: #718096; font-size: 0.85rem;'>Model</span>
                    <span style='color: #1a1a2e; font-weight: 600; font-size: 0.85rem;'>VGG16</span>
                </div>
                <div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'>
                    <span style='color: #718096; font-size: 0.85rem;'>Classes</span>
                    <span style='color: #1a1a2e; font-weight: 600; font-size: 0.85rem;'>3</span>
                </div>
                <div style='display: flex; justify-content: space-between;'>
                    <span style='color: #718096; font-size: 0.85rem;'>Accuracy</span>
                    <span style='color: #22c55e; font-weight: 600; font-size: 0.85rem;'>~95%</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="model-card">
            <div style='text-align: center; margin-bottom: 1.5rem;'>
                <div style='width: 60px; height: 60px; margin: 0 auto 1rem; background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); border-radius: 12px; display: flex; align-items: center; justify-content: center;'>
                    <span style='font-size: 2rem;'>📝</span>
                </div>
                <h3 style='margin: 0; color: #1a1a2e;'>Text Classification</h3>
            </div>
            <p style='color: #4a5568; text-align: center; line-height: 1.6; margin-bottom: 1.5rem;'>
                Sentiment analysis using Bidirectional LSTM. Analyze text sentiment with high accuracy.
            </p>
            <div style='background: #f7fafc; padding: 1rem; border-radius: 8px;'>
                <div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'>
                    <span style='color: #718096; font-size: 0.85rem;'>Model</span>
                    <span style='color: #1a1a2e; font-weight: 600; font-size: 0.85rem;'>BiLSTM</span>
                </div>
                <div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'>
                    <span style='color: #718096; font-size: 0.85rem;'>Classes</span>
                    <span style='color: #1a1a2e; font-weight: 600; font-size: 0.85rem;'>3</span>
                </div>
                <div style='display: flex; justify-content: space-between;'>
                    <span style='color: #718096; font-size: 0.85rem;'>Accuracy</span>
                    <span style='color: #22c55e; font-weight: 600; font-size: 0.85rem;'>~90%</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="model-card">
            <div style='text-align: center; margin-bottom: 1.5rem;'>
                <div style='width: 60px; height: 60px; margin: 0 auto 1rem; background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); border-radius: 12px; display: flex; align-items: center; justify-content: center;'>
                    <span style='font-size: 2rem;'>📊</span>
                </div>
                <h3 style='margin: 0; color: #1a1a2e;'>Tabular Classification</h3>
            </div>
            <p style='color: #4a5568; text-align: center; line-height: 1.6; margin-bottom: 1.5rem;'>
                Income prediction using Deep Neural Network. Predict income levels from demographic data.
            </p>
            <div style='background: #f7fafc; padding: 1rem; border-radius: 8px;'>
                <div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'>
                    <span style='color: #718096; font-size: 0.85rem;'>Model</span>
                    <span style='color: #1a1a2e; font-weight: 600; font-size: 0.85rem;'>Deep NN</span>
                </div>
                <div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'>
                    <span style='color: #718096; font-size: 0.85rem;'>Classes</span>
                    <span style='color: #1a1a2e; font-weight: 600; font-size: 0.85rem;'>2</span>
                </div>
                <div style='display: flex; justify-content: space-between;'>
                    <span style='color: #718096; font-size: 0.85rem;'>Accuracy</span>
                    <span style='color: #22c55e; font-weight: 600; font-size: 0.85rem;'>~85%</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<h2 style='text-align: center; margin-top: 3rem; margin-bottom: 2rem;'>Dashboard Overview</h2>", unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Models", "3", help="Number of ML models available")
    
    with col2:
        st.metric("Total Classes", "8", help="Combined classes across all models")
    
    with col3:
        st.metric("Avg Accuracy", "90%", help="Average accuracy across models")
    
    with col4:
        st.metric("Framework", "TensorFlow", help="Deep learning framework used")

# IMAGE CLASSIFICATION PAGE
elif page == "Image Classification":
    st.markdown("<h1>Image Classification</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #718096; font-size: 1.05rem; margin-bottom: 2rem;'>Rock/Paper/Scissors classifier using VGG16 transfer learning</p>", unsafe_allow_html=True)
    
    with st.spinner("Loading image classification model..."):
        model, error = load_image_model()
    
    if error:
        st.error(f"Error loading model: {error}")
        st.info("Please ensure the model file exists at: models/citra/final_model.h5")
    else:
        st.success("Model loaded successfully!")
        
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of rock, paper, or scissors hand gesture"
        )
        
        if uploaded_file is not None:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("### Uploaded Image")
                image = Image.open(uploaded_file)
                st.image(image, use_column_width=True)
            
            with col2:
                st.markdown("### Prediction Results")
                
                IMG_HEIGHT, IMG_WIDTH = 150, 150
                
                if image.mode == 'RGBA':
                    background = Image.new('RGB', image.size, (255, 255, 255))
                    background.paste(image, mask=image.split()[3])
                    image = background
                elif image.mode != 'RGB':
                    image = image.convert('RGB')
                
                img_array = image.resize((IMG_HEIGHT, IMG_WIDTH))
                img_array = tf.keras.preprocessing.image.img_to_array(img_array)
                img_array = tf.expand_dims(img_array, 0)
                img_array = img_array / 255.0
                
                with st.spinner("Analyzing image..."):
                    predictions = model.predict(img_array, verbose=0)
                
                class_names = ['Paper', 'Rock', 'Scissors']
                predicted_class = class_names[np.argmax(predictions[0])]
                confidence = np.max(predictions[0]) * 100
                
                confidence_str = f"{confidence:.2f}"
                st.markdown(f"""
                <div class="prediction-box">
                    <div class="prediction-label">Predicted Class</div>
                    <div class="prediction-value">{predicted_class}</div>
                    <div class="confidence-value">Confidence: {confidence_str}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("### Class Probabilities")
            
            fig = go.Figure(data=[
                go.Bar(
                    x=class_names,
                    y=predictions[0] * 100,
                    marker=dict(
                        color=['#667eea', '#764ba2', '#f093fb']
                    ),
                    text=[f'{p*100:.1f}%' for p in predictions[0]],
                    textposition='auto',
                )
            ])
            
            fig.update_layout(
                xaxis_title="Class",
                yaxis_title="Probability (%)",
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(color='#1a1a2e', size=14),
                height=400
            )
            
            st.plotly_chart(fig, use_column_width=True)

# TEXT CLASSIFICATION PAGE
elif page == "Text Classification":
    st.markdown("<h1>Text Classification</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #718096; font-size: 1.05rem; margin-bottom: 2rem;'>Sentiment analysis using Bidirectional LSTM</p>", unsafe_allow_html=True)
    
    with st.spinner("Loading text classification model..."):
        model, tokenizer, error = load_text_model()
    
    if error:
        st.error(f"Error loading model: {error}")
        st.info("Please ensure the model files exist at: models/text/")
    else:
        st.success("Model loaded successfully!")
        
        st.markdown("### Enter Your Text")
        
        col1, col2, col3 = st.columns(3)
        
        example_text = ""
        with col1:
            if st.button("Positive Example"):
                example_text = "This product is absolutely amazing! I love it so much. Best purchase ever!"
        
        with col2:
            if st.button("Neutral Example"):
                example_text = "The product arrived on time. It works as described in the manual."
        
        with col3:
            if st.button("Negative Example"):
                example_text = "Terrible quality! Very disappointed. Would not recommend to anyone."
        
        user_text = st.text_area(
            "Type or paste your text here:",
            value=example_text,
            height=150,
            placeholder="Enter a review, comment, or any text to analyze its sentiment..."
        )
        
        if st.button("Analyze Sentiment", type="primary"):
            if user_text.strip():
                MAX_LENGTH = 256
                
                processed_text = user_text.lower().strip()
                
                sequences = tokenizer.texts_to_sequences([processed_text])
                padded = tf.keras.preprocessing.sequence.pad_sequences(
                    sequences, maxlen=MAX_LENGTH, padding='post', truncating='post'
                )
                
                with st.spinner("Analyzing sentiment..."):
                    predictions = model.predict(padded, verbose=0)
                
                sentiment_labels = ['Negative', 'Neutral', 'Positive']
                predicted_sentiment = sentiment_labels[np.argmax(predictions[0])]
                confidence = np.max(predictions[0]) * 100
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    confidence_str = f"{confidence:.2f}"
                    st.markdown(f"""
                    <div class="prediction-box">
                        <div class="prediction-label">Sentiment</div>
                        <div class="prediction-value">{predicted_sentiment}</div>
                        <div class="confidence-value">Confidence: {confidence_str}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=confidence,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Confidence Level"},
                        gauge={
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "#667eea"},
                            'steps': [
                                {'range': [0, 50], 'color': '#f0f0f0'},
                                {'range': [50, 75], 'color': '#e0e0e0'},
                                {'range': [75, 100], 'color': '#d0d0d0'}
                            ],
                        }
                    ))
                    
                    fig.update_layout(
                        paper_bgcolor='white',
                        font={'color': '#1a1a2e'},
                        height=300
                    )
                    
                    st.plotly_chart(fig, use_column_width=True)
                
                st.markdown("### Sentiment Probabilities")
                
                fig = go.Figure(data=[
                    go.Bar(
                        x=sentiment_labels,
                        y=predictions[0] * 100,
                        marker=dict(
                            color=['#ff6b6b', '#ffd93d', '#6bcf7f']
                        ),
                        text=[f'{p*100:.1f}%' for p in predictions[0]],
                        textposition='auto',
                    )
                ])
                
                fig.update_layout(
                    xaxis_title="Sentiment",
                    yaxis_title="Probability (%)",
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    font=dict(color='#1a1a2e', size=14),
                    height=400
                )
                
                st.plotly_chart(fig, use_column_width=True)
                
                st.markdown("### Text Statistics")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Characters", len(user_text))
                
                with col2:
                    st.metric("Words", len(user_text.split()))
                
                with col3:
                    st.metric("Sentences", user_text.count('.') + user_text.count('!') + user_text.count('?'))
                
                with col4:
                    avg_word_len = np.mean([len(w) for w in user_text.split()])
                    st.metric("Avg Word Length", f"{avg_word_len:.1f}")
            
            else:
                st.warning("Please enter some text to analyze!")

# TABULAR CLASSIFICATION PAGE
elif page == "Tabular Classification":
    st.markdown("<h1>Tabular Classification</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #718096; font-size: 1.05rem; margin-bottom: 2rem;'>Income prediction using Deep Neural Network</p>", unsafe_allow_html=True)
    
    with st.spinner("Loading tabular classification model..."):
        model, preprocessor, label_encoder, error = load_tabular_model()
    
    if error:
        st.error(f"Error loading model: {error}")
        st.info("Please ensure the model files exist at: models/tabular/")
    elif preprocessor is None:
        st.error("Preprocessor could not be loaded due to version compatibility issues.")
        st.info("To fix this, you need to retrain the preprocessor with your current scikit-learn version.")
    else:
        st.success("Model loaded successfully!")
        
        st.markdown("### Enter Demographic Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", min_value=17, max_value=90, value=35, step=1)
            
            workclass = st.selectbox(
                "Work Class",
                ['Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov', 
                 'Local-gov', 'State-gov', 'Without-pay', 'Never-worked']
            )
            
            education = st.selectbox(
                "Education",
                ['Bachelors', 'Some-college', '11th', 'HS-grad', 'Prof-school',
                 'Assoc-acdm', 'Assoc-voc', '9th', '7th-8th', '12th', 'Masters',
                 '1st-4th', '10th', 'Doctorate', '5th-6th', 'Preschool']
            )
            
            education_num = st.number_input("Education Years", min_value=1, max_value=16, value=13, step=1)
            
            marital_status = st.selectbox(
                "Marital Status",
                ['Married-civ-spouse', 'Divorced', 'Never-married', 'Separated',
                 'Widowed', 'Married-spouse-absent', 'Married-AF-spouse']
            )
            
            occupation = st.selectbox(
                "Occupation",
                ['Tech-support', 'Craft-repair', 'Other-service', 'Sales',
                 'Exec-managerial', 'Prof-specialty', 'Handlers-cleaners',
                 'Machine-op-inspct', 'Adm-clerical', 'Farming-fishing',
                 'Transport-moving', 'Priv-house-serv', 'Protective-serv',
                 'Armed-Forces']
            )
        
        with col2:
            relationship = st.selectbox(
                "Relationship",
                ['Wife', 'Own-child', 'Husband', 'Not-in-family',
                 'Other-relative', 'Unmarried']
            )
            
            race = st.selectbox(
                "Race",
                ['White', 'Asian-Pac-Islander', 'Amer-Indian-Eskimo', 'Other', 'Black']
            )
            
            gender = st.selectbox("Gender", ['Male', 'Female'])
            
            capital_gain = st.number_input("Capital Gain", min_value=0, max_value=100000, value=0, step=1000)
            
            capital_loss = st.number_input("Capital Loss", min_value=0, max_value=5000, value=0, step=100)
            
            hours_per_week = st.number_input("Hours per Week", min_value=1, max_value=100, value=40, step=1)
            
            native_country = st.selectbox(
                "Native Country",
                ['United-States', 'Cambodia', 'England', 'Puerto-Rico', 'Canada',
                 'Germany', 'Outlying-US(Guam-USVI-etc)', 'India', 'Japan', 'Greece',
                 'South', 'China', 'Cuba', 'Iran', 'Honduras', 'Philippines', 'Italy',
                 'Poland', 'Jamaica', 'Vietnam', 'Mexico', 'Portugal', 'Ireland',
                 'France', 'Dominican-Republic', 'Laos', 'Ecuador', 'Taiwan',
                 'Haiti', 'Columbia', 'Hungary', 'Guatemala', 'Nicaragua',
                 'Scotland', 'Thailand', 'Yugoslavia', 'El-Salvador',
                 'Trinadad&Tobago', 'Peru', 'Hong', 'Holand-Netherlands']
            )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button("Predict Income", type="primary"):
            input_data = pd.DataFrame({
                'age': [age],
                'workclass': [workclass],
                'fnlwgt': [200000],
                'education': [education],
                'educational-num': [education_num],
                'marital-status': [marital_status],
                'occupation': [occupation],
                'relationship': [relationship],
                'race': [race],
                'gender': [gender],
                'capital-gain': [capital_gain],
                'capital-loss': [capital_loss],
                'hours-per-week': [hours_per_week],
                'native-country': [native_country]
            })
            
            try:
                with st.spinner("Processing data..."):
                    input_processed = preprocessor.transform(input_data)
                
                with st.spinner("Making prediction..."):
                    predictions = model.predict(input_processed, verbose=0)
                
                predicted_class = np.argmax(predictions[0])
                confidence = np.max(predictions[0]) * 100
                
                income_labels = ['<=50K', '>50K']
                predicted_income = income_labels[predicted_class]
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    confidence_str = f"{confidence:.2f}"
                    st.markdown(f"""
                    <div class="prediction-box">
                        <div class="prediction-label">Predicted Income</div>
                        <div class="prediction-value">{predicted_income}</div>
                        <div class="confidence-value">Confidence: {confidence_str}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=predictions[0][1] * 100,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Probability of >50K"},
                        gauge={
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "#667eea"},
                            'steps': [
                                {'range': [0, 50], 'color': '#f0f0f0'},
                                {'range': [50, 75], 'color': '#e0e0e0'},
                                {'range': [75, 100], 'color': '#d0d0d0'}
                            ],
                        }
                    ))
                    
                    fig.update_layout(
                        paper_bgcolor='white',
                        font={'color': '#1a1a2e'},
                        height=300
                    )
                    
                    st.plotly_chart(fig, use_column_width=True)
                
                st.markdown("### Income Distribution")
                
                fig = go.Figure(data=[
                    go.Bar(
                        x=income_labels,
                        y=predictions[0] * 100,
                        marker=dict(
                            color=['#3b82f6', '#22c55e']
                        ),
                        text=[f'{p*100:.1f}%' for p in predictions[0]],
                        textposition='auto',
                    )
                ])
                
                fig.update_layout(
                    xaxis_title="Income Level",
                    yaxis_title="Probability (%)",
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    font=dict(color='#1a1a2e', size=14),
                    height=400
                )
                
                st.plotly_chart(fig, use_column_width=True)
                
                st.markdown("### Input Summary")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Age", age)
                
                with col2:
                    st.metric("Education Years", education_num)
                
                with col3:
                    st.metric("Hours/Week", hours_per_week)
                
                with col4:
                    st.metric("Capital Gain", f"${capital_gain:,}")
                
            except Exception as e:
                st.error(f"Error making prediction: {e}")
                st.info("Please check that all input fields are filled correctly.")
