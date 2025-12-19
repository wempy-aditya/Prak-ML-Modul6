# 🤖 Machine Learning Models Dashboard

A comprehensive Streamlit dashboard showcasing three powerful machine learning models trained using transfer learning techniques.

## 📋 Overview

This dashboard integrates three trained ML models:

1. **🖼️ Image Classification** - Rock/Paper/Scissors classifier using VGG16 transfer learning
2. **📝 Text Classification** - Sentiment analysis using Bidirectional LSTM
3. **📊 Tabular Classification** - Income prediction using Deep Neural Network

## ✨ Features

- **Modern UI Design**: Beautiful gradient backgrounds with glassmorphism effects
- **Interactive Visualizations**: Real-time charts and gauges using Plotly
- **Easy Navigation**: Sidebar navigation to switch between models
- **Real-time Predictions**: Instant predictions with confidence scores
- **User-friendly Interface**: Intuitive input methods for each model type

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Navigate to the project directory:**
   ```bash
   cd "d:\Documents\TUGAS KULIAH\Prak ML\MODUL6\streamlit-modul6"
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Dashboard

1. **Navigate to the demo directory:**
   ```bash
   cd src\demo
   ```

2. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

3. **Open your browser** and go to:
   ```
   http://localhost:8501
   ```

## 📁 Project Structure

```
streamlit-modul6/
├── src/
│   └── demo/
│       ├── app.py                          # Main Streamlit application
│       ├── models/                         # Trained models directory
│       │   ├── citra/                      # Image classification models
│       │   │   ├── final_model.h5
│       │   │   └── best_model.h5
│       │   ├── text/                       # Text classification models
│       │   │   ├── final_text_model.h5
│       │   │   ├── best_text_model.h5
│       │   │   └── text_tokenizer.pkl
│       │   └── tabular/                    # Tabular classification models
│       │       ├── final_tabular_model.h5
│       │       ├── best_tabular_model.h5
│       │       ├── tabular_preprocessor.pkl
│       │       └── tabular_label_encoder.pkl
│       └── MODUL_5_TRANSFER_LEARNING - raw.ipynb
└── requirements.txt                        # Python dependencies
```

## 🎯 Usage Guide

### Image Classification

1. Navigate to **🖼️ Image Classification** page
2. Upload an image of a rock, paper, or scissors hand gesture
3. View the prediction with confidence score
4. Explore the probability distribution chart

**Supported formats:** JPG, JPEG, PNG

### Text Classification

1. Navigate to **📝 Text Classification** page
2. Enter or paste your text in the text area
3. Or click one of the example buttons for quick testing
4. Click **Analyze Sentiment** to get predictions
5. View sentiment (Positive/Negative/Neutral) with confidence

**Features:**
- Text statistics (characters, words, sentences)
- Confidence gauge visualization
- Probability distribution chart

### Tabular Classification

1. Navigate to **📊 Tabular Classification** page
2. Fill in the demographic information form:
   - Age, education, occupation
   - Work class, marital status
   - Capital gain/loss, hours per week
   - And more...
3. Click **Predict Income** to get results
4. View income prediction (≤50K or >50K) with confidence

**Features:**
- Interactive form inputs
- Probability gauge
- Input summary display

## 🛠️ Technical Details

### Models

- **Image Model**: VGG16 with transfer learning (150x150 input)
- **Text Model**: Bidirectional LSTM with embedding layer
- **Tabular Model**: Deep Neural Network with batch normalization

### Technologies Used

- **Streamlit**: Web application framework
- **TensorFlow/Keras**: Deep learning models
- **Plotly**: Interactive visualizations
- **Pandas**: Data manipulation
- **NumPy**: Numerical operations
- **Scikit-learn**: Preprocessing utilities

## 🎨 UI Features

- **Gradient Backgrounds**: Eye-catching purple gradient theme
- **Glassmorphism**: Modern frosted glass effect on cards
- **Smooth Animations**: Hover effects and transitions
- **Responsive Design**: Works on different screen sizes
- **Interactive Charts**: Plotly-based visualizations

## 📊 Model Performance

| Model | Task | Accuracy | Classes |
|-------|------|----------|---------|
| VGG16 | Image Classification | ~95% | 3 (Rock/Paper/Scissors) |
| BiLSTM | Text Classification | ~90% | 3 (Positive/Negative/Neutral) |
| Deep NN | Tabular Classification | ~85% | 2 (≤50K/>50K) |

## 🐛 Troubleshooting

### Model Loading Errors

If you encounter model loading errors:

1. **Check model files exist:**
   ```bash
   dir src\demo\models\citra
   dir src\demo\models\text
   dir src\demo\models\tabular
   ```

2. **Verify file paths** in the error message
3. **Ensure all .h5 and .pkl files** are present

### Import Errors

If you get import errors:

```bash
pip install --upgrade -r requirements.txt
```

### Port Already in Use

If port 8501 is already in use:

```bash
streamlit run app.py --server.port 8502
```

## 💡 Tips

- **Image Classification**: Use clear, well-lit images for best results
- **Text Classification**: Longer, more descriptive text gives better sentiment analysis
- **Tabular Classification**: Fill all fields accurately for reliable predictions

## 📝 Notes

- The dashboard uses `@st.cache_resource` to load models only once for better performance
- All models are loaded from the local `models/` directory
- Paths have been adjusted from Google Colab to work with local file system

## 🤝 Contributing

This dashboard was created as part of a Machine Learning practicum project (MODUL 6).

## 📄 License

This project is for educational purposes.

## 🙏 Acknowledgments

- VGG16 pre-trained weights from ImageNet
- TensorFlow and Keras teams
- Streamlit community

---

**Made with ❤️ using Streamlit, TensorFlow, and Transfer Learning**
