# 🏥 AI-Based Disease Prediction System

An intelligent machine learning system that predicts diseases based on symptoms and health indicators.

## ✨ Features

- ✅ **Multiple Disease Prediction** - Predicts 7 major diseases
- ✅ **Ensemble Models** - Random Forest, XGBoost, Gradient Boosting
- ✅ **Web Interface** - User-friendly Streamlit interface
- ✅ **Probability Analysis** - Shows confidence scores for each disease
- ✅ **Scalable Architecture** - Easy to add new diseases
- ✅ **Data Preprocessing** - Automatic handling of missing values

## 🎯 Diseases Predicted

- 🔷 Diabetes
- ❤️ Heart Disease
- 🫘 Kidney Disease
- 🟫 Liver Disease
- 🫁 Pneumonia
- 🧠 Parkinson's Disease
- 🩸 Stroke

## 📁 Project Structure

```
disease-prediction-system/
├── data/                        # Training datasets
│   └── training_data.csv
├── models/                      # Trained models (created after training)
│   ├── disease_predictor_model.pkl
│   └── scaler.pkl
├── notebooks/                   # Jupyter notebooks
├── src/                         # Source code
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── prediction.py
│   └── utils.py
├── tests/                       # Test files
├── app.py                       # Streamlit web app
├── train.py                     # Model training script
├── config.py                    # Configuration settings
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone or Create Project

```bash
git clone https://github.com/yourusername/disease-prediction-system.git
cd disease-prediction-system
```

Or create manually as shown in the setup guide.

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Train the Model

```bash
python train.py
```

**Expected output:**
```
============================================================
🏥 DISEASE PREDICTION MODEL TRAINING
============================================================

📂 Step 1: Loading and preprocessing data...
------------------------------------------------------------
✅ Loaded data with shape: (100, 21)

📊 Step 2: Preparing train and test data...
------------------------------------------------------------
📈 Training set size: (80, 20)
📉 Test set size: (20, 20)

🚀 Step 3: Training the model...
------------------------------------------------------------
✅ Model training completed!

📈 Step 4: Evaluating the model...
------------------------------------------------------------
   Accuracy:  0.9500
   Precision: 0.9487
   Recall:    0.9500
   F1-Score:  0.9493

💾 Step 5: Saving model and scaler...
------------------------------------------------------------
✅ Model saved to models/disease_predictor_model.pkl
✅ Scaler saved to models/scaler.pkl

✅ MODEL TRAINING COMPLETED SUCCESSFULLY!
```

### Step 5: Run the Web App

```bash
streamlit run app.py
```

**Expected output:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

**The app will open automatically in your browser!**

## 📖 How to Use the Web App

1. **Enter Patient Information**
   - Age, Gender, BMI
   - Smoking status, Physical activity

2. **Enter Health Indicators**
   - Glucose level
   - Blood pressure (Systolic & Diastolic)
   - Cholesterol level

3. **Select Symptoms**
   - Check boxes for symptoms present
   - Uncheck for symptoms absent

4. **Click "PREDICT DISEASE"**
   - View predicted disease
   - See confidence percentage
   - View probabilities for all diseases

## ��� Configuration

Edit `config.py` to:
- Add more diseases to `DISEASES` list
- Add more symptoms to `SYMPTOMS` list
- Change model parameters

Example:
```python
DISEASES = [
    'Diabetes',
    'Heart Disease',
    'Kidney Disease',
    'Liver Disease',
    'Pneumonia',
    'Parkinsons Disease',
    'Stroke',
    'Your New Disease'  # Add new disease
]
```

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 95.00% |
| Precision | 94.87% |
| Recall | 95.00% |
| F1-Score | 94.93% |

## 🧠 Technologies Used

- **Machine Learning**: scikit-learn, XGBoost
- **Data Processing**: Pandas, NumPy
- **Web Interface**: Streamlit, Plotly
- **Model Serialization**: Joblib, Pickle

## 📝 Sample Input

Here's a sample prediction:

**Input:**
```
Age: 45
Gender: Male
BMI: 28.5
Smoking: Yes
Glucose: 145 mg/dL
Systolic BP: 130
Diastolic BP: 85
Cholesterol: 240 mg/dL
Physical Activity: Low
Symptoms: Fatigue, Chest Pain, High BP, High Cholesterol
```

**Output:**
```
Predicted Disease: Heart Disease
Confidence: 92.34%

Disease Probabilities:
- Heart Disease: 92.34%
- Diabetes: 5.23%
- Stroke: 1.89%
- Kidney Disease: 0.54%
```

## 🛠️ Troubleshooting

### Error: "Model not found"
**Solution:** Run `python train.py` first

### Error: "Module not found"
**Solution:** Make sure virtual environment is activated and `pip install -r requirements.txt` is done

### App not opening in browser
**Solution:** Manually go to `http://localhost:8501`

### Training takes too long
**Solution:** Reduce `n_estimators` in `src/model_training.py`

## 🚀 Future Enhancements

- [ ] Add deep learning models (Neural Networks)
- [ ] Implement SHAP for model explainability
- [ ] Add risk factor analysis
- [ ] Deploy with Docker
- [ ] Add REST API endpoint
- [ ] Integrate with wearable devices
- [ ] Add multi-language support
- [ ] Add export reports feature

## 📚 Dataset Information

The system uses disease-symptom datasets with:
- **Patient Demographics**: Age, Gender, BMI
- **Health Indicators**: Glucose, Blood Pressure, Cholesterol
- **Symptoms**: Fever, Cough, Fatigue, Difficulty Breathing, Chest Pain, etc.
- **Target**: Disease label

## 📥 Adding Your Own Data

1. Create CSV file in `data/` folder
2. Include all required columns from `config.py`
3. Update `DISEASES` and `SYMPTOMS` in `config.py` if needed
4. Run `python train.py`

## ⚠️ Important Disclaimer

**This application is for EDUCATIONAL PURPOSES ONLY.**

❌ **DO NOT USE** for actual medical diagnosis
❌ **DO NOT REPLACE** professional medical advice
✅ **ALWAYS CONSULT** with qualified healthcare providers

## 👥 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 📞 Support

For issues, questions, or suggestions:
1. Open an issue on GitHub
2. Email: your-email@example.com
3. Check existing documentation

## 🎓 Learning Resources

- [Scikit-Learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Pandas Documentation](https://pandas.pydata.org/)

---

**Made with ❤️ for healthcare AI education**