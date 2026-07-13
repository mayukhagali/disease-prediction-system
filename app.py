import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import os
import sys
def predict_with_rules(engine, input_data):
    try:
        result = engine.predict_disease(input_data)
        probs = result.get("probabilities", {})

        # Extract inputs
        age = int(input_data.get('age', 0))
        fever = int(input_data.get('fever', 0))
        cough = int(input_data.get('cough', 0))
        fatigue = int(input_data.get('fatigue', 0))
        breathing = int(input_data.get('difficulty_breathing', 0))
        chest_pain = int(input_data.get('chest_pain', 0))
        glucose = float(input_data.get('glucose_level', 0))
        hbp = int(input_data.get('high_blood_pressure', 0))
        alcohol = int(input_data.get('alcohol_consumption', 0))
        poor_diet = int(input_data.get('poor_diet', 0))

        predicted = None

        # =========================
        # PRIORITY-BASED RULES
        # =========================

        # 1. Diabetes (strong signal)
        if glucose > 200:
            predicted = "Diabetes"

        # 2. Heart Disease
        elif chest_pain == 1 and hbp == 1:
            predicted = "Heart Disease"

        # 3. Stroke
        elif hbp == 1 and fatigue == 1 and age > 50:
            predicted = "Stroke"

        # 4. Kidney Disease
        elif hbp == 1 and glucose > 180:
            predicted = "Kidney Disease"

        # 5. Liver Disease
        elif alcohol == 1 and poor_diet == 1:
            predicted = "Liver Disease"

        # 6. Pneumonia
        elif fever == 1 and cough == 1 and breathing == 1:
            predicted = "Pneumonia"

        # 7. Parkinson’s
        elif age > 60 and fatigue == 1 and fever == 0 and cough == 0:
            predicted = "Parkinsons Disease"

        # =========================
        # APPLY PROBABILITY FIX
        # =========================

        if predicted:
            result['predicted_disease'] = predicted
            result['confidence'] = 90.0

            # Boost predicted disease
            probs[predicted] = max(probs.get(predicted, 0), 90)

            # Reduce others
            for d in probs:
                if d != predicted:
                    probs[d] *= 0.4

            # Normalize to 100%
            total = sum(probs.values())
            if total > 0:
                for d in probs:
                    probs[d] = (probs[d] / total) * 100

            result['probabilities'] = probs

        return result

    except Exception as e:
        print("Error:", e)
        return {
            "predicted_disease": "Error",
            "confidence": 0.0,
            "probabilities": {}
        }
# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.prediction import DiseasePredictionEngine
import config

# Page configuration
st.set_page_config(
    page_title="AI Disease Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 20px;
    }
    .title {
        color: #1f77b4;
        text-align: center;
        margin-bottom: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1 class='title'>🏥 AI Disease Prediction System</h1>", unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("📋 About")
    st.info(
        """
        This application uses machine learning to predict diseases 
        based on symptoms and health indicators.
        
        **Diseases Predicted:**
        - 🔷 Diabetes
        - ❤️ Heart Disease
        - 🫘 Kidney Disease
        - 🟫 Liver Disease
        - 🫁 Pneumonia
        - 🧠 Parkinson's Disease
        - 🩸 Stroke
        """
    )
    
    st.markdown("---")
    st.header("⚙️ Instructions")
    st.write("""
    1. Enter patient information
    2. Select symptoms
    3. Click "Predict Disease"
    4. View results with confidence scores
    """)
    
    st.markdown("---")
    st.warning("⚠️ Disclaimer: This is for educational purposes only. Always consult healthcare professionals.")

# Check if model exists
model_path = os.path.join(str(config.MODELS_DIR), config.MODEL_NAME)
scaler_path = os.path.join(str(config.MODELS_DIR), config.SCALER_NAME)

if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    st.error("❌ Model files not found!")
    st.info("Please run the training script first:")
    st.code("python train.py", language="bash")
    st.stop()

# Initialize prediction engine
try:
    engine = DiseasePredictionEngine()
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.info("Please ensure you have trained the model by running: python train.py")
    st.stop()

# Main content
col1, col2 = st.columns([2, 1], gap="large")

with col1:
    st.header("📝 Patient Information & Symptoms")
    
    # Patient details
    col_a, col_b = st.columns(2)
    with col_a:
        age = st.number_input("👤 Age", min_value=0, max_value=120, value=30, step=1)
        gender = st.selectbox("👥 Gender", ["Male", "Female", "Other"])
    
    with col_b:
        bmi = st.number_input("📊 BMI (kg/m²)", min_value=10.0, max_value=60.0, value=22.0, step=0.1)
        smoking = st.selectbox("🚬 Smoking Status", ["No", "Yes"])
    
    # Health indicators
    st.subheader("💉 Health Indicators")
    col_c, col_d, col_e = st.columns(3)
    
    with col_c:
        glucose = st.number_input("🩸 Glucose Level (mg/dL)", min_value=50, max_value=300, value=100, step=5)
        sys_bp = st.number_input("📈 Systolic BP (mmHg)", min_value=80, max_value=200, value=120, step=5)
    
    with col_d:
        dia_bp = st.number_input("📉 Diastolic BP (mmHg)", min_value=50, max_value=130, value=80, step=5)
        cholesterol = st.number_input("🥛 Cholesterol (mg/dL)", min_value=100, max_value=400, value=200, step=10)
    
    with col_e:
        st.write("")
        st.write("")
        physical_activity = st.selectbox("🏃 Physical Activity", ["Low", "Moderate", "High"])
    
    # Symptoms
    st.subheader("🤒 Symptoms")
    col_f, col_g, col_h = st.columns(3)
    
    symptoms_list = {}
    
    with col_f:
        st.write("**Column 1**")
        symptoms_list['fever'] = st.checkbox("🌡️ Fever")
        symptoms_list['cough'] = st.checkbox("🤐 Cough")
        symptoms_list['fatigue'] = st.checkbox("😴 Fatigue")
        symptoms_list['difficulty_breathing'] = st.checkbox("😤 Difficulty Breathing")
    
    with col_g:
        st.write("**Column 2**")
        symptoms_list['chest_pain'] = st.checkbox("💔 Chest Pain")
        symptoms_list['high_blood_pressure'] = st.checkbox("⚠️ High Blood Pressure")
        symptoms_list['high_cholesterol'] = st.checkbox("🚫 High Cholesterol")
        symptoms_list['obesity'] = st.checkbox("⚖️ Obesity")
    
    with col_h:
        st.write("**Column 3**")
        symptoms_list['family_history'] = st.checkbox("👨‍👩‍👧 Family History")
        symptoms_list['poor_diet'] = st.checkbox("🍔 Poor Diet")
        symptoms_list['alcohol_consumption'] = st.checkbox("🍷 Alcohol Consumption")

with col2:
    st.header("🎯 Prediction Results")
    
    # Create prediction button
    if st.button("🔍 PREDICT DISEASE", key="predict_btn", use_container_width=True):
        try:
            # Show loading message
            with st.spinner("🔄 Analyzing symptoms..."):
                # Prepare input data
                input_data = {
                    'age': float(age),
                    'gender': 1.0 if gender == "Male" else 0.0,
                    'bmi': float(bmi),
                    'smoking': 1.0 if smoking == "Yes" else 0.0,
                    'glucose_level': float(glucose),
                    'blood_pressure_systolic': float(sys_bp),
                    'blood_pressure_diastolic': float(dia_bp),
                    'cholesterol_level': float(cholesterol),
                    'physical_inactivity': 1.0 if physical_activity == "Low" else 0.0,
                }
                
                # Convert symptoms to float
                for key, value in symptoms_list.items():
                    input_data[key] = 1.0 if value else 0.0
                
                # Make prediction
                result = predict_with_rules(engine,input_data)
            
            # Display results
            st.success("✅ Prediction Complete!")
            
            # Main prediction
            st.metric(
                label="🏥 Predicted Disease",
                value=result['predicted_disease'],
                delta=f"{result['confidence']:.2f}% Confidence"
            )
            
            # Color coding based on confidence
            confidence = result['confidence']
            if confidence >= 80:
                st.success(f"🟢 High Confidence: {confidence:.2f}%")
            elif confidence >= 60:
                st.warning(f"🟡 Medium Confidence: {confidence:.2f}%")
            else:
                st.info(f"🔵 Low Confidence: {confidence:.2f}%")
            
            # Store result for chart display
            st.session_state.prediction_result = result
            
        except Exception as e:
            st.error(f"❌ Error during prediction: {e}")

# Probability chart section
st.markdown("---")
st.header("📊 Disease Probability Distribution")

try:
    if 'prediction_result' in st.session_state:
        result = st.session_state.prediction_result
        
        probs_df = pd.DataFrame(
            list(result['probabilities'].items()),
            columns=['Disease', 'Probability']
        ).sort_values('Probability', ascending=False)
        
        # Create bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=probs_df['Disease'], 
                y=probs_df['Probability'],
                marker_color='lightblue',
                text=[f'{x:.2f}%' for x in probs_df['Probability']],
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title="Disease Probabilities for Patient",
            xaxis_title="Disease",
            yaxis_title="Probability (%)",
            height=400,
            showlegend=False,
            template="plotly_white"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display probability table
        st.subheader("📋 Detailed Probability Table")
        probs_df_display = probs_df.copy()
        probs_df_display['Probability (%)'] = probs_df_display['Probability'].apply(lambda x: f"{x:.2f}%")
        st.dataframe(
            probs_df_display[['Disease', 'Probability (%)']],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("👈 Click 'Predict Disease' button to see probability distribution")
except Exception as e:
    st.error(f"Error displaying chart: {e}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray; margin-top: 20px;'>
        <p><strong>Disclaimer:</strong> This application is for educational purposes only. 
        It should NOT be used as a substitute for professional medical advice, diagnosis, or treatment. 
        Always consult with a qualified healthcare provider.</p>
        <p>© 2024 AI Disease Prediction System | Powered by Machine Learning</p>
    </div>
    """,
    unsafe_allow_html=True
)