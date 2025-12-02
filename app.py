"""
Streamlit GUI Application for Password Strength Classification
"""

import streamlit as st
import numpy as np
import joblib
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from feature_extractor import get_features

# Page configuration
st.set_page_config(
    page_title="Password Strength Classifier",
    page_icon="🔒",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .strength-weak {
        color: #d62728;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .strength-medium {
        color: #ff7f0e;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .strength-strong {
        color: #2ca02c;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model and preprocessors."""
    try:
        model = joblib.load('models/svm_model.joblib')
        scaler = joblib.load('models/scaler.joblib')
        encoder = joblib.load('models/encoder.joblib')
        feature_mask = joblib.load('models/feature_mask.joblib')
        return model, scaler, encoder, feature_mask
    except FileNotFoundError as e:
        st.error(f"Model files not found. Please train the model first using train_model.py")
        st.stop()


def predict_password_strength(password, model, scaler, feature_mask):
    """Predict password strength."""
    # Extract all features
    features = np.array(get_features(password)).reshape(1, -1)
    
    # Scale all features first (scaler was trained on all 20 features)
    features_scaled = scaler.transform(features)
    
    # Apply feature mask (select only GA-optimized features)
    features_masked = features_scaled[:, feature_mask]
    
    # Predict
    prediction = model.predict(features_masked)[0]
    probabilities = model.predict_proba(features_masked)[0]
    
    return prediction, probabilities


def get_strength_label(prediction):
    """Get human-readable strength label."""
    labels = {0: "Weak", 1: "Medium", 2: "Strong"}
    return labels.get(prediction, "Unknown")


def get_strength_color(prediction):
    """Get color class for strength."""
    colors = {0: "strength-weak", 1: "strength-medium", 2: "strength-strong"}
    return colors.get(prediction, "")


def get_strength_emoji(prediction):
    """Get emoji for strength."""
    emojis = {0: "🔴", 1: "🟡", 2: "🟢"}
    return emojis.get(prediction, "⚪")


def get_strength_recommendations(prediction):
    """Get recommendations based on password strength."""
    if prediction == 0:  # Weak
        return [
            "❌ Use at least 8 characters",
            "❌ Include uppercase and lowercase letters",
            "❌ Add numbers and special characters",
            "❌ Avoid common words and patterns",
            "❌ Increase character diversity"
        ]
    elif prediction == 1:  # Medium
        return [
            "⚠️ Consider adding more special characters",
            "⚠️ Increase password length",
            "⚠️ Use more diverse character combinations",
            "⚠️ Avoid predictable patterns"
        ]
    else:  # Strong
        return [
            "✅ Good password length",
            "✅ Good character diversity",
            "✅ Contains various character types",
            "✅ Not easily guessable"
        ]


def main():
    """Main application."""
    # Header
    st.markdown('<p class="main-header">🔒 Password Strength Classifier</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    try:
        model, scaler, encoder, feature_mask = load_model()
    except:
        st.error("⚠️ **Model not found!** Please ensure you have trained the model first.")
        st.info("To train the model, run: `python train_model.py`")
        st.stop()
    
    # Input section
    st.markdown("### Enter a password to check its strength:")
    
    password = st.text_input(
        "Password",
        type="password",
        placeholder="Type your password here...",
        label_visibility="collapsed"
    )
    
    # Prediction button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button("🔍 Analyze Password", use_container_width=True, type="primary")
    
    # Prediction section
    if predict_button or password:
        if password:
            # Make prediction
            prediction, probabilities = predict_password_strength(password, model, scaler, feature_mask)
            strength_label = get_strength_label(prediction)
            strength_color = get_strength_color(prediction)
            strength_emoji = get_strength_emoji(prediction)
            
            # Display result
            st.markdown("---")
            st.markdown("### Prediction Result")
            
            # Strength indicator
            result_html = f"""
            <div style="text-align: center; padding: 1rem;">
                <p class="{strength_color}">
                    {strength_emoji} Password Strength: {strength_label}
                </p>
            </div>
            """
            st.markdown(result_html, unsafe_allow_html=True)
            
            # Probability bars
            st.markdown("#### Confidence Scores:")
            prob_labels = ["Weak", "Medium", "Strong"]
            prob_colors = ["#d62728", "#ff7f0e", "#2ca02c"]
            
            for i, (label, prob, color) in enumerate(zip(prob_labels, probabilities, prob_colors)):
                st.markdown(f"**{label}:**")
                st.progress(float(prob), text=f"{prob*100:.1f}%")
            
            # Recommendations
            st.markdown("---")
            st.markdown("#### 💡 Recommendations:")
            recommendations = get_strength_recommendations(prediction)
            for rec in recommendations:
                st.markdown(rec)
            
            # Password statistics
            st.markdown("---")
            st.markdown("#### 📊 Password Statistics:")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Length", len(password))
            with col2:
                st.metric("Unique Chars", len(set(password)))
            with col3:
                has_upper = any(c.isupper() for c in password)
                has_lower = any(c.islower() for c in password)
                has_digit = any(c.isdigit() for c in password)
                has_special = any(c in "!@#$%^&*()_+-=[]{}|;:,.<>?" for c in password)
                char_types = sum([has_upper, has_lower, has_digit, has_special])
                st.metric("Char Types", char_types)
            with col4:
                diversity = len(set(password)) / len(password) if password else 0
                st.metric("Diversity", f"{diversity:.2f}")
        else:
            st.warning("⚠️ Please enter a password to analyze.")
    
    # Sidebar information
    with st.sidebar:
        st.markdown("### ℹ️ About")
        st.markdown("""
        This application uses a **GA-optimized SVM model** to classify password strength into three categories:
        
        - **Weak** 🔴: Easily guessable passwords
        - **Medium** 🟡: Moderate security
        - **Strong** 🟢: High security
        
        The model analyzes 20 different features including:
        - Length and character diversity
        - Character type distribution
        - Entropy and patterns
        - Common words and sequences
        """)
        
        st.markdown("---")
        st.markdown("### 🔧 Technical Details")
        st.markdown("""
        - **Algorithm**: Support Vector Machine (SVM)
        - **Optimization**: Genetic Algorithm (GA)
        - **Features**: 11 selected from 20 original features
        - **Accuracy**: ~99.7%
        """)


if __name__ == "__main__":
    main()

