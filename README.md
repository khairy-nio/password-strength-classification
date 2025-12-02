# Password Strength Classification using GA-Optimized SVM

A machine learning project that classifies password strength into three categories (Weak, Medium, Strong) using a Genetic Algorithm (GA)-optimized Support Vector Machine (SVM) model. The project includes a user-friendly Streamlit web application for real-time password strength prediction.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1zo_-R-CkrnP5uW8ArrjAUJ8DC00JuiXw?usp=sharing)

## 🎯 Project Overview

This project implements a sophisticated password strength classification system that:
- Extracts 20 statistical and lexical features from passwords
- Uses Genetic Algorithm to optimize feature selection (reduces from 20 to 11 features)
- Achieves **99.67% accuracy** with the optimized model
- Provides an interactive web interface for real-time predictions

## 📊 Results

### Model Performance

| Model | Features | Accuracy | F1-Score | Precision | Recall |
|-------|----------|----------|----------|-----------|--------|
| **Baseline SVM** | 20 | 99.17% | 99.17% | 99.17% | 99.17% |
| **GA-Optimized SVM** | 11 | **99.67%** | **99.67%** | **99.67%** | **99.67%** |

### Selected Features (11 out of 20)

The Genetic Algorithm selected the following optimal features:
1. `length` - Password length
2. `diversity` - Character diversity ratio
3. `num_lower` - Number of lowercase letters
4. `num_upper` - Number of uppercase letters
5. `num_letters` - Total number of letters
6. `ratio_letters_digits` - Ratio of letters to digits
7. `max_repeat` - Maximum character repetition
8. `entropy` - Information entropy
9. `ascii_sum` - Sum of ASCII values
10. `reversed_word` - Contains reversed common words
11. `vowel_ratio` - Ratio of vowels

## 📓 Google Colab Notebook

You can also run this project in Google Colab! Click the badge above or use this link:

🔗 [Open in Google Colab](https://colab.research.google.com/drive/1zo_-R-CkrnP5uW8ArrjAUJ8DC00JuiXw?usp=sharing)

The Colab notebook contains the complete implementation with all cells ready to run.

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/khairy-nio/password-strength-classification.git
   cd password-strength-classification
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare the dataset**:
   - Download the password strength dataset from [Kaggle](https://www.kaggle.com/datasets/bhavikbb/password-strength-classifier-dataset)
   - Place the `password_strength.csv` file in the `data/` folder
   - The dataset should have columns: `password` and `strength` (0=Weak, 1=Medium, 2=Strong)

### Training the Model

Train the GA-optimized SVM model:

```bash
python train_model.py
```

This will:
- Load and preprocess the dataset (balanced sampling: 1000 samples per class)
- Extract 20 features from passwords
- Train a baseline SVM model with all features
- Run Genetic Algorithm for feature selection (40 generations, population size 20)
- Train the optimized SVM model with selected features
- Save both models and preprocessors to the `models/` folder

**Training Time**: ~2-3 minutes (depending on system)

**Output Models**:
- `models/svm_model.joblib` - GA-optimized model (used by the app)
- `models/svm_baseline_model.joblib` - Baseline model for comparison
- `models/scaler.joblib` - Feature scaler
- `models/encoder.joblib` - Label encoder
- `models/feature_mask.joblib` - Selected feature mask

### Running the Streamlit App

Launch the web application:

```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

## 💻 Usage

### Using the Streamlit App

1. Start the application: `streamlit run app.py`
2. Enter a password in the input field
3. Click "Analyze Password" or press Enter
4. View the strength prediction (Weak/Medium/Strong)
5. Check confidence scores and detailed recommendations
6. Review password statistics (length, diversity, character types)

### Example Predictions

- **Weak Passwords**: `password123`, `12345678`, `qwerty`, `abc123`
- **Medium Passwords**: `MyPass123`, `Secure2023`, `Password1`
- **Strong Passwords**: `P@ssw0rd#2024!`, `Tr0ub4dor&3`, `S3cur3#P@ss`

## 📁 Project Structure

```
password-strength-classification/
├── app.py                      # Streamlit GUI application
├── train_model.py              # Model training script with GA optimization
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore file
├── src/
│   ├── __init__.py
│   └── feature_extractor.py   # Feature extraction module (20 features)
├── models/                     # Saved models (created after training)
│   ├── svm_model.joblib
│   ├── svm_baseline_model.joblib
│   ├── scaler.joblib
│   ├── encoder.joblib
│   └── feature_mask.joblib
└── data/                       # Dataset folder
    └── password_strength.csv   # Training dataset
```

## 🔬 Technical Details

### Feature Extraction

The system extracts **20 numerical features** from each password:

**Basic Features**:
- Length, unique characters, character diversity
- Counts: lowercase, uppercase, digits, special characters, letters
- Ratios: letters to digits, vowel ratio

**Advanced Features**:
- Maximum character repetition
- Maximum consecutive digits/letters
- Information entropy (Shannon entropy)
- ASCII sum and variance
- Keyboard distance (adjacent key patterns)
- Common word/pattern detection
- Reversed word detection

### Genetic Algorithm Configuration

- **Population Size**: 20 individuals
- **Generations**: 40
- **Crossover Probability**: 0.8
- **Mutation Probability**: 0.1
- **Minimum Features**: 2
- **Fitness Function**: 3-fold cross-validation accuracy
- **Selection**: Tournament selection (tournament size: 3)
- **Crossover**: Two-point crossover
- **Mutation**: Bit-flip mutation

### Model Architecture

- **Algorithm**: Support Vector Machine (SVM)
- **Kernel**: Radial Basis Function (RBF)
- **C Parameter**: 1.0
- **Gamma**: 'scale' (automatic scaling)
- **Classes**: 
  - 0 = Weak
  - 1 = Medium
  - 2 = Strong

### Dataset

- **Original Size**: 669,640 passwords
- **Processed Size**: 3,000 passwords (balanced: 1,000 per class)
- **Train/Test Split**: 80/20 (2,400 training, 600 testing)
- **Preprocessing**: StandardScaler normalization

## 📈 Performance Metrics

### Baseline Model (20 Features)
- **Accuracy**: 99.17%
- **Training Time**: ~0.01 seconds
- **Prediction Time**: < 1 millisecond

### GA-Optimized Model (11 Features)
- **Accuracy**: 99.67% (improved by 0.5%)
- **Training Time**: ~0.05 seconds
- **Prediction Time**: < 1 millisecond
- **Feature Reduction**: 45% (20 → 11 features)

## 🛠️ Development

### Key Components

- **`src/feature_extractor.py`**: Core feature extraction logic with 20 features
- **`train_model.py`**: Complete training pipeline with GA optimization
- **`app.py`**: Streamlit web application with interactive UI

### Extending the Project

To add new features or modify the model:

1. Edit `src/feature_extractor.py` to add new feature extraction functions
2. Update `FEATURE_COLUMNS` list
3. Retrain the model using `train_model.py`
4. The Streamlit app will automatically use the new model

### Reproducibility

The project uses a fixed random state (`RANDOM_STATE = 74`) for reproducibility. All results should be consistent across runs.

## 📝 License

This project is open source and available for educational purposes.

## 👥 Contributors

- **Abdelhamid Farhat** - [@mido-io](https://github.com/mido-io)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or issues, please open an issue on the repository.

---

**Note**: This project is for educational purposes. For production password strength checking, consider using established libraries and security best practices.

