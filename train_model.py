"""
Model Training Script
Trains a GA-optimized SVM model for password strength classification.
"""

import pandas as pd
import numpy as np
import random
import joblib
import time
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from deap import base, creator, tools, algorithms
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from feature_extractor import get_features, FEATURE_COLUMNS

# Set Global Random State for Reproducibility
RANDOM_STATE = 74
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# GA Constants
POP_SIZE = 20
GENERATIONS = 40
CX_PROB = 0.8
MUT_PROB = 0.1
MIN_FEATURES = 2


def load_and_preprocess_data(data_path, samples_per_class=1000):
    """Load and preprocess the password dataset."""
    print(f"Loading dataset from {data_path}...")
    df_full = pd.read_csv(data_path, on_bad_lines='skip', engine='python')
    print(f"Original Dataset Size: {df_full.shape}")

    # Perform Balanced Sampling
    df = df_full.groupby('strength', group_keys=False, observed=True).apply(
        lambda x: x.sample(n=min(len(x), samples_per_class), random_state=RANDOM_STATE)
    )

    # Shuffle the dataset
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"\nFinal Dataset Size: {df.shape}")
    print("Class Distribution:")
    print(df['strength'].value_counts())
    print("-" * 50)

    # Extract features
    print("Extracting features...")
    features = df['password'].apply(lambda p: pd.Series(get_features(p)))
    features.columns = FEATURE_COLUMNS

    # Encode Labels & Normalize
    X = features.values
    y = df['strength'].values

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)  # Weak=0, Medium=1, Strong=2

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=RANDOM_STATE, stratify=y_encoded
    )

    print(f"Training Set: {X_train.shape}, Test Set: {X_test.shape}")
    print("Preprocessing Complete.\n")

    return X_train, X_test, y_train, y_test, X_scaled, y_encoded, scaler, encoder


def eval_features(individual, X_scaled, y_encoded):
    """Fitness function for GA - evaluates feature subset."""
    mask = np.array(individual, dtype=bool)
    if mask.sum() < MIN_FEATURES:
        return 0.0,  # Penalty for too few features

    # Use a subset of features
    X_sub = X_scaled[:, mask]

    # Quick CV for fitness (3-Fold)
    clf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=RANDOM_STATE)
    scores = cross_val_score(clf, X_sub, y_encoded, cv=3, scoring='accuracy')
    return scores.mean(),


def run_genetic_algorithm(X_scaled, y_encoded):
    """Run Genetic Algorithm for feature selection."""
    # DEAP Configuration
    if "FitnessMax" in creator.__dict__:
        del creator.FitnessMax
    if "Individual" in creator.__dict__:
        del creator.Individual

    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=len(FEATURE_COLUMNS))
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    # Create a closure to pass X_scaled and y_encoded
    def evaluate(individual):
        return eval_features(individual, X_scaled, y_encoded)
    
    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=1.0 / len(FEATURE_COLUMNS))
    toolbox.register("select", tools.selTournament, tournsize=3)

    # Run GA
    print("Starting Genetic Algorithm...")
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(3)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("max", np.max)

    pop, logbook = algorithms.eaSimple(
        pop, toolbox, cxpb=CX_PROB, mutpb=MUT_PROB,
        ngen=GENERATIONS, stats=stats, halloffame=hof, verbose=True
    )

    print("GA Completed.\n")
    return hof[0]


def train_baseline_model(X_train, X_test, y_train, y_test):
    """Train baseline SVM with all features."""
    print("Training Baseline SVM (All Features)...")
    svm_baseline = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=RANDOM_STATE)

    t0 = time.time()
    svm_baseline.fit(X_train, y_train)
    t1 = time.time()

    # Evaluation
    y_pred_base = svm_baseline.predict(X_test)
    acc_base = accuracy_score(y_test, y_pred_base)
    prec_base, recall_base, f1_base, _ = precision_recall_fscore_support(y_test, y_pred_base, average='weighted')

    print(f"Baseline Training Time: {t1 - t0:.2f}s")
    print(f"Baseline Accuracy: {acc_base:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred_base))
    print("-" * 50)

    return svm_baseline, acc_base, f1_base, prec_base, recall_base


def train_reduced_model(X_train, X_test, y_train, y_test, best_ind):
    """Train SVM with GA-selected features."""
    mask = np.array(best_ind, dtype=bool)
    selected_feats_names = [f for f, m in zip(FEATURE_COLUMNS, mask) if m]

    print(f"Selected {sum(mask)} Features: {selected_feats_names}\n")

    # Subset Data
    X_train_r = X_train[:, mask]
    X_test_r = X_test[:, mask]

    # Retrain SVM
    svm_reduced = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=RANDOM_STATE, probability=True)

    t0 = time.time()
    svm_reduced.fit(X_train_r, y_train)
    t1 = time.time()

    # Evaluate
    y_pred_r = svm_reduced.predict(X_test_r)
    acc_r = accuracy_score(y_test, y_pred_r)
    prec_r, recall_r, f1_r, _ = precision_recall_fscore_support(y_test, y_pred_r, average='weighted')

    print(f"Reduced Training Time: {t1 - t0:.2f}s")
    print(f"Reduced Accuracy: {acc_r:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred_r))
    print("-" * 50)

    return svm_reduced, mask, acc_r, f1_r, prec_r, recall_r


def main():
    """Main training pipeline."""
    # Check if data file exists
    data_path = 'data/password_strength.csv'
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        print("Please download the password_strength.csv file and place it in the data/ folder.")
        print("You can find datasets at: https://www.kaggle.com/datasets/bhavikbb/password-strength-classifier-dataset")
        return

    # Load and preprocess data
    X_train, X_test, y_train, y_test, X_scaled, y_encoded, scaler, encoder = load_and_preprocess_data(data_path)

    # Train baseline model
    svm_baseline, acc_base, f1_base, prec_base, recall_base = train_baseline_model(X_train, X_test, y_train, y_test)

    # Run Genetic Algorithm
    best_ind = run_genetic_algorithm(X_scaled, y_encoded)

    # Train reduced model
    svm_reduced, mask, acc_r, f1_r, prec_r, recall_r = train_reduced_model(
        X_train, X_test, y_train, y_test, best_ind
    )

    # Save models and preprocessors
    os.makedirs('models', exist_ok=True)
    
    # Save GA-optimized model (main model for app)
    joblib.dump(svm_reduced, 'models/svm_model.joblib')
    joblib.dump(scaler, 'models/scaler.joblib')
    joblib.dump(encoder, 'models/encoder.joblib')
    joblib.dump(mask, 'models/feature_mask.joblib')
    
    # Save baseline model for comparison
    joblib.dump(svm_baseline, 'models/svm_baseline_model.joblib')
    
    print("\n" + "=" * 50)
    print("Models saved successfully!")
    print("=" * 50)
    print("\nSaved Models:")
    print("  - models/svm_model.joblib (GA-optimized)")
    print("  - models/svm_baseline_model.joblib (Baseline)")
    print("  - models/scaler.joblib")
    print("  - models/encoder.joblib")
    print("  - models/feature_mask.joblib")
    print("\nPerformance Comparison:")
    print(f"Baseline (20 Features) - Accuracy: {acc_base:.4f}, F1: {f1_base:.4f}")
    print(f"GA-Reduced ({sum(mask)} Features) - Accuracy: {acc_r:.4f}, F1: {f1_r:.4f}")


if __name__ == "__main__":
    main()

