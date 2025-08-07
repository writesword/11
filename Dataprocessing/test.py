import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
import numpy as np
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import os


# Assuming DSSMOTE is updated with fit_resample
class DSSMOTE:
    def __init__(self, k_neighbors=5, minority_percentage=0.3, target_ratio=0.25, random_state=None, noise_level=0.01,
                 clip=False, standardize=True):
        self.k_neighbors = k_neighbors
        self.minority_percentage = minority_percentage
        self.target_ratio = target_ratio
        self.random_state = random_state
        self.noise_level = noise_level
        self.clip = clip
        self.standardize = standardize
        self.scaler = StandardScaler() if standardize else None
        self.random_state_ = np.random.RandomState(random_state)

    def fit_resample(self, X, y):
        if self.standardize:
            X = self.scaler.fit_transform(X)

        classes, counts = np.unique(y, return_counts=True)
        majority_class = classes[np.argmax(counts)]
        majority_count = np.max(counts)
        minority_indices = np.argsort(counts)[:max(1, int(len(classes) * self.minority_percentage))]
        minority_classes = classes[minority_indices]

        X_resampled = X.copy()
        y_resampled = y.copy()

        for minority_class in minority_classes:
            minority_indices = y == minority_class
            X_min = X[minority_indices]
            y_min = y[minority_indices]
            current_count = len(X_min)
            target_count = int(majority_count * self.target_ratio)
            N_syn = max(0, target_count - current_count)

            if N_syn <= 0 or len(X_min) < 2:
                continue

            from sklearn.neighbors import NearestNeighbors
            effective_k = min(self.k_neighbors, len(X_min) - 1)
            nn = NearestNeighbors(n_neighbors=effective_k + 1)
            nn.fit(X_min)
            distances, indices = nn.kneighbors(X_min)
            avg_distances = np.mean(distances[:, 1:], axis=1)
            weights = avg_distances if np.sum(avg_distances) > 0 else np.ones(len(X_min))
            probabilities = weights / np.sum(weights)

            synthetic_samples = []
            for _ in range(N_syn):
                idx = self.random_state_.choice(len(X_min), p=probabilities)
                x_i = X_min[idx]
                nn_idx = self.random_state_.choice(indices[idx, 1:])
                x_j = X_min[nn_idx]
                lambda_val = self.random_state_.uniform(0, 1)
                x_new = x_i + lambda_val * (x_j - x_i)
                if self.noise_level > 0:
                    x_new += self.random_state_.normal(0, self.noise_level, x_new.shape)
                if self.clip:
                    x_new = np.clip(x_new, X.min(axis=0), X.max(axis=0))
                synthetic_samples.append(x_new)

            if synthetic_samples:
                X_resampled = np.vstack((X_resampled, synthetic_samples))
                y_resampled = np.hstack((y_resampled, np.full(N_syn, minority_class)))

        if self.standardize:
            X_resampled = self.scaler.inverse_transform(X_resampled)
        return X_resampled, y_resampled

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self


def select_top_features(X, y, n_features=50):
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=150, max_depth=20, random_state=42)
    rf.fit(X, y)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    return X.columns[indices[:n_features]]


def save_top_features(top_features, file_path='D:/Bysj/djangoProject/model/top_features.pkl'):
    joblib.dump(top_features, file_path)
    print(f"Top features saved to {file_path}")


def load_top_features(file_path='D:/Bysj/djangoProject/model/top_features.pkl'):
    if os.path.exists(file_path):
        top_features = joblib.load(file_path)
        print(f"Top features loaded from {file_path}")
        return top_features
    return None


def model_training_random_forest_with_smote(file_path, smote=2, save_sign=None, force_recompute=False, sample_frac=0.01,
                                            grid_search=True):
    # Load and sample data
    df = pd.read_csv(file_path, header=0, low_memory=False)
    df = df.sample(frac=sample_frac, random_state=42)
    print(f"Using {sample_frac * 100}% of dataset: {len(df)} records")

    # Process labels
    le = LabelEncoder()
    df['Label'] = le.fit_transform(df.iloc[:, -1].astype(str))
    df = df.drop(columns=df.columns[-2])

    # Handle inf/nan
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Split features and labels
    X = df.drop(columns=['Label'])
    y = df['Label']

    # Encode non-numeric features
    non_numeric_cols = X.select_dtypes(include=['object']).columns
    if len(non_numeric_cols) > 0:
        encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
        encoded_cols = encoder.fit_transform(X[non_numeric_cols])
        encoded_df = pd.DataFrame(encoded_cols, columns=encoder.get_feature_names_out(non_numeric_cols))
        X = pd.concat([X.drop(columns=non_numeric_cols), encoded_df], axis=1)

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # Feature selection
    top_features_file = 'D:/Bysj/djangoProject/model/top_features.pkl'
    top_features = load_top_features(top_features_file)
    if top_features is None or force_recompute:
        top_features = select_top_features(X_train, y_train, n_features=50)
        save_top_features(top_features, top_features_file)
    X_train = X_train[top_features]
    X_test = X_test[top_features]

    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Oversampling
    if smote == 0:
        print("No oversampling")
        X_train_resampled, y_train_resampled = X_train_scaled, y_train
    elif smote == 1:
        print("Using standard SMOTE")
        smote_obj = SMOTE(k_neighbors=5, random_state=42)
        X_train_resampled, y_train_resampled = smote_obj.fit_resample(X_train_scaled, y_train)
    elif smote == 2:
        print("Using DSSMOTE")
        dssmote = DSSMOTE(random_state=42)
        model = BalancedRandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1)

        if grid_search:
            pipeline = Pipeline([('dssmote', dssmote), ('rf', model)])
            param_grid = {
                'dssmote__k_neighbors': [3, 5, 7],
                'dssmote__minority_percentage': [0.2, 0.3],
                'dssmote__target_ratio': [0.2, 0.25]
            }
            grid = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1, verbose=1)
            grid.fit(X_train_scaled, y_train)
            print(f"Best params: {grid.best_params_}")
            model = grid.best_estimator_.named_steps['rf']
            X_train_resampled, y_train_resampled = grid.best_estimator_.named_steps['dssmote'].fit_resample(
                X_train_scaled, y_train)
        else:
            X_train_resampled, y_train_resampled = dssmote.fit_resample(X_train_scaled, y_train)
            model.fit(X_train_resampled, y_train_resampled)
    else:
        raise ValueError("smote must be 0, 1, or 2")

    # Train and predict
    if smote != 2 or not grid_search:
        model.fit(X_train_resampled, y_train_resampled)
    y_pred = model.predict(X_test_scaled)
    y_score = model.predict_proba(X_test_scaled) if hasattr(model, 'predict_proba') else None

    # Evaluate
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    roc_auc = roc_auc_score(y_test, y_score, multi_class='ovr') if y_score is not None else None
    print(f"Macro F1: {f1_macro:.4f} | Weighted F1: {f1_weighted:.4f}" +
          (f" | ROC-AUC: {roc_auc:.4f}" if roc_auc else ""))
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # Visualize
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap='Blues')
    plt.title('Confusion Matrix')
    plt.colorbar()
    plt.show()

    # Save model
    if save_sign:
        joblib.dump(model, 'D:/Bysj/djangoProject/model/model.pkl')
        joblib.dump(le, 'D:/Bysj/djangoProject/model/label_encoder.pkl')
        joblib.dump(scaler, 'D:/Bysj/djangoProject/model/scaler.pkl')
        joblib.dump(top_features, 'D:/Bysj/djangoProject/model/top_features.pkl')
        print("Model saved")


if __name__ == "__main__":
    file_path = r"D:\Bysj\djangoProject\model\data\final2.csv"
    model_training_random_forest_with_smote(file_path, smote=2, save_sign=False, force_recompute=False)