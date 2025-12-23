# %% Import Libraries
import pandas as pd
import numpy as np
import sys
from sklearn.experimental import enable_iterative_imputer  # To support IterativeImputer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import f1_score, classification_report
from scipy.stats import randint
import argparse

# %% Preprocessing Function
def preprocess_data(train_data, test_data):
    """
    Preprocess the data by handling missing values, encoding, and scaling.
    Drops columns with high missing values and separates features by type.
    """
    # Drop columns with over 70% missing values
    threshold = 0.7
    cols_to_drop = train_data.columns[train_data.isnull().mean() > threshold]
    train_data = train_data.drop(columns=cols_to_drop)
    test_data = test_data.drop(columns=cols_to_drop)

    # Separate features and target
    X = train_data.drop(['UID', 'Target'], axis=1)
    y = train_data['Target']
    X_test = test_data.drop(['UID'], axis=1)

    # Identify numeric and categorical columns
    num_features = X.select_dtypes(include=[np.number]).columns
    cat_features = X.select_dtypes(exclude=[np.number]).columns

    # Encode target variable
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Preprocessing pipelines for numeric and categorical data
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),  # Mean imputation
        ('scaler', StandardScaler())  # Standard scaling
    ])
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent'))  # Fill missing values with mode
    ])

    # Column transformer that applies appropriate transformers to each feature type
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_features),
            ('cat', cat_transformer, cat_features)
        ]
    )

    return X, y_encoded, X_test, label_encoder, preprocessor, cols_to_drop

# %% Training and Hyperparameter Tuning
def train_and_tune_model(X_train, y_train, preprocessor):
    """
    Train and tune a Random Forest model using RandomizedSearchCV for hyperparameter optimization.
    """
    # Define the model
    model = RandomForestClassifier(random_state=42, class_weight='balanced')

    # Hyperparameter grid for randomized search
    param_grid = {
        'classifier__n_estimators': randint(50, 100),  
        'classifier__max_depth': [None, 10]  
    }

    # Create pipeline
    pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('classifier', model)])

    # Randomized search with cross-validation
    random_search = RandomizedSearchCV(
        pipeline, param_grid, n_iter=5, cv=3,  
        scoring='f1_macro', n_jobs=-1, random_state=42, verbose=1
    )

    # Train model
    random_search.fit(X_train, y_train)

    return random_search

# %% Model Evaluation
def evaluate_model(model, X_val, y_val, label_encoder):
    """
    Evaluate the model on validation data and display performance metrics.
    """
    y_val_pred = model.predict(X_val)
    print("Validation Macro F1-Score:", f1_score(y_val, y_val_pred, average='macro'))
    print(classification_report(y_val, y_val_pred, target_names=label_encoder.classes_))

# %% Make Predictions for Submission
def make_predictions(test_fname, predictions_fname, model, label_encoder, cols_to_drop):
    """
    Use the trained model to make predictions on external test data and save to CSV.
    """
    test_data = pd.read_csv(test_fname)
    test_data = test_data.drop(columns=cols_to_drop, errors='ignore')
    X_test = test_data.drop(['UID'], axis=1)
    X_test_transformed = model.named_steps['preprocessor'].transform(X_test)
    test_predictions = model.named_steps['classifier'].predict(X_test_transformed)
    test_labels = label_encoder.inverse_transform(test_predictions)
    submission = pd.DataFrame({'UID': test_data['UID'], 'Target': test_labels})
    submission.to_csv(predictions_fname, index=False)

# %% Train Function
def my_train_fn(train_file, test_file):
    """
    Training function that loads data, preprocesses, trains the model, and evaluates it.
    Returns the trained model, label encoder, and columns to drop.
    """
    # Load train and test data
    train_data = pd.read_csv(train_file)
    test_data = pd.read_csv(test_file)

    # Preprocess data
    X, y, X_test, label_encoder, preprocessor, cols_to_drop = preprocess_data(train_data, test_data)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Train and tune model
    model = train_and_tune_model(X_train, y_train, preprocessor)

    # Evaluate the model
    evaluate_model(model.best_estimator_, X_val, y_val, label_encoder)

    return model.best_estimator_, label_encoder, cols_to_drop

# %% Main Execution
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # parser.add_argument("--train-file", type=str, required=True, help="File path of train.csv")
    parser.add_argument("--test-file", type=str, required=True, help="File path of test.csv")
    parser.add_argument("--predictions-file", type=str, required=True, help="Save path for predictions (output.csv)")
    args = parser.parse_args()

    # Perform training
    model, label_encoder, cols_to_drop = my_train_fn("train.csv", args.test_file)

    # Perform evaluation and save predictions
    make_predictions("train.csv", args.predictions_file, model, label_encoder, cols_to_drop)

