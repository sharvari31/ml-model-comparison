import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer


def identify_column_types(df, target_col):
    """
    Look at every column in the dataframe and sort them into two buckets:
    - numerical: numbers (age, salary, temperature)
    - categorical: text or low-unique-count numbers (city, gender, yes/no)

    We skip the target column because that's what we're predicting,
    not an input feature.
    """
    numerical_cols = []
    categorical_cols = []

    for col in df.columns:
        if col == target_col:
            continue  # skip the target, we only process features here

        if df[col].dtype in ['int64', 'float64']:
            # If a numeric column has very few unique values (like 0/1 or 1/2/3),
            # treat it as categorical — it's probably a code, not a real number
            if df[col].nunique() <= 10:
                categorical_cols.append(col)
            else:
                numerical_cols.append(col)
        else:
            # Anything non-numeric (object, string, bool) is categorical
            categorical_cols.append(col)

    return numerical_cols, categorical_cols


def build_preprocessor(numerical_cols, categorical_cols):
    """
    Build a sklearn Pipeline — think of it as an assembly line.
    Data goes in one end, clean data comes out the other.

    For NUMERICAL columns, two steps:
    1. Imputer → fill missing values with the median of that column
       (median is better than mean because it's not affected by outliers)
    2. Scaler → StandardScaler brings all numbers to the same scale
       (mean=0, std=1) so no column dominates just because it's bigger

    For CATEGORICAL columns, two steps:
    1. Imputer → fill missing values with the most frequent value
    2. OrdinalEncoder → convert text to numbers (Mumbai→0, Delhi→1, etc.)
       We use handle_unknown='use_encoded_value' so unseen values don't crash

    ColumnTransformer applies the right pipeline to the right columns.
    Everything else (columns we didn't specify) gets dropped — 'drop'.
    """

    numerical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    # ColumnTransformer applies the right pipeline to the right columns
    preprocessor = ColumnTransformer(transformers=[
        ('numerical', numerical_pipeline, numerical_cols),
        ('categorical', categorical_pipeline, categorical_cols)
    ], remainder='drop')  # drop any columns we didn't explicitly handle

    return preprocessor


def encode_target(y):
    """
    The target column also needs encoding if it's text.
    Example: "Yes"/"No" → 1/0, "Cat"/"Dog"/"Bird" → 0/1/2

    LabelEncoder does this. We return both the encoded target
    AND the encoder object (so we can decode predictions later).
    """
    if y.dtype == 'object' or y.dtype.name == 'category':
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        return y_encoded, le
    else:
        # Already numeric, no encoding needed
        return y.values, None


def detect_problem_type(y):
    """
    Figure out automatically: are we doing Classification or Regression?

    Rule of thumb:
    - If target is text → Classification (predicting a category)
    - If target is numeric with few unique values (≤10) → Classification
    - If target is numeric with many unique values → Regression (predicting a number)
    """
    if y.dtype == 'object' or y.dtype.name == 'category':
        return 'classification'
    elif y.nunique() <= 10:
        return 'classification'
    else:
        return 'regression'


def preprocess_data(df, target_col):
    """
    Master function — this is the only one app.py will call.
    It orchestrates everything above and returns clean, model-ready data.

    Returns:
    - X_processed: clean feature matrix (numpy array)
    - y_processed: encoded target array
    - preprocessor: fitted pipeline (needed to transform new data later)
    - label_encoder: the target encoder (None if target was already numeric)
    - problem_type: 'classification' or 'regression'
    - feature_names: list of column names after preprocessing
    """

    # Separate features (X) from target (y)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Drop columns where more than 50% of values are missing
    # These columns have too little data to be useful
    threshold = len(X) * 0.5
    X = X.dropna(thresh=threshold, axis=1)

    # Identify which columns are numerical vs categorical
    numerical_cols, categorical_cols = identify_column_types(X, target_col='')

    # Build the preprocessing pipeline
    preprocessor = build_preprocessor(numerical_cols, categorical_cols)

    # Apply the pipeline: fit on data AND transform it
    # fit = learn the stats (what's the median? what categories exist?)
    # transform = actually apply the transformations
    X_processed = preprocessor.fit_transform(X)

    # Encode the target column
    y_processed, label_encoder = encode_target(y)

    # Detect problem type
    problem_type = detect_problem_type(y)

    # Build clean feature names for charts and SHAP later
    feature_names = numerical_cols + categorical_cols

    return X_processed, y_processed, preprocessor, label_encoder, problem_type, feature_names