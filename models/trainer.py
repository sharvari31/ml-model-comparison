import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                               GradientBoostingClassifier, GradientBoostingRegressor,
                               ExtraTreesClassifier, ExtraTreesRegressor,
                               AdaBoostClassifier)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import train_test_split, cross_val_score
import time  # we'll use this to measure how long each model takes to train


def get_models(problem_type):
    """
    Return a dictionary of all models we want to compare.
    Key = model name (for display), Value = the model object.

    We use default hyperparameters for now — meaning we let sklearn
    pick reasonable starting values. Later projects will teach you
    how to tune these (GridSearchCV, RandomizedSearchCV).

    random_state=42 means the randomness is fixed — you get the same
    result every run. 42 is just a convention (Hitchhiker's Guide joke).
    """

    if problem_type == 'classification':
        return {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            # max_iter=1000 because default 100 sometimes doesn't converge

            'Decision Tree': DecisionTreeClassifier(random_state=42),

            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            # n_estimators=100 means 100 trees in the forest

            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),

            'XGBoost': XGBClassifier(n_estimators=100, random_state=42,
                                      eval_metric='logloss', verbosity=0),
            # verbosity=0 silences XGBoost's training logs

            'SVM': SVC(probability=True, random_state=42),
            # probability=True lets SVM output probabilities, needed for AUC score

            'KNN': KNeighborsClassifier(n_neighbors=5),
            # n_neighbors=5 — looks at 5 closest data points to make a decision

            'Naive Bayes': GaussianNB(),
            # No random_state needed — Naive Bayes has no randomness

            'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=42),

            'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42)
        }

    else:  # regression
        return {
            'Linear Regression': LinearRegression(),

            'Ridge Regression': Ridge(alpha=1.0),
            # alpha controls regularisation strength — prevents overfitting
            # higher alpha = simpler model

            'Lasso Regression': Lasso(alpha=1.0),
            # Like Ridge but can shrink some feature weights to exactly 0
            # (automatic feature selection)

            'Decision Tree': DecisionTreeRegressor(random_state=42),

            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),

            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),

            'XGBoost': XGBRegressor(n_estimators=100, random_state=42, verbosity=0),

            'SVR': SVR(),

            'KNN': KNeighborsRegressor(n_neighbors=5),

            'Extra Trees': ExtraTreesRegressor(n_estimators=100, random_state=42)
        }


def train_all_models(X, y, problem_type):
    """
    This is the main function — it:
    1. Splits data into train/test
    2. Trains every model
    3. Runs cross-validation on every model
    4. Records training time for each
    5. Returns everything for the evaluator to score

    Returns a dict like:
    {
        'Random Forest': {
            'model': <fitted model object>,
            'cv_scores': [0.91, 0.93, 0.90, 0.92, 0.91],
            'training_time': 1.23
        },
        ...
    }
    """

    # Split data — stratify ensures class balance is preserved in both splits
    # e.g. if 30% of data is class 1, both train and test will be ~30% class 1
    if problem_type == 'classification':
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        # Regression has no classes to stratify by
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    models = get_models(problem_type)
    results = {}

    for name, model in models.items():
        try:
            # Measure training time — useful for comparing fast vs slow models
            start_time = time.time()
            model.fit(X_train, y_train)
            training_time = round(time.time() - start_time, 3)

            # Cross-validation: split training data into 5 folds
            # Train on 4, test on 1, rotate 5 times, average the scores
            # This gives a much more honest accuracy estimate than one split
            cv_scoring = 'f1_weighted' if problem_type == 'classification' else 'r2'
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring=cv_scoring)

            results[name] = {
                'model': model,
                'cv_scores': cv_scores,
                'cv_mean': round(np.mean(cv_scores), 4),
                'cv_std': round(np.std(cv_scores), 4),
                'training_time': training_time
            }

        except Exception as e:
            # Some models fail on certain data types — we skip instead of crashing
            print(f"Model {name} failed: {e}")
            continue

    return results, X_train, X_test, y_train, y_test