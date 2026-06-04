import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix
)


def evaluate_classification(model, X_test, y_test):
    """
    Run the trained model on test data it has never seen.
    Compute every classification metric we care about.

    y_pred = the model's predictions (what it thinks the answer is)
    y_test = the real answers (ground truth)

    We compare the two to get scores.
    """

    y_pred = model.predict(X_test)

    # For AUC we need probabilities, not just class predictions
    # Not every model supports predict_proba, so we handle that gracefully
    try:
        y_prob = model.predict_proba(X_test)

        # Binary classification → AUC uses probability of positive class
        # Multi-class → AUC uses one-vs-rest strategy
        if y_prob.shape[1] == 2:
            auc = roc_auc_score(y_test, y_prob[:, 1])
        else:
            auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')

    except AttributeError:
        # Model doesn't support predict_proba (e.g. basic SVM without probability=True)
        auc = None

    return {
        'Accuracy': round(accuracy_score(y_test, y_pred), 4),

        # weighted averaging accounts for class imbalance
        # it weights each class's score by how many samples it has
        'F1 Score': round(f1_score(y_test, y_pred, average='weighted', zero_division=0), 4),
        'Precision': round(precision_score(y_test, y_pred, average='weighted', zero_division=0), 4),
        'Recall': round(recall_score(y_test, y_pred, average='weighted', zero_division=0), 4),

        'AUC-ROC': round(auc, 4) if auc is not None else 'N/A',
        'Confusion Matrix': confusion_matrix(y_test, y_pred)
    }


def evaluate_regression(model, X_test, y_test):
    """
    Regression metrics — we're predicting a number, not a category.

    RMSE (Root Mean Squared Error):
    - Average error in the same units as your target
    - If predicting house prices in rupees, RMSE is in rupees
    - Lower is better
    - Penalises big errors more than small ones (because we square them)

    MAE (Mean Absolute Error):
    - Also in original units
    - More robust to outliers than RMSE
    - Lower is better

    R² (R-squared):
    - Between 0 and 1 (can be negative for very bad models)
    - 0.85 means the model explains 85% of the variation in the target
    - Higher is better
    - 1.0 = perfect, 0 = no better than just guessing the mean
    """

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)  # square root brings it back to original units

    return {
        'R²': round(r2_score(y_test, y_pred), 4),
        'RMSE': round(rmse, 4),
        'MAE': round(mean_absolute_error(y_test, y_pred), 4)
    }


def evaluate_all_models(results, X_test, y_test, problem_type):
    """
    Loop through every trained model and evaluate it.
    Combines CV scores from trainer.py with test set scores here.

    Final structure per model:
    {
        'model': <fitted model>,
        'cv_mean': 0.914,
        'cv_std': 0.011,
        'training_time': 1.23,
        'test_metrics': { 'Accuracy': 0.92, 'F1 Score': 0.91, ... }
    }
    """

    for name, result in results.items():
        model = result['model']

        if problem_type == 'classification':
            test_metrics = evaluate_classification(model, X_test, y_test)
        else:
            test_metrics = evaluate_regression(model, X_test, y_test)

        # Add test metrics into the existing result dict
        results[name]['test_metrics'] = test_metrics

    return results