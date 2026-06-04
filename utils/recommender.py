def get_best_model(results, problem_type):
    """
    Pick the best model based on CV score (mean) and stability (std).

    We use a simple scoring formula:
        final_score = cv_mean - (cv_std * 0.5)

    Why subtract std?
    A model with cv_mean=0.92, cv_std=0.08 is less trustworthy than
    a model with cv_mean=0.91, cv_std=0.01.
    The second model is more consistent — it won't surprise you in production.
    Multiplying by 0.5 means stability matters but doesn't completely
    override accuracy.
    """

    best_name = None
    best_score = -999  # start low so any real score beats it

    for name, result in results.items():
        # Penalise unstable models slightly
        adjusted_score = result['cv_mean'] - (result['cv_std'] * 0.5)

        if adjusted_score > best_score:
            best_score = adjusted_score
            best_name = name

    return best_name


def get_model_personality(model_name):
    """
    Every model has strengths and weaknesses.
    This returns a plain English description of the winning model
    so users understand WHY it tends to work well.
    """

    personalities = {
        'Logistic Regression': (
            "simple and interpretable linear model. "
            "Works best when the relationship between features and target is roughly linear. "
            "Fast to train and easy to explain — great for baseline performance."
        ),
        'Decision Tree': (
            "rule-based model that makes yes/no decisions at each step. "
            "Very interpretable — you can visualise the exact rules it learned. "
            "Can overfit on small datasets but works well when patterns are clear."
        ),
        'Random Forest': (
            "ensemble of 100 decision trees that vote together. "
            "Reduces overfitting compared to a single tree by averaging many opinions. "
            "Works well on most datasets with minimal tuning — a reliable default choice."
        ),
        'Gradient Boosting': (
            "ensemble model where each tree learns from the previous tree's mistakes. "
            "Often achieves high accuracy but takes longer to train than Random Forest. "
            "Works well on structured tabular data."
        ),
        'XGBoost': (
            "optimised gradient boosting implementation — faster and often more accurate. "
            "Industry standard for structured data competitions. "
            "Handles missing values internally and is highly tunable."
        ),
        'SVM': (
            "model that finds the widest possible boundary between classes. "
            "Works well on smaller datasets and high-dimensional data. "
            "Can be slow on large datasets."
        ),
        'KNN': (
            "prediction based on the k nearest data points — no training required. "
            "Simple and intuitive but slow at prediction time on large datasets. "
            "Sensitive to feature scaling — which we handle in preprocessing."
        ),
        'Naive Bayes': (
            "probabilistic model based on Bayes theorem. "
            "Extremely fast and works surprisingly well on text and categorical data. "
            "Assumes features are independent — rarely true but often good enough."
        ),
        'Extra Trees': (
            "similar to Random Forest but with extra randomness in how splits are chosen. "
            "Often faster than Random Forest and less prone to overfitting. "
            "Good choice when Random Forest is already performing well."
        ),
        'AdaBoost': (
            "boosting model that focuses each new tree on the rows the previous tree got wrong. "
            "Sensitive to noisy data and outliers but powerful on clean datasets."
        ),
        'Linear Regression': (
            "foundational regression model that fits a straight line through the data. "
            "Fast, interpretable, and works well when relationships are linear."
        ),
        'Ridge Regression': (
            "linear regression with L2 regularisation — shrinks large coefficients. "
            "Prevents overfitting when many features are correlated with each other."
        ),
        'Lasso Regression': (
            "linear regression with L1 regularisation — can shrink some coefficients to zero. "
            "Performs automatic feature selection — useful when many features are irrelevant."
        ),
        'SVR': (
            "Support Vector Machine adapted for regression. "
            "Works well on smaller datasets and captures non-linear patterns with kernels."
        ),
    }

    return personalities.get(model_name, "strong performer on this dataset.")


def generate_recommendation(results, best_model_name, problem_type):
    """
    Write the plain English recommendation paragraph.

    This is what separates a good ML engineer from a great one —
    the ability to explain model choice to non-technical stakeholders.

    We include:
    - Which model won and its scores
    - Why it beat the runner-up specifically
    - What kind of model it is in plain English
    - A note about next steps (hyperparameter tuning)
    """

    best = results[best_model_name]
    cv_mean = best['cv_mean']
    cv_std = best['cv_std']
    train_time = best['training_time']

    # Find runner-up for comparison
    sorted_models = sorted(
        results.items(),
        key=lambda x: x[1]['cv_mean'] - (x[1]['cv_std'] * 0.5),
        reverse=True
    )

    # Runner-up is second in the sorted list
    runner_up_name = sorted_models[1][0] if len(sorted_models) > 1 else None
    runner_up = results[runner_up_name] if runner_up_name else None

    personality = get_model_personality(best_model_name)

    # Build the recommendation text
    recommendation = f"""
### ✅ Recommended Model: {best_model_name}

**Why this model?**

{best_model_name} achieved a cross-validation score of **{cv_mean:.3f} ± {cv_std:.3f}** — 
the highest adjusted score accounting for both accuracy and consistency.
"""

    if runner_up:
        runner_up_mean = runner_up['cv_mean']
        runner_up_std = runner_up['cv_std']
        recommendation += f"""
The runner-up, **{runner_up_name}**, scored {runner_up_mean:.3f} ± {runner_up_std:.3f}. 
{best_model_name} was selected because its stability-adjusted score was higher, 
meaning it is expected to generalise more reliably to new data.
"""

    recommendation += f"""
**About this model:**
{best_model_name} is a {personality}

**Training time:** {train_time}s

**What to do next:**
This result uses default hyperparameters. You can likely squeeze out more performance 
by tuning {best_model_name} with GridSearchCV or RandomizedSearchCV — 
adjusting parameters like tree depth, learning rate, or number of estimators.
"""

    return recommendation


def run_recommendation(results, problem_type):
    """
    Master function — app.py calls this one.
    Returns both the best model name and the full recommendation text.
    """

    best_model_name = get_best_model(results, problem_type)
    recommendation_text = generate_recommendation(results, best_model_name, problem_type)

    return best_model_name, recommendation_text