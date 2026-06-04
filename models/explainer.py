import numpy as np
import shap
import matplotlib.pyplot as plt
import streamlit as st


def get_shap_explainer(model, X_train, model_name):
    tree_models = [
        'Random Forest', 'XGBoost', 'Decision Tree',
        'Gradient Boosting', 'Extra Trees', 'AdaBoost'
    ]
    linear_models = [
        'Logistic Regression', 'Linear Regression',
        'Ridge Regression', 'Lasso Regression'
    ]

    X_train_float = X_train.astype(float)

    if model_name in tree_models:
        explainer = shap.TreeExplainer(model)
    elif model_name in linear_models:
        explainer = shap.LinearExplainer(model, X_train_float)
    else:
        background = shap.sample(X_train_float, min(100, X_train_float.shape[0]))
        explainer = shap.KernelExplainer(model.predict, background)

    return explainer


def compute_shap_values(explainer, X_test):
    X_test_float = X_test.astype(float)
    shap_values = explainer.shap_values(X_test_float)

    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    return shap_values, X_test_float


def plot_shap_bar(shap_values, feature_names):
    try:
        fig, ax = plt.subplots(figsize=(10, 6))
        mean_shap = np.abs(shap_values).mean(axis=0)

        min_len = min(len(mean_shap), len(feature_names))
        mean_shap = mean_shap[:min_len]
        names = feature_names[:min_len]

        sorted_idx = np.argsort(mean_shap)
        sorted_features = [names[i] for i in sorted_idx]
        sorted_values = mean_shap[sorted_idx]

        ax.barh(sorted_features, sorted_values, color='steelblue')
        ax.set_xlabel('Mean |SHAP Value|')
        ax.set_title('Feature Importance (SHAP)')
        plt.tight_layout()
        st.pyplot(fig)
        plt.clf()
    except Exception as e:
        st.warning(f"Bar plot error: {e}")


def plot_shap_summary(shap_values, X_test, feature_names):
    try:
        min_len = min(shap_values.shape[1], len(feature_names))
        trimmed_names = feature_names[:min_len]
        trimmed_shap = shap_values[:, :min_len]
        trimmed_X = X_test[:, :min_len]

        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(
            trimmed_shap,
            trimmed_X,
            feature_names=trimmed_names,
            show=False
        )
        st.pyplot(fig)
        plt.clf()
    except Exception as e:
        st.warning(f"Summary plot error: {e}")


def plot_shap_waterfall(explainer, X_test, feature_names, sample_idx=0):
    try:
        explanation = explainer(X_test[sample_idx:sample_idx+1].astype(float))

        fig, ax = plt.subplots(figsize=(10, 6))

        # Handle multi-output models — take class 1 for binary classification
        if hasattr(explanation, 'values') and explanation.values.ndim == 3:
            single = shap.Explanation(
                values=explanation.values[0, :, 1],
                base_values=explanation.base_values[0, 1],
                data=explanation.data[0],
                feature_names=feature_names[:explanation.values.shape[1]]
            )
        else:
            single = explanation[0]

        shap.plots.waterfall(single, show=False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.clf()

    except Exception as e:
        st.warning(f"Waterfall plot unavailable for this model type: {e}")


def run_shap_analysis(model, model_name, X_train, X_test, feature_names):
    st.subheader("🔍 SHAP Explainability")
    st.write("""
    **What is SHAP?** It shows you *why* the model made each prediction
    by measuring how much each feature contributed to the result.
    """)

    try:
        with st.spinner("Computing SHAP values..."):
            explainer = get_shap_explainer(model, X_train, model_name)
            shap_values, X_test_float = compute_shap_values(explainer, X_test)

        st.write("#### Feature Importance (Bar Plot)")
        plot_shap_bar(shap_values, feature_names)

        st.write("#### Feature Impact Summary")
        plot_shap_summary(shap_values, X_test_float, feature_names)

        st.write("#### Single Prediction Breakdown (Waterfall)")
        st.write("Explaining the first prediction in the test set:")
        plot_shap_waterfall(explainer, X_test_float, feature_names)

    except Exception as e:
        st.error(f"SHAP analysis failed: {e}")
        st.info("This can happen with some model/data combinations.")