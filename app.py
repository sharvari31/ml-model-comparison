import streamlit as st
import pandas as pd
import numpy as np

from utils.preprocessor import preprocess_data, detect_problem_type
from utils.recommender import run_recommendation
from models.trainer import train_all_models
from models.evaluator import evaluate_all_models
from models.explainer import run_shap_analysis

st.set_page_config(
    page_title="ML Model Comparison Engine",
    page_icon="🤖",
    layout="wide"
)

if 'results' not in st.session_state:
    st.session_state.results = None
if 'trained' not in st.session_state:
    st.session_state.trained = False

st.title("🤖 ML Model Comparison Engine")
st.markdown("""
Upload any CSV dataset. Select your target column. Click **Run Analysis**.  
The engine trains every major ML model, compares performance, and recommends the best one — automatically.
""")
st.divider()

with st.sidebar:
    st.header("⚙️ Configuration")

    uploaded_file = st.file_uploader("Upload CSV Dataset", type=['csv'])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ Loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        target_col = st.selectbox(
            "Select Target Column",
            options=df.columns.tolist(),
            help="This is the column your models will learn to predict"
        )

        auto_type = detect_problem_type(df[target_col])

        problem_type = st.radio(
            "Problem Type",
            options=['classification', 'regression'],
            index=0 if auto_type == 'classification' else 1,
            help="Auto-detected from your target column. Override if needed."
        )

        st.info(f"Auto-detected: **{auto_type}**")

        run_button = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

    else:
        st.info("👆 Upload a CSV file to begin")
        run_button = False
        df = None
        target_col = None
        problem_type = None


if run_button and uploaded_file is not None:

    with st.spinner("🔄 Preprocessing data..."):
        try:
            X, y, preprocessor, label_encoder, detected_type, feature_names = preprocess_data(
                df, target_col
            )
            st.success("✅ Preprocessing complete")
        except Exception as e:
            st.error(f"Preprocessing failed: {e}")
            st.stop()

    with st.spinner("🏋️ Training all models... this may take a minute"):
        try:
            results, X_train, X_test, y_train, y_test = train_all_models(X, y, problem_type)
            st.success(f"✅ Trained {len(results)} models")
        except Exception as e:
            st.error(f"Training failed: {e}")
            st.stop()

    with st.spinner("📊 Evaluating models..."):
        results = evaluate_all_models(results, X_test, y_test, problem_type)

    st.session_state.results = results
    st.session_state.X_train = X_train
    st.session_state.X_test = X_test
    st.session_state.feature_names = feature_names
    st.session_state.problem_type = problem_type
    st.session_state.trained = True


if st.session_state.trained and st.session_state.results:

    results = st.session_state.results
    problem_type = st.session_state.problem_type
    feature_names = st.session_state.feature_names

    st.header("📊 Results")

    tab1, tab2, tab3 = st.tabs(["🏆 Model Comparison", "💡 Recommendation", "🔍 Explainability"])

    with tab1:
        st.subheader("Model Performance Comparison")

        rows = []
        for name, result in results.items():
            row = {
                'Model': name,
                'CV Score (mean)': result['cv_mean'],
                'CV Std (±)': result['cv_std'],
                'Training Time (s)': result['training_time'],
            }
            for metric, value in result['test_metrics'].items():
                if metric != 'Confusion Matrix':
                    row[metric] = value
            rows.append(row)

        comparison_df = pd.DataFrame(rows)

        st.dataframe(
            comparison_df.style.highlight_max(
                subset=['CV Score (mean)'],
                color='lightgreen'
            ),
            use_container_width=True
        )

        if problem_type == 'classification':
            st.subheader("Confusion Matrices")
            st.write("A confusion matrix shows predicted vs actual values for each model.")

            model_names = list(results.keys())
            for i in range(0, len(model_names), 3):
                cols = st.columns(3)
                for j, col in enumerate(cols):
                    if i + j < len(model_names):
                        name = model_names[i + j]
                        cm = results[name]['test_metrics'].get('Confusion Matrix')
                        if cm is not None:
                            with col:
                                st.write(f"**{name}**")
                                st.dataframe(
                                    pd.DataFrame(cm),
                                    use_container_width=True
                                )

    with tab2:
        best_model_name, recommendation_text = run_recommendation(results, problem_type)
        st.markdown(recommendation_text)

        best_metrics = results[best_model_name]['test_metrics']
        st.subheader("Best Model — Test Metrics")

        # Fixed: build display metrics first, then create exact number of columns
        display_metrics = {k: v for k, v in best_metrics.items() if k != 'Confusion Matrix'}
        metric_cols = st.columns(len(display_metrics))
        for i, (metric, value) in enumerate(display_metrics.items()):
            with metric_cols[i]:
                st.metric(label=metric, value=value)

    with tab3:
        best_model_name, _ = run_recommendation(results, problem_type)
        best_model = results[best_model_name]['model']

        st.write(f"Explaining predictions made by: **{best_model_name}**")

        run_shap_analysis(
            model=best_model,
            model_name=best_model_name,
            X_train=st.session_state.X_train,
            X_test=st.session_state.X_test,
            feature_names=feature_names
        )

st.divider()
st.markdown(
    "Built by **Sharvari Gajendragadkar** · "
    "[GitHub](https://github.com/sharvari31) · "
    "[LinkedIn](https://linkedin.com/in/sharvari-gajendragadkar)"
)