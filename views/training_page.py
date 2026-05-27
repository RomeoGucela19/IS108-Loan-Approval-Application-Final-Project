import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Mandatory Algorithms Implemented
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

def show_training():
    st.header("Predictive Model Training & Evaluation")
    st.write("Simultaneous training configuration across required analytical algorithms.")

    proc_df = st.session_state["processed_df"]
    features = st.session_state["feature_cols"]
    target = st.session_state["target_col"]

    # Validation checks
    if proc_df is None:
        st.error("❌ No dataset loaded. Please upload a file in the sidebar first.")
        return
    
    if not features or features is None or len(features) == 0:
        st.error("❌ No features available. Please go to the **Dataset** tab and select a target column. All other columns will become features.")
        return
    
    if target not in proc_df.columns:
        st.error(f"❌ Target column '{target}' not found in dataset.")
        return

    X = proc_df[features].copy()
    y = proc_df[target].copy()

    # Ensure X contains only numeric data
    X = X.select_dtypes(include=[np.number])
    
    if X.shape[1] == 0:
        st.error("❌ No numeric features found. Please ensure your dataset contains numeric columns.")
        return
    
    if X.shape[0] < 10:
        st.error("❌ Not enough data. Please ensure your dataset has at least 10 rows.")
        return

    # Handle cases where target variables are continuous floats by converting them to discrete labels
    if y.dtype == 'float64' or y.dtype == 'float32':
        y = y.astype(int)

    test_size = st.slider("Evaluation Partition Size (Test Split Proportion):", 0.1, 0.5, 0.2)
    
    # Feature Scaling (Crucial requirement for KNN, SVM, and ANN performance)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=test_size, random_state=42)

    # Validate split data
    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        st.error("❌ Insufficient data for train-test split. Please ensure your dataset has enough rows.")
        return

    # Initialize all three compulsory architectures
    models = {
        'K-Nearest Neighbor (KNN)': KNeighborsClassifier(n_neighbors=5),
        'Support Vector Machine (SVM)': SVC(kernel='rbf', probability=True),
        'Artificial Neural Network (ANN)': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    }

    if st.button("Run Model Process Comparison", type="primary"):
        st.markdown("### Performance Comparison Dashboard")
        
        results_records = []
        cols_layout = st.columns(3)

        for idx, (name, model) in enumerate(models.items()):
            with cols_layout[idx]:
                st.markdown(f'<div class="card"><h5>{name}</h5>', unsafe_allow_html=True)
                with st.spinner("Processing optimization loops..."):
                    try:
                        model.fit(X_train, y_train)
                        preds = model.predict(X_test)
                        
                        # Generate Rubric Metric Trackers
                        acc = accuracy_score(y_test, preds)
                        prec = precision_score(y_test, preds, average='weighted', zero_division=0)
                        rec = recall_score(y_test, preds, average='weighted', zero_division=0)
                        f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
                        cm = confusion_matrix(y_test, preds)
                        
                        results_records.append({
                            "Algorithm": name,
                            "Accuracy": acc,
                            "Precision": prec,
                            "Recall": rec,
                            "F1-Score": f1
                        })

                        st.metric("Accuracy Metric", f"{acc:.4f}")
                        st.write(f"**Precision:** {prec:.4f}")
                        st.write(f"**Recall:** {rec:.4f}")
                        st.write(f"**F1-Score:** {f1:.4f}")
                        
                        st.markdown("**Confusion Matrix:**")
                        st.write(cm)
                        
                    except Exception as e:
                        st.error(f"Execution Error: {e}")
                st.markdown('</div>', unsafe_allow_html=True)

        # Tabular Summary Comparison Table
        st.markdown("---")
        st.subheader("Aggregated Performance Evaluation Matrix")
        summary_df = pd.DataFrame(results_records)
        st.dataframe(summary_df.set_index("Algorithm"), use_container_width=True)
        
        best_model = summary_df.sort_values(by="Accuracy", ascending=False).iloc[0]
        st.success(f"Optimization Analysis Result: **{best_model['Algorithm']}** demonstrated highest validation classification capacity (**Accuracy: {best_model['Accuracy']:.4f}**).")