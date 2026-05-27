import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from views.home import show_home
from views.dataset_page import show_dataset
from views.training_page import show_training
from views.prediction_page import show_prediction

# Page Configuration - Expand the sidebar space back to normal layout
st.set_page_config(
    page_title="Loan Approval Prediction Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load External Styling
def load_css():
    try:
        with open("assets/style.css") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass

load_css()

# Initialize Session Data Tracking Storage 
if "raw_df" not in st.session_state:
    st.session_state["raw_df"] = None
if "processed_df" not in st.session_state:
    st.session_state["processed_df"] = None
if "feature_cols" not in st.session_state:
    st.session_state["feature_cols"] = []
if "target_col" not in st.session_state:
    st.session_state["target_col"] = None

# --- SIDEBAR NAVIGATION CONTROL CENTER ---
st.sidebar.title("Navigation Workspace")

menu = st.sidebar.radio(
    "Go To:",
    [
        "Home",
        "Dataset",
        "Model Training",
        "Prediction"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Data Upload Management")
uploaded_file = st.sidebar.file_uploader(
    "Upload Business Dataset (CSV or Excel)", 
    type=["csv", "xlsx"]
)

# Automated Background Preprocessing
if uploaded_file is not None and st.session_state["raw_df"] is None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        st.session_state["raw_df"] = df.copy()
        
        proc_df = df.copy()
        
        # Handle Missing Values & Encode Features automatically in background
        for col in proc_df.columns:
            if proc_df[col].dtype == object or proc_df[col].dtype.name == 'category':
                proc_df[col] = proc_df[col].fillna(proc_df[col].mode().iloc[0] if not proc_df[col].mode().empty else "Unknown")
                le = LabelEncoder()
                proc_df[col] = le.fit_transform(proc_df[col].astype(str))
            else:
                proc_df[col] = proc_df[col].fillna(proc_df[col].mean())
        
        st.session_state["processed_df"] = proc_df
        st.session_state["target_col"] = proc_df.columns[-1]
        st.session_state["feature_cols"] = [c for c in proc_df.columns if c != proc_df.columns[-1]]
        st.sidebar.success("Dataset optimized successfully.")
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Error parsing dataset: {e}")

# --- GLOBAL TITLE HEADERS AREA ---
st.title("Business Intelligence Predictive Modeling Application")
st.markdown("Automated loan approval evaluation using K-Nearest Neighbor (KNN), Support Vector Machine (SVM), and Artificial Neural Network (ANN) algorithms.")
st.markdown("---")

# --- MAIN ROUTING ENGINE LAYER ---
if menu == "Home":
    show_home()
else:
    # Restrict operational layers until background metrics arrays exist
    if st.session_state["raw_df"] is None:
        # Render a styled notice so CSS can customize its contrast/visibility
        warning_html = (
            "<div class='upload-warning'>"
            "<strong>Please upload a source business dataset file in the sidebar</strong> "
            "to unlock platform workflow views."
            "</div>"
        )
        st.markdown(warning_html, unsafe_allow_html=True)
    else:
        if menu == "Dataset":
            show_dataset()
        elif menu == "Model Training":
            show_training()
        elif menu == "Prediction":
            show_prediction()