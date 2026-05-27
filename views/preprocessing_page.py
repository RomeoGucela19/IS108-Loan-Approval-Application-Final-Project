import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def show_preprocessing(uploaded_file):
    st.header("Preprocessing")
    st.write("This page applies lightweight, reversible transformations for quick experiments.")

    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        return

    st.subheader("Missing values")
    miss = df.isna().sum()
    st.write(miss[miss>0])

    st.subheader("Categorical columns")
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    st.write(cat_cols)

    st.markdown("---")
    st.write("Automatic encoding: label-encode categorical columns and fill numeric NaNs with 0.")
    if st.button("Apply quick preprocessing"):
        df_proc = df.copy()
        for c in cat_cols:
            df_proc[c] = LabelEncoder().fit_transform(df_proc[c].astype(str))
        df_proc = df_proc.fillna(0)
        st.success("Preprocessing applied (in-memory preview)")
        st.dataframe(df_proc.head())
    else:
        st.info("No changes applied yet. Use this for quick experiments; save transformations in your own script if needed.")
