import streamlit as st
import pandas as pd

def show_dataset():
    st.header("Dataset Explorer")
    
    df = st.session_state["raw_df"]
    proc_df = st.session_state["processed_df"]
    
    # Ensure data exists
    if df is None or proc_df is None:
        st.error("❌ No dataset loaded. Please upload a file in the sidebar first.")
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Data Blueprint Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
    with col2:
        st.subheader("System Configurations")
        cols = df.columns.tolist()
        
        current_idx = cols.index(st.session_state["target_col"]) if st.session_state["target_col"] in cols else len(cols)-1
        chosen_target = st.selectbox("Designate Target Classification Feature:", options=cols, index=current_idx)
        
        if chosen_target != st.session_state["target_col"]:
            st.session_state["target_col"] = chosen_target
            st.session_state["feature_cols"] = [c for c in cols if c != chosen_target]
            st.success(f"✅ Target reconfigured to: {chosen_target}")
            st.rerun()
            
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write(f"**Total Features Selected:** {len(st.session_state['feature_cols'])}")
        st.write(f"**Observations Count:** {df.shape[0]}")
        st.write(f"**Missing Values Resolved:** {df.isna().sum().sum()}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Feature Attributes Specification")
    
    meta_df = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Null Values": df.isna().sum(),
        "Unique Profiles": df.nunique()
    })
    st.table(meta_df)
    
    st.info("✅ Configuration complete! You can now proceed to **Model Training** from the sidebar menu.")