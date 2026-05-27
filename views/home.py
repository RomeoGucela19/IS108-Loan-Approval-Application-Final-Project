import streamlit as st

def show_home():
    # Fixed: Combined the raw content cleanly into the hero container string to eliminate the empty bar
    st.markdown("""
    <div class="custom-hero">
        <h3>System Overview</h3>
        <p class="muted" style="font-size: 16px; margin: 0;">
            Welcome to the Predictive Modeling Workspace. This application guides you through an automated 
            Business Intelligence pipeline to evaluate loan approval constraints using pattern classification models.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Core Drivers Columns with New Custom Cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="custom-card">
            <h4>Core Algorithms</h4>
            <p class="muted">K-Nearest Neighbor (KNN)<br>Support Vector Machine (SVM)<br>Artificial Neural Network (ANN)</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="custom-card">
            <h4>Evaluation Engine</h4>
            <p class="muted">Comparative analysis using Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="custom-card">
            <h4>Business Application</h4>
            <p class="muted">Risk management automation, predictive loan eligibility scoring, and dataset distribution inspection.</p>
        </div>
        """, unsafe_allow_html=True)

    st.subheader('Operational Steps')
    st.write('1. **Upload Dataset:** Provide a target business spreadsheet using the file widget in the sidebar.')
    st.write('2. **Explore Data:** Inspect shapes, data distributions, and designate parameters in the Dataset view.')
    st.write('3. **Train & Evaluate:** Run simultaneous evaluations across all three mandatory algorithms.')
    st.write('4. **Inference Execution:** Compute interactive sample classification mock runs based on model thresholds.')

    st.markdown("---")
    
    # Project Academic Specifications Grouped Formally
    st.subheader("Project Specifications & Integrity")
    st.markdown("""
    <div class="custom-card">
        <strong>Project Framework:</strong> Business Intelligence Predictive Modeling Platform<br>
        <strong>Course Requirement:</strong> Information Systems 108 (Intelligence Systems Final Project)<br>
        <strong>Academic Year:</strong> SY 2025-2026<br>
        <strong>Institution:</strong> College of Computing and Information Sciences, Caraga State University
        <hr style="border-color: #1F2937; margin: 16px 0;">
        <h5>Architectural Integrity Specifications</h5>
        <p class="muted" style="margin: 0;">
            The platform processes upstream data structures, evaluates features for multi-collinearity implicitly through vector scaling, and maps inputs across separate parametric estimation functions to determine loan approval prediction outcomes. Designed as a structural prototype for educational deployment and pipeline verification.
        </p>
    </div>
    """, unsafe_allow_html=True)