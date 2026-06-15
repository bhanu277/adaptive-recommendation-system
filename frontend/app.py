import streamlit as st
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Adaptive Recommendation System",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Adaptive Recommendation System")

st.markdown("""
### Deep Learning Powered Recommendation Engine

Features:
- LSTM Recommendation Model
- Concept Drift Simulation
- Personalized Recommendations
- FastAPI Backend
- Streamlit Dashboard
""")

# =====================================
# Sidebar
# =====================================

st.sidebar.title("User Settings")

user_id = st.sidebar.number_input(
    "User ID",
    min_value=1,
    max_value=1000,
    value=25
)

# =====================================
# Recommendation Section
# =====================================

if st.button("🚀 Get Recommendations"):

    try:

        response = requests.get(
            f"{API_URL}/recommend-items/{user_id}"
        )

        data = response.json()

        st.success(
            "Recommendation Generated Successfully"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "User ID",
                data["user_id"]
            )

        with col2:

            st.metric(
                "Predicted Interest",
                data["predicted_interest"]
            )

        st.subheader(
            "🎯 Personalized Recommendations"
        )

        st.success(
            f"Predicted Interest: {data['predicted_interest']}"
        )

        df = pd.DataFrame({
            "Item ID":
                data["recommended_items"]
        })

        st.dataframe(
            df,
            use_container_width=True
        )

    except Exception as e:

        st.error(str(e))
# =====================================
# Model Performance
# =====================================

st.markdown("---")

st.subheader("📊 Model Performance")

performance = pd.DataFrame({

    "Model": [
        "LSTM",
        "Transformer"
    ],

    "Accuracy": [
        30.34,
        29.74
    ]
})

st.bar_chart(
    performance.set_index(
        "Model"
    )
)

st.dataframe(
    performance,
    use_container_width=True
)

# =====================================
# Drift Statistics
# =====================================

st.markdown("---")

st.subheader("📈 Drift Statistics")
st.markdown("---")

st.subheader("📌 Project Statistics")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Users",
        "1000"
    )

with col2:
    st.metric(
        "Items",
        "5000"
    )

with col3:
    st.metric(
        "Interactions",
        "100000"
    )

drift_df = pd.DataFrame({

    "Metric": [
        "Interactions",
        "Drift Events",
        "Users",
        "Categories"
    ],

    "Value": [
        100000,
        402,
        1000,
        13
    ]
})

st.dataframe(
    drift_df,
    use_container_width=True
)

# =====================================
# Footer
# =====================================

st.markdown("---")

st.info(
    "Adaptive Recommendation System | "
    "ML + DL + FastAPI + Streamlit"
)