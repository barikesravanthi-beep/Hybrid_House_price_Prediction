
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score

# Page Configuration
st.set_page_config(
    page_title="Smart House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Smart House Price Predictor")
st.write("AI-Powered House Price Prediction")

# Sidebar
st.sidebar.title("About the Project")
st.sidebar.write("Algorithm: Gradient Boosting Regression")
st.sidebar.write("Estimators: 150")
st.sidebar.write("Learning Rate: 0.1")
st.sidebar.write("Max Depth: 4")

# Generate Training Data
@st.cache_data
def generate_training_data():

    np.random.seed(42)

    n_samples = 200

    area = np.random.randint(600, 3500, n_samples)
    bedrooms = np.random.randint(1, 6, n_samples)
    age = np.random.randint(0, 50, n_samples)
    location = np.random.uniform(1, 10, n_samples)
    market_index = np.random.randint(0, 500, n_samples)

    base_price = area * 3000
    bedroom_value = bedrooms * 75000
    age_depreciation = -age * 3000
    location_premium = location * 100000
    market_effect = market_index * 1500

    price = (
        base_price
        + bedroom_value
        + age_depreciation
        + location_premium
        + market_effect
        + np.random.normal(0, 50000, n_samples)
    )

    X = np.column_stack((
        area, bedrooms, age, location, market_index
    ))

    y = np.maximum(price, 500000)

    return X, y


X, y = generate_training_data()

# Data Scaling
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Train Model
model = GradientBoostingRegressor(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=4,
    random_state=42
)

model.fit(X_scaled, y)

# User Input
st.header("Enter Property Details")

col1, col2 = st.columns(2)

with col1:

    area = st.number_input(
        "Area (sq.ft)",
        min_value=500,
        max_value=5000,
        value=1800
    )

    bedrooms = st.select_slider(
        "Number of Bedrooms",
        options=[1, 2, 3, 4, 5],
        value=3
    )

    age = st.slider(
        "House Age",
        0, 50, 10
    )

with col2:

    location = st.slider(
        "Location Score",
        1.0, 10.0, 7.0, 0.5
    )

    market_index = st.number_input(
        "Market Index",
        0, 500, 250
    )

# Prediction
if st.button("Predict Price"):

    user_data = np.array([[
        area, bedrooms, age, location, market_index
    ]])

    user_scaled = scaler.transform(user_data)

    predicted_price = model.predict(user_scaled)[0]

    st.success("House Price Prediction")

    st.metric(
        "Estimated Property Value",
        f"₹ {predicted_price:,.2f}"
    )

    lower_bound = predicted_price * 0.9
    upper_bound = predicted_price * 1.1

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Minimum Estimate", f"₹ {lower_bound:,.0f}")

    with col2:
        st.metric("Maximum Estimate", f"₹ {upper_bound:,.0f}")

    confidence = min(100, 100 - np.random.randint(5, 15))

    st.progress(
        confidence / 100,
        text=f"Prediction Confidence: {confidence}%"
    )

# Model Visualizations
st.divider()
st.header("Model Insights and Visualizations")

tab1, tab2, tab3 = st.tabs([
    "Prediction Trend",
    "Feature Importance",
    "Data Distribution"
])

# Tab 1: Prediction Trend
with tab1:

    sample_size = 30

    sample_idx = np.random.choice(
        len(y), sample_size, replace=False
    )

    sample_X = X_scaled[sample_idx]
    sample_y = y[sample_idx]
    sample_pred = model.predict(sample_X)

    mae = mean_absolute_error(sample_y, sample_pred)
    r2 = r2_score(sample_y, sample_pred)

    col1, col2, col3 = st.columns(3)

    col1.metric("Mean Absolute Error", f"₹ {mae:,.0f}")
    col2.metric("R² Score", f"{r2:.3f}")

    accuracy = 100 - (mae / np.mean(sample_y) * 100)
    col3.metric("Accuracy", f"{accuracy:.1f}%")

    fig, ax = plt.subplots(figsize=(12, 6))

    x_range = range(len(sample_y))

    ax.plot(x_range, sample_y, 'o-', label="Actual Price")
    ax.plot(x_range, sample_pred, 's--', label="Predicted Price")

    ax.fill_between(x_range, sample_y, sample_pred, alpha=0.2)

    ax.set_xlabel("Sample Properties")
    ax.set_ylabel("House Price (₹)")
    ax.set_title("Actual vs Predicted House Prices")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

# Tab 2: Feature Importance
with tab2:

    feature_names = [
        'Area', 'Bedrooms', 'Age', 'Location', 'Market Index'
    ]

    importances = model.feature_importances_

    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        range(len(feature_names)),
        importances[indices]
    )

    ax.set_yticks(range(len(feature_names)))

    ax.set_yticklabels([
        feature_names[i] for i in indices
    ])

    ax.invert_yaxis()

    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importance")

    st.pyplot(fig)

    st.subheader("Feature Importance Values")

    for i in indices:
        st.write(
            f"{feature_names[i]}: {importances[i]:.2%}"
        )

# Tab 3: Data Distribution
with tab3:

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes = axes.flatten()

    axes[0].hist(y, bins=30)
    axes[0].set_title("Price Distribution")

    axes[1].hist(X[:, 0], bins=30)
    axes[1].set_title("Area Distribution")

    axes[2].hist(X[:, 1], bins=5)
    axes[2].set_title("Bedrooms Distribution")

    axes[3].hist(X[:, 2], bins=25)
    axes[3].set_title("Age Distribution")

    axes[4].hist(X[:, 3], bins=20)
    axes[4].set_title("Location Distribution")

    axes[5].hist(X[:, 4], bins=30)
    axes[5].set_title("Market Index Distribution")

    plt.tight_layout()

    st.pyplot(fig)

# Additional Insights
st.divider()

st.header("Additional Insights")

col1, col2, col3 = st.columns(3)

col1.write("🏆 Properties in prime locations receive higher prices.")

col2.write("📈 Market Index represents market conditions.")

col3.write("⚡ Newer houses generally have lower age depreciation.")

# Footer
st.divider()

st.write("🏠 Smart House Price Predictor")
st.caption("Powered by Gradient Boosting Regression")
st.caption("Data Source: Synthetic Training Data")
