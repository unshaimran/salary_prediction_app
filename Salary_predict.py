import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

st.set_page_config(page_title="Salary Predictor", layout="wide", page_icon="💰")

st.title("🤖 Salary Predictor Pro")
st.markdown("---")

# Data
data = {
    "Experience": [1, 2, 3, 4, 5],
    "Salary": [30000, 35000, 40000, 50000, 70000]
}
df = pd.DataFrame(data)

# Train model
X = df[["Experience"]]
y = df["Salary"]
model = LinearRegression()
model.fit(X, y)

# Metrics
y_pred = model.predict(X)
r2_score_val = r2_score(y, y_pred)

# Sidebar
st.sidebar.header("⚙️ Controls")
show_data = st.sidebar.checkbox("📊 Show Data", True)
show_graph = st.sidebar.checkbox("📈 Show Graph", True)

# Main app
col1, col2 = st.columns([2, 1])

with col1:
    st.header("🔮 Make Prediction")
    experience = st.slider("Years of Experience:", 0.0, 10.0, 3.0, 0.5)
    
    if st.button("🎯 Predict Salary", type="primary"):
        # Predict
        prediction_input = pd.DataFrame([[experience]], columns=["Experience"])
        predicted_salary = model.predict(prediction_input)[0]
        
        # Display result
        st.success(f"**Predicted Salary: PKR {predicted_salary:,.0f}**")
        st.balloons()

with col2:
    st.header("📊 Model Stats")
    st.metric("R² Score", f"{r2_score_val:.2%}")
    st.metric("Slope", f"{model.coef_[0]:.0f}")
    st.metric("Intercept", f"{model.intercept_:.0f}")

# Graph
if show_graph:
    st.markdown("---")
    st.header("📈 Visualization")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Training data
    ax.scatter(df["Experience"], df["Salary"], color="blue", s=100, label="Training Data")
    
    # Prediction line
    x_range = np.linspace(df["Experience"].min(), df["Experience"].max(), 100).reshape(-1, 1)
    y_range = model.predict(x_range)
    ax.plot(x_range, y_range, color="red", linewidth=2, label="Model")
    
    # Prediction point
    if 'predicted_salary' in locals():
        ax.scatter([experience], [predicted_salary], color="green", s=200, marker="*", 
                  label="Your Prediction")
    
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary (PKR)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

# Data table
if show_data:
    st.markdown("---")
    st.header("📋 Training Data")
    st.dataframe(df)

# Model equation
st.markdown("---")
st.subheader("⚙️ Model Equation")
st.latex(f"y = {model.coef_[0]:.0f}x + {model.intercept_:.0f}")

st.markdown("---")
st.caption("✨ Built with Streamlit & scikit-learn")