import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

st.set_page_config(page_title="Salary Predictor", page_icon="💼", layout="wide")

# Clean CSS - No emoji font issues
st.markdown("""
<style>
.header-1 {color: #2563eb; font-size: 3rem; text-align: center; font-weight: bold;}
.header-2 {color: #059669; font-size: 1.8rem; text-align: center;}
.pred-card {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            padding: 2.5rem; border-radius: 25px; color: white; text-align: center; 
            box-shadow: 0 25px 50px rgba(0,0,0,0.15);}
.metric-card {background: linear-gradient(135deg, #f59e0b 0%, #ef4444 100%); 
              padding: 2rem; border-radius: 20px; color: white; text-align: center; margin: 1rem 0;}
.success-box {background-color: #10b981; color: white; padding: 1.5rem; border-radius: 15px; text-align: center;}
</style>
""", unsafe_allow_html=True)

# Title - No emoji issues
st.markdown('<h1 class="header-1">Salary Predictor Pro</h1>', unsafe_allow_html=True)
st.markdown('<p class="header-2">AI-powered salary prediction based on experience</p>', unsafe_allow_html=True)

# Data
data = {
    "Experience": [1, 2, 3, 4, 5],
    "Salary": [30000, 35000, 40000, 50000, 70000]
}
df = pd.DataFrame(data)

# Model
model = LinearRegression()
model.fit(df[["Experience"]], df["Salary"])
r2 = r2_score(df["Salary"], model.predict(df[["Experience"]]))

# Sidebar
with st.sidebar:
    st.title("⚙️ Controls")
    show_table = st.checkbox("Show Training Data", True)
    show_graph = st.checkbox("Show Graph", True)

# Main layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Predict Your Salary")
    exp = st.slider("Years of Experience", 0, 10, 3, help="Slide to see prediction")
    
    if st.button("🔮 PREDICT SALARY", type="primary", use_container_width=True):
        pred_df = pd.DataFrame([[exp]], columns=["Experience"])
        salary = model.predict(pred_df)[0]
        
        st.markdown(f"""
        <div class="pred-card">
            <h1 style='font-size: 3.5rem; margin: 0;'>💰</h1>
            <h2 style='font-size: 3rem; margin: 1rem 0;'>PKR {salary:,.0f}</h2>
            <p style='font-size: 1.4rem; margin: 1rem 0;'>
                <strong>{exp} years experience</strong>
            </p>
            <div style='font-size: 1.3rem; opacity: 0.95;'>
                Model Accuracy: <strong>{r2:.1%}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

with col2:
    st.subheader("Model Performance")
    st.markdown(f"""
    <div class="metric-card">
        <h3 style='margin: 0;'>R² Score</h3>
        <h1 style='margin: 0.5rem 0; font-size: 2.5rem;'>{r2:.1%}</h1>
        <p style='margin: 0; opacity: 0.9;'>Model Accuracy</p>
    </div>
    """, unsafe_allow_html=True)

# Graph - FIXED warnings
if show_graph:
    st.markdown("---")
    st.markdown('<h2 style="color: #1e40af; text-align: center; margin-bottom: 2rem;">Salary vs Experience Graph</h2>', unsafe_allow_html=True)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Data points
    scatter = ax.scatter(df["Experience"], df["Salary"], s=250, color='#3b82f6', 
                        edgecolor='white', linewidth=3, label='Training Data', zorder=5)
    
    # Trend line
    x_line = np.linspace(0, 10, 100).reshape(-1, 1)
    y_line = model.predict(x_line)
    ax.plot(x_line, y_line, color='#ec4899', linewidth=5, linestyle='--', 
            label='Prediction Model', alpha=0.9)
    
    # Prediction point
    if 'salary' in locals():
        ax.scatter([exp], [salary], s=500, color='#10b981', marker='*', 
                  edgecolor='white', linewidth=4 , label='Your Prediction', zorder=10)
    
    ax.set_title('Salary Prediction Model', fontsize=24, fontweight='bold', pad=20)
    ax.set_xlabel('Years of Experience', fontsize=16)
    ax.set_ylabel('Annual Salary (PKR)', fontsize=16)
    ax.legend(fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f8fafc')
    
    st.pyplot(fig, use_container_width=False)  # ✅ FIXED warning
    plt.close(fig)

# Table - FIXED warning
if show_table:
    st.markdown("---")
    st.markdown('<h3 style="color: #059669; text-align: center;">Training Dataset</h3>', unsafe_allow_html=True)
    
    styled_df = df.style\
        .background_gradient(subset=['Salary'], cmap='YlOrRd')\
        .format({'Experience': '{:.0f} yrs', 'Salary': 'PKR {:,.0f}'})\
        .set_caption("Data used to train the model")\
        .set_table_styles([{
            'selector': 'th',
            'props': [('background-color', '#3b82f6'), ('color', 'white')]
        }])
    
    st.dataframe(styled_df, width='stretch')  # ✅ FIXED warning

# Model equation
st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    st.info(f"""
    **Model Equation:**
    ```
    Salary = {model.coef_[0]:.0f} × Experience + {model.intercept_:.0f}
    ```
    """)
with col2:
    st.success(f"**Key Insight:**  Every extra year = **+PKR {model.coef_[0]:.0f}** salary!")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 2rem; color: #6b7280;'>
    <h4>Built with Streamlit & scikit-learn</h4>
    <p>Professional ML Dashboard ✨</p>
</div>
""", unsafe_allow_html=True)