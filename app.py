import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Page config
st.set_page_config(page_title="Productivity Analyzer", layout="centered")

# Title
st.title("🧠 Student Productivity Analyzer")
st.markdown("Analyze your daily habits and improve your focus 🚀")

# Load data
data = pd.read_csv("student_data.csv")

# Train model
X = data[['study_hours', 'break_time', 'phone_usage', 'sleep_hours']]
y = data['productivity']
model = LinearRegression()
model.fit(X, y)

# Input section
st.subheader("📥 Enter Your Daily Habits")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.slider("Study Hours", 0, 10, 5)
    break_time = st.slider("Break Time (min)", 0, 60, 20)

with col2:
    phone_usage = st.slider("Phone Usage (min)", 0, 300, 60)
    sleep_hours = st.slider("Sleep Hours", 0, 10, 7)

# Prediction
if st.button("🚀 Predict Productivity"):
    new_data = pd.DataFrame({
        'study_hours': [study_hours],
        'break_time': [break_time],
        'phone_usage': [phone_usage],
        'sleep_hours': [sleep_hours]
    })

    result = model.predict(new_data)[0]

    st.subheader(f"📊 Productivity Score: {int(result)} / 100")

    # Feedback
    if result < 50:
        st.error("⚠️ Low productivity! Reduce phone usage and improve sleep.")
    elif result < 80:
        st.warning("👍 متوسط productivity. Try to stay consistent.")
    else:
        st.success("🔥 Excellent productivity! Keep it up!")

    # Tips
    st.markdown("### 💡 Suggestions")
    if phone_usage > 100:
        st.write("📱 Reduce phone usage")
    if sleep_hours < 6:
        st.write("😴 Increase sleep time")
    if study_hours < 3:
        st.write("📚 Increase study hours")
        
        st.markdown("### 📈 Study vs Productivity Graph")
st.line_chart(data[['study_hours', 'productivity']])