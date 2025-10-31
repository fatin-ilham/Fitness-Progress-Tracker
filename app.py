import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
import streamlit as st

np.random.seed(42)
n = 60

training_hours = np.random.randint(1, 15, n)
protein_intake = np.random.randint(50, 200, n)
sleep_hours = np.random.randint(5, 10, n)


muscle_gain = (
    0.4 * training_hours**1.5
    + 0.05 * protein_intake
    + 0.8 * sleep_hours**1.2
    + np.random.normal(0, 3, n)  
)

muscle_gain = np.clip(muscle_gain, 0, None)

df = pd.DataFrame({
    'training_hours': training_hours,
    'protein_intake': protein_intake,
    'sleep_hours': sleep_hours,
    'muscle_gain_kg': muscle_gain.round(2)
})

print(df.head())

X = df[['training_hours', 'protein_intake', 'sleep_hours']]
y = df['muscle_gain_kg']

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)


st.title("💪 Fitness Progress Predictor")
st.write("Predict your muscle gain (in kg) based on your training and recovery habits.")

training = st.slider("Training Hours per Week", 1, 20, 8)
protein = st.slider("Protein Intake (grams/day)", 50, 250, 120)
sleep = st.slider("Sleep Hours per Day", 4, 10, 7)

if st.button("Predict Progress"):
    X_input = poly.transform([[training, protein, sleep]])
    prediction = model.predict(X_input)[0]
    st.success(f"🏋️‍♂️ Estimated Muscle Gain: {prediction:.2f} kg")
    
    if prediction < 2:
        st.warning("Keep going! Increase training or protein intake.")
    elif prediction < 5:
        st.info("Good progress! Stay consistent.")
    else:
        st.success("Excellent growth! You’re on fire! 🔥")

with st.expander("📊 View Training Data"):
    st.dataframe(df)

st.sidebar.markdown("---")  
st.sidebar.header("About the Creator")
st.sidebar.write("👤 Name: Fatin Ilham")
st.sidebar.write("📸 Instagram: [@spiritofhonestyy](https://www.instagram.com/spiritofhonestyyy/)")
st.sidebar.write("📘 Facebook: [Fatin Ilham](https://www.facebook.com/profile.php?id=61572732399921)")
st.sidebar.write("💻 GitHub: [Fatin's GitHub](https://github.com/fatin-ilham)")
st.sidebar.write("📧 Email: fatin.ilham@g.bracu.ac.bd")
