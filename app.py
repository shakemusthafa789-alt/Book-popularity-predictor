import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="📚 Book Popularity Predictor", layout="centered")
st.title("📚 Book Popularity Prediction App")

# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("books.csv")
    return df

df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df.head())

# -------------------------------
# Feature Selection
# -------------------------------
features = [
    "average_rating",
    "ratings_count",
    "work_ratings_count",
    "work_text_reviews_count",
    "ratings_1",
    "ratings_2",
    "ratings_3",
    "ratings_4",
    "ratings_5"
]

df_model = df[features].dropna()

# -------------------------------
# Create Target Column (POPULAR)
# -------------------------------
threshold = df_model["ratings_count"].median()
df_model["popular"] = (df_model["ratings_count"] > threshold).astype(int)

X = df_model.drop("popular", axis=1)
y = df_model["popular"]

# -------------------------------
# Train Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Scaling
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# Train Model
# -------------------------------
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# -------------------------------
# Accuracy
# -------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

st.success(f"✅ Model Accuracy: {acc:.2f}")

# -------------------------------
# User Input Section
# -------------------------------
st.subheader("🔢 Enter Book Details")

avg_rating = st.number_input("Average Rating", 0.0, 5.0, 4.0)
ratings_count = st.number_input("Ratings Count", 0, 10000000, 5000)
work_ratings = st.number_input("Work Ratings Count", 0, 10000000, 5000)
text_reviews = st.number_input("Text Reviews Count", 0, 500000, 500)

r1 = st.number_input("Ratings 1 ⭐", 0, 500000, 100)
r2 = st.number_input("Ratings 2 ⭐⭐", 0, 500000, 200)
r3 = st.number_input("Ratings 3 ⭐⭐⭐", 0, 500000, 500)
r4 = st.number_input("Ratings 4 ⭐⭐⭐⭐", 0, 500000, 2000)
r5 = st.number_input("Ratings 5 ⭐⭐⭐⭐⭐", 0, 500000, 3000)

# -------------------------------
# Prediction Button
# -------------------------------
if st.button("🔍 Predict Popularity"):
    input_data = np.array([[avg_rating, ratings_count, work_ratings,
                            text_reviews, r1, r2, r3, r4, r5]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.success("📘 This Book is POPULAR!")
    else:
        st.warning("📕 This Book is NOT Popular.")

