import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_json("Dataset.json")
    df['content'] = df['content'].fillna('').astype(str)
    df['label'] = df['annotation'].apply(
        lambda x: int(x['label'][0]) if isinstance(x, dict) else 0
    )
    return df

df = load_data()

# -----------------------------
# Train Model
# -----------------------------
@st.cache_resource
def train_model():
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['content'])
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    oversample = RandomOverSampler(random_state=42)
    X_train_over, y_train_over = oversample.fit_resample(X_train, y_train)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_over, y_train_over)

    return model, vectorizer

model, vectorizer = train_model()

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🛡 Cyberbullying Detection App")
st.write("Enter a sentence to check whether it is Cyberbullying or Not.")

user_input = st.text_area("Enter Text Here:")

if st.button("Predict"):
    if user_input.strip() != "":
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)

        if prediction[0] == 1:
            st.error("⚠ This text is Cyberbullying")
        else:
            st.success("✅ This text is NOT Cyberbullying")
    else:
        st.warning("Please enter some text.")
