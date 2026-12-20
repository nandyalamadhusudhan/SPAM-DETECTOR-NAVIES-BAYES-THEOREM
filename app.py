
import streamlit as st
import joblib
import re

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📧",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #F8FAFC;
}

.main-title {
    text-align: center;
    color: #1E3A8A;
    font-size: 35px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #64748B;
    font-size: 16px;
    margin-bottom: 30px;
}

.result {
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    margin-top: 20px;
}

.spam {
    background-color: #FEE2E2;
    color: #B91C1C;
}

.ham {
    background-color: #DCFCE7;
    color: #15803D;
}

</style>
""", unsafe_allow_html=True)


# Load model and vectorizer
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_model()


# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    return text


# Header
st.markdown(
    '<div class="main-title">📧 SMS Spam Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Detect spam and legitimate SMS using Machine Learning'
    '</div>',
    unsafe_allow_html=True
)


# Email input
st.subheader("Enter Your SMS Message")

email = st.text_area(
    "Email Message",
    placeholder="Paste or type your sms message here...",
    height=180
)


# Prediction button
if st.button("Check", use_container_width=True):

    if email.strip() == "":
        st.warning("Please enter an email message.")

    else:

        cleaned_email = clean_text(email)

        email_vector = vectorizer.transform([cleaned_email])

        prediction = model.predict(email_vector)[0]

        probabilities = model.predict_proba(email_vector)[0]

        classes = list(model.classes_)

        ham_probability = probabilities[classes.index("ham")] * 100
        spam_probability = probabilities[classes.index("spam")] * 100

        st.markdown("---")

        st.subheader("Prediction Result")

        if prediction == "spam":

            st.markdown("""
            <div class="result spam">
                <h1>🚨 SPAM EMAIL</h1>
                <p>This email is identified as unwanted.</p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result ham">
                <h1>✅ HAM EMAIL</h1>
                <p>This email appears to be legitimate.</p>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        


# Footer
st.markdown("---")


