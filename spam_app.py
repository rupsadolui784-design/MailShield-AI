
import streamlit as st
import pickle
import re
import string
import nltk
import pandas as pd
from pathlib import Path

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# CONFIGURATION AND FILE PATHS
# ============================================================

st.set_page_config(
    page_title="MailShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# IMPORTANT: Always search in the folder containing app.py.
APP_DIR = Path(__file__).resolve().parent

MODEL_PATH = APP_DIR / "spam_detector_svm.pkl"
VECTORIZER_PATH = APP_DIR / "vectorizer.pkl"
DATASET_PATH = APP_DIR / "spam.csv"


# ============================================================
# HTML HELPER
# ============================================================

def render_html(content):
    clean_html = "\n".join(
        line.lstrip() for line in content.splitlines()
    )
    st.markdown(clean_html.strip(), unsafe_allow_html=True)


# ============================================================
# DARK CYBERSECURITY THEME
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #080f1d;
    --panel: #14243a;
    --cyan: #36d9e8;
    --blue: #438bff;
    --purple: #9275ff;
    --text: #edf5ff;
    --muted: #91a5bd;
}

.stApp {
    background:
        radial-gradient(ellipse at 85% 0%, rgba(38,119,190,.13), transparent 35%),
        radial-gradient(ellipse at 0% 55%, rgba(99,70,190,.09), transparent 35%),
        #080f1d;
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"],
[data-testid="stToolbar"],
.stAppDeployButton,
[data-testid="stDecoration"] {
    display: none !important;
}

#MainMenu, footer {
    visibility: hidden;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f4f8ff !important;
}

p, label, li {
    color: #b5c6db;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101c30, #0b1424);
    border-right: 1px solid rgba(95,175,224,.16);
}

section[data-testid="stSidebar"] .block-container {
    padding: 1.8rem 1.15rem;
}

.brand {
    display: flex;
    align-items: center;
    gap: 13px;
    padding: 10px 4px 25px;
}

.brand-icon {
    width: 49px;
    height: 49px;
    border-radius: 16px;
    background: linear-gradient(135deg, #3978ff, #8957ed);
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 26px;
    box-shadow: 0 7px 22px rgba(76,111,255,.27);
}

.brand-name {
    color: #fff;
    font-size: 21px;
    font-weight: 800;
}

.brand-tag {
    color: #7f9bb9;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-top: 4px;
}

.sidebar-label {
    color: #647d9b;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.8px;
    margin: 23px 0 12px 7px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 8px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 11px;
    padding: 10px 12px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #a8bad0;
    font-size: 13px;
    font-weight: 600;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(100deg, rgba(55,111,220,.25), rgba(41,203,218,.10));
    border-color: rgba(56,190,230,.35);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #52e0ed;
    font-weight: 800;
}

.sidebar-status {
    background: linear-gradient(135deg, rgba(28,178,137,.12), rgba(29,104,120,.12));
    border: 1px solid rgba(45,213,168,.24);
    border-radius: 14px;
    padding: 15px;
    margin-top: 20px;
}

.sidebar-status-title {
    color: #5be1ba;
    font-size: 13px;
    font-weight: 800;
}

.sidebar-status-text {
    color: #8faeaf;
    font-size: 11px;
    margin-top: 6px;
    line-height: 1.6;
}

/* PAGE HEADER */

.topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 15px;
    margin-bottom: 25px;
}

.eyebrow {
    color: #42d4e5;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
}

.page-heading {
    color: #f5f8ff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: -1.4px;
    margin-top: 6px;
}

.page-subheading {
    color: #8298b2;
    font-size: 13px;
    margin-top: 5px;
}

.online-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 9px 14px;
    background: rgba(30,190,142,.10);
    border: 1px solid rgba(47,219,171,.28);
    border-radius: 30px;
    color: #61e2b9;
    font-size: 10px;
    font-weight: 800;
}

.online-dot {
    width: 7px;
    height: 7px;
    background: #38dfa7;
    border-radius: 50%;
    box-shadow: 0 0 9px #38dfa7;
}

/* HERO */

.hero {
    background: linear-gradient(115deg, #172d4c, #173c56 55%, #164d5b);
    border: 1px solid rgba(59,213,228,.22);
    border-radius: 22px;
    padding: 34px 36px;
    margin-bottom: 27px;
    box-shadow: 0 12px 32px rgba(0,0,0,.20);
}

.hero-tag {
    display: inline-block;
    color: #63e1ec;
    background: rgba(42,202,219,.12);
    border: 1px solid rgba(67,221,232,.22);
    padding: 6px 12px;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 15px;
}

.hero h2 {
    color: white !important;
    font-size: 31px;
    font-weight: 800;
    margin: 0 0 10px;
}

.hero p {
    color: #b9d1e5;
    font-size: 14px;
    line-height: 1.8;
    max-width: 650px;
}

/* SECTIONS AND CARDS */

.section-title {
    color: #eff6ff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 19px;
    font-weight: 800;
    margin: 27px 0 16px;
}

.stat-card {
    background: linear-gradient(145deg, #15243a, #101d30);
    border: 1px solid rgba(123,169,217,.15);
    border-radius: 17px;
    padding: 21px;
    min-height: 143px;
    box-shadow: 0 8px 22px rgba(0,0,0,.15);
}

.stat-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 39px;
    height: 39px;
    border-radius: 12px;
    font-size: 20px;
    margin-bottom: 15px;
}

.purple-icon { background: rgba(146,113,255,.15); }
.blue-icon { background: rgba(55,145,255,.15); }
.green-icon { background: rgba(42,205,151,.15); }
.orange-icon { background: rgba(255,166,72,.15); }

.stat-label {
    color: #8299b4;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
}

.stat-value {
    color: #f4f8ff;
    font-size: 29px;
    font-weight: 800;
    margin-top: 5px;
}

.panel {
    background: linear-gradient(145deg, #14243a, #101d30);
    border: 1px solid rgba(123,169,217,.14);
    border-radius: 18px;
    padding: 23px;
    margin-bottom: 17px;
    box-shadow: 0 7px 20px rgba(0,0,0,.12);
}

.panel-title {
    color: #f0f6ff;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 9px;
}

.panel-description {
    color: #91a6bd;
    font-size: 13px;
    line-height: 1.8;
}

.feature {
    display: flex;
    gap: 13px;
    margin-top: 19px;
    align-items: flex-start;
}

.feature-icon {
    width: 40px;
    min-width: 40px;
    height: 40px;
    background: rgba(54,143,235,.13);
    border: 1px solid rgba(70,162,232,.12);
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
}

.feature-name {
    color: #dceaff;
    font-size: 13px;
    font-weight: 800;
}

.feature-text {
    color: #8299b3;
    font-size: 12px;
    line-height: 1.6;
    margin-top: 4px;
}

/* SCANNER */

.scanner {
    background: linear-gradient(145deg, #14263e, #101e32);
    border: 1px solid rgba(75,187,220,.20);
    border-radius: 20px;
    padding: 24px;
    margin-bottom: 18px;
}

.scanner-header {
    display: flex;
    gap: 13px;
    align-items: center;
}

.scanner-icon {
    background: rgba(58,147,255,.15);
    border: 1px solid rgba(72,163,255,.18);
    width: 46px;
    height: 46px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
}

.scanner-heading {
    color: #f1f6ff;
    font-size: 17px;
    font-weight: 800;
}

.scanner-caption {
    color: #839ab4;
    font-size: 12px;
    margin-top: 4px;
}

.stTextArea textarea {
    background: #0c192b !important;
    color: #edf5ff !important;
    border: 1px solid #29435f !important;
    border-radius: 13px !important;
    font-size: 14px !important;
    padding: 15px !important;
}

.stTextArea textarea:focus {
    border: 1px solid #28cddd !important;
    box-shadow: 0 0 0 2px rgba(40,205,221,.10) !important;
}

.stButton > button {
    background: linear-gradient(100deg, #2679ed, #6259e9);
    color: white;
    border: 1px solid rgba(105,167,255,.25);
    border-radius: 11px;
    min-height: 46px;
    font-size: 13px;
    font-weight: 800;
    box-shadow: 0 6px 18px rgba(54,107,226,.18);
}

.stButton > button:hover {
    background: linear-gradient(100deg, #338fff, #7967fa);
    color: white;
}

/* RESULTS */

.analysis-heading {
    color: #f3f7ff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 21px;
    font-weight: 800;
    margin: 35px 0 18px;
}

.analysis-layout {
    display: grid;
    grid-template-columns: 1.35fr .85fr;
    gap: 18px;
    margin-bottom: 22px;
}

.analysis-result {
    min-height: 245px;
    padding: 27px;
    border-radius: 20px;
    background: linear-gradient(135deg, #17263c, #111d30);
}

.analysis-result.spam {
    border: 1px solid rgba(255,91,125,.38);
    background: linear-gradient(135deg, #251b30, #171b2c);
}

.analysis-result.ham {
    border: 1px solid rgba(48,219,164,.35);
    background: linear-gradient(135deg, #142e32, #111f30);
}

.result-topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
}

.result-category {
    color: #9db0c8;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.result-status {
    padding: 7px 12px;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 800;
}

.spam .result-status {
    color: #ff91a8;
    background: rgba(255,83,119,.13);
}

.ham .result-status {
    color: #64e5bd;
    background: rgba(48,219,164,.12);
}

.result-main {
    display: flex;
    align-items: center;
    gap: 18px;
    margin-top: 30px;
}

.result-symbol {
    width: 62px;
    min-width: 62px;
    height: 62px;
    border-radius: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
}

.spam .result-symbol { background: rgba(255,77,111,.14); }
.ham .result-symbol { background: rgba(48,219,164,.13); }

.result-main h2 {
    margin: 0 !important;
    font-size: 25px !important;
    font-weight: 800 !important;
}

.spam .result-main h2 { color: #ff829d !important; }
.ham .result-main h2 { color: #5ce2b4 !important; }

.result-description {
    color: #a5b7cb;
    font-size: 12px;
    line-height: 1.8;
    margin-top: 17px;
    max-width: 440px;
}

.result-footnote {
    margin-top: 23px;
    padding-top: 14px;
    border-top: 1px solid rgba(150,180,210,.12);
    color: #8298b2;
    font-size: 10px;
}

.confidence-panel {
    background: linear-gradient(145deg, #172940, #101d30);
    border: 1px solid rgba(116,165,215,.16);
    border-radius: 20px;
    padding: 23px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
}

.confidence-label {
    color: #9aafc7;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.confidence-ring {
    width: 145px;
    height: 145px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 20px 0 13px;
}

.confidence-inner {
    width: 119px;
    height: 119px;
    border-radius: 50%;
    background: #132238;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
}

.confidence-number {
    color: #f5f8ff;
    font-size: 26px;
    font-weight: 800;
}

.confidence-caption, .confidence-note {
    color: #8299b4;
    font-size: 10px;
    margin-top: 3px;
}

.model-tags {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin: 15px 0 23px;
}

.model-tag {
    padding: 8px 12px;
    background: rgba(50,119,190,.11);
    border: 1px solid rgba(77,151,220,.18);
    border-radius: 9px;
    color: #a9c6e4;
    font-size: 10px;
    font-weight: 700;
}

.probability-panel {
    background: linear-gradient(145deg, #14243a, #101c2d);
    border: 1px solid rgba(116,165,215,.14);
    border-radius: 18px;
    padding: 23px;
    margin-top: 15px;
}

.probability-title {
    color: #edf5ff;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 22px;
}

.probability-row {
    margin-bottom: 22px;
}

.probability-info {
    display: flex;
    justify-content: space-between;
    margin-bottom: 10px;
}

.probability-name {
    color: #c4d4e8;
    font-size: 12px;
    font-weight: 700;
}

.probability-value {
    color: #f1f6ff;
    font-size: 13px;
    font-weight: 800;
}

.probability-track {
    height: 9px;
    background: #26374c;
    border-radius: 30px;
    overflow: hidden;
}

.probability-fill {
    height: 100%;
    border-radius: 30px;
}

.legitimate-fill {
    background: linear-gradient(90deg, #16b978, #50e2ad);
}

.spam-fill {
    background: linear-gradient(90deg, #e94b6d, #ff8a9e);
}

.probability-note {
    color: #8297af;
    font-size: 10px;
    line-height: 1.7;
    margin-top: 12px;
}

[data-testid="stMetric"] {
    background: #14243a;
    border: 1px solid rgba(123,169,217,.14);
    padding: 16px;
    border-radius: 13px;
}

[data-testid="stMetricLabel"] { color: #92a9c2 !important; }
[data-testid="stMetricValue"] { color: #f2f7ff !important; }

.footer {
    border-top: 1px solid rgba(123,169,217,.14);
    margin-top: 40px;
    padding-top: 20px;
    text-align: center;
    color: #627c99;
    font-size: 11px;
    line-height: 1.8;
}

@media (max-width: 800px) {
    .analysis-layout { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# NLP RESOURCES
# ============================================================

@st.cache_resource
def load_nlp():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    return set(stopwords.words("english"))


stop_words = load_nlp()
ps = PorterStemmer()


# ============================================================
# LOAD MODEL AND VECTORIZER
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not VECTORIZER_PATH.is_file():
        raise FileNotFoundError(
            f"Vectorizer file not found: {VECTORIZER_PATH}"
        )

    with open(MODEL_PATH, "rb") as f:
        loaded_model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        loaded_vectorizer = pickle.load(f)

    return loaded_model, loaded_vectorizer


try:
    model, tfidf = load_model()
    model_loaded = True
    model_error = None

except Exception as e:
    model_loaded = False
    model_error = str(e)


# ============================================================
# TEXT PREPROCESSING
# Must match the notebook preprocessing
# ============================================================

def transform_text(text):
    text = text.lower()

    text = re.sub(
        r'http\S+|www\S+',
        ' urltoken ',
        text
    )

    tokens = word_tokenize(text)

    processed = []

    for word in tokens:
        if (
            word.isalnum()
            and word not in stop_words
            and word not in string.punctuation
        ):
            processed.append(ps.stem(word))

    return " ".join(processed)


# ============================================================
# CUSTOM DATA FROM THE NOTEBOOK
# ============================================================

new_data = [

    # MODERN SPAM / PHISHING
    [1, "Invest only ₹50 and earn ₹10 lakh instantly"],
    [1, "Congratulations you are our lucky winner"],
    [1, "Claim your free reward now"],
    [1, "Limited time offer click now"],
    [1, "Double your money in 24 hours"],
    [1, "You have won a cash prize"],
    [1, "Urgent verify your bank account now"],
    [1, "Earn ₹5000 daily from home"],
    [1, "Click here to claim your iPhone"],
    [1, "Exclusive deal just for you"],
    [1, "Your account will be suspended"],
    [1, "Win a brand new car today"],
    [1, "Get rich quickly with this trick"],
    [1, "Lowest investment highest return"],
    [1, "Free recharge available now"],
    [1, "Your OTP verification is pending"],
    [1, "Crypto investment with guaranteed profit"],
    [1, "You have been selected for a cash reward"],
    [1, "Act now before the offer expires"],
    [1, "Instant loan approved without documents"],

    # MODERN PHISHING
    [1, "Your KYC verification failed update immediately"],
    [1, "Netflix payment failed login now"],
    [1, "Your account has suspicious login activity"],
    [1, "Reset your password immediately"],
    [1, "Click here to verify your bank account"],
    [1, "Your UPI account is temporarily suspended"],
    [1, "Aadhaar verification pending update now"],
    [1, "Your PAN card verification failed"],
    [1, "Your wallet account has been blocked"],
    [1, "Security alert suspicious transaction detected"],
    [1, "Verify your email account immediately"],
    [1, "Payment failed update billing details"],
    [1, "Bank security alert verify your OTP"],
    [1, "Subscription expired renew immediately"],
    [1, "Your ATM card has been deactivated"],
    [1, "Earn money instantly without investment"],
    [1, "Guaranteed profit in crypto investment"],
    [1, "Click here to unlock your reward"],
    [1, "Verify your bank account immediately"],
    [1, "You won a free iPhone"],
    [1, "Work from home and earn daily"],
    [1, "Urgent account suspension notice"],

    # LEGITIMATE MESSAGES
    [0, "Can you send me the notes"],
    [0, "Lets meet tomorrow evening"],
    [0, "I will call you later"],
    [0, "Did you complete the assignment"],
    [0, "Dinner is ready"],
    [0, "Please bring vegetables on your way home"],
    [0, "The meeting has been postponed"],
    [0, "Happy birthday have a great day"],
    [0, "Where are you right now"],
    [0, "I have mailed the project files"],
    [0, "Can we reschedule todays class"],
    [0, "Your order has been delivered"],
    [0, "I am reaching in 10 minutes"],
    [0, "Please remember to submit the form"],
    [0, "Good morning have a nice day"],
    [0, "Lets watch a movie tonight"],
    [0, "The train is running late"],
    [0, "Thank you for your help"],
    [0, "I will be busy today"],
    [0, "Your cashback has been credited successfully"],
    [0, "Please reset your password every 90 days"],
    [0, "Your bank account statement is ready"],
    [0, "Claim your employee travel reimbursement"],
    [0, "Security alert: new login detected on your account"],
    [0, "Your Amazon refund has been processed"],
    [0, "Attached is the invoice for your recent purchase"],
    [0, "Your Netflix payment was successful"],
    [0, "See you at the office tomorrow"],
    [0, "Your payment could not be processed. Please contact customer support for assistance"],
    [0, "Your cashback reward has been credited successfully to your account"],
    [0, "Your certificate is ready. Complete the registration process to download it"],
    [0, "Your electricity bill payment failed. Please try again through the official application"],
    [0, "Your shopping cashback has been added to your wallet"],
    [0, "Students can register through the college portal to receive their participation certificates"],
    [0, "Your transaction was unsuccessful. Please contact our support team"],
    [0, "Your reward points have been credited to your account"],
    [0, "Registration for the college workshop is now open"],
    [0, "Your course completion certificate is available for download"],
    [0, "Your monthly payment has been received successfully"],
    [0, "Please contact customer support regarding your recent transaction"]
]


# ============================================================
# LIVE MODEL EVALUATION
# ============================================================

@st.cache_data
def calculate_model_metrics(csv_modified_time):

    dataset = pd.read_csv(
        DATASET_PATH,
        encoding="latin-1"
    )

    dataset = dataset[["v1", "v2"]].copy()

    dataset.rename(
        columns={
            "v1": "label",
            "v2": "message"
        },
        inplace=True
    )

    dataset.drop_duplicates(inplace=True)
    dataset.dropna(
        subset=["label", "message"],
        inplace=True
    )

    dataset["label"] = dataset["label"].map({
        "ham": 0,
        "spam": 1
    })

    dataset.dropna(
        subset=["label"],
        inplace=True
    )

    dataset["label"] = dataset["label"].astype(int)

    extra_data = pd.DataFrame(
        new_data,
        columns=["label", "message"]
    )

    dataset = pd.concat(
        [dataset, extra_data],
        ignore_index=True
    )

    dataset = dataset.sample(
        frac=1,
        random_state=2
    ).reset_index(drop=True)

    X = dataset["message"].astype(str).apply(
        transform_text
    )

    y = dataset["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=2,
        stratify=y
    )

    X_test_tfidf = tfidf.transform(X_test)

    y_pred = model.predict(X_test_tfidf)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),

        "precision": precision_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        ),

        "classification_report": classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Legitimate", "Spam"],
            output_dict=True,
            zero_division=0
        ),

        "dataset_records": len(dataset),

        "test_records": len(y_test),

        "legitimate_records": int(
            (dataset["label"] == 0).sum()
        ),

        "spam_records": int(
            (dataset["label"] == 1).sum()
        )
    }

    return metrics


# ============================================================
# CALCULATE METRICS
# ============================================================

metrics_data = None
metrics_error = None

try:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}"
        )

    csv_modified_time = DATASET_PATH.stat().st_mtime

    if model_loaded:
        metrics_data = calculate_model_metrics(
            csv_modified_time
        )

except Exception as e:
    metrics_error = str(e)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    render_html("""
    <div class="brand">
        <div class="brand-icon">🛡️</div>
        <div>
            <div class="brand-name">MailShield AI</div>
            <div class="brand-tag">INTELLIGENT MESSAGE SECURITY</div>
        </div>
    </div>
    """)

    render_html(
        '<div class="sidebar-label">MAIN MENU</div>'
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Message Scanner",
            "Model Insights"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    render_html(
        '<div class="sidebar-label">SYSTEM STATUS</div>'
    )

    if model_loaded:
        status_title = "● Protection Active"
        status_text = "Your AI classification engine is ready."
    else:
        status_title = "● Model Not Loaded"
        status_text = "Check your model and vectorizer files."

    render_html(f"""
    <div class="sidebar-status">
        <div class="sidebar-status-title">{status_title}</div>
        <div class="sidebar-status-text">{status_text}</div>
    </div>
    """)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("MAILSHIELD AI · VERSION 1.0")
    st.caption("Powered by Python & Machine Learning")


# ============================================================
# MODEL VALIDATION
# ============================================================

if not model_loaded:

    st.error("Unable to load the trained model.")

    st.code(model_error)

    st.info(
        "Keep spam_detector_svm.pkl and vectorizer.pkl "
        "in the same folder as app.py."
    )

    st.write("Folder being checked:")
    st.code(str(APP_DIR))

    st.stop()


# ============================================================
# PAGE HEADER
# ============================================================

def page_header(eyebrow, heading, description):

    render_html(f"""
    <div class="topline">
        <div>
            <div class="eyebrow">{eyebrow}</div>
            <div class="page-heading">{heading}</div>
            <div class="page-subheading">{description}</div>
        </div>
        <div class="online-pill">
            <span class="online-dot"></span>
            SYSTEM ONLINE
        </div>
    </div>
    """)


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    page_header(
        "OVERVIEW / HOME",
        "Security Dashboard",
        "Your intelligent message protection workspace."
    )

    render_html("""
    <div class="hero">
        <div class="hero-tag">✦ INTELLIGENT THREAT DETECTION</div>
        <h2>Think before you click. Stay protected.</h2>
        <p>
            MailShield AI combines Natural Language Processing
            and Machine Learning to identify suspicious messages
            and distinguish them from legitimate communication.
        </p>
    </div>
    """)

    render_html(
        '<div class="section-title">Model Performance</div>'
    )

    if metrics_data is not None:

        metric_cards = [
            ("🎯", "ACCURACY", metrics_data["accuracy"], "purple-icon"),
            ("⚡", "PRECISION", metrics_data["precision"], "blue-icon"),
            ("🔎", "RECALL", metrics_data["recall"], "green-icon"),
            ("📈", "F1 SCORE", metrics_data["f1"], "orange-icon")
        ]

        cols = st.columns(4)

        for col, metric in zip(cols, metric_cards):

            icon, label, value, style = metric

            with col:
                render_html(f"""
                <div class="stat-card">
                    <div class="stat-icon {style}">{icon}</div>
                    <div class="stat-label">{label}</div>
                    <div class="stat-value">{value * 100:.2f}%</div>
                </div>
                """)

    else:

        st.warning(
            "Live model metrics are unavailable. "
            f"Details: {metrics_error}"
        )

    render_html(
        '<div class="section-title">Explore Your Security Workspace</div>'
    )

    left, right = st.columns(2)

    with left:

        render_html("""
        <div class="panel">
            <div class="panel-title">🔍 Intelligent Message Scanner</div>
            <div class="panel-description">
                Analyse message content and identify potential spam
                using the trained Linear SVM classifier.
            </div>

            <div class="feature">
                <div class="feature-icon">📩</div>
                <div>
                    <div class="feature-name">Message Classification</div>
                    <div class="feature-text">
                        Classify messages as legitimate or spam.
                    </div>
                </div>
            </div>

            <div class="feature">
                <div class="feature-icon">📊</div>
                <div>
                    <div class="feature-name">Probability Estimates</div>
                    <div class="feature-text">
                        View the estimated probabilities of both classes.
                    </div>
                </div>
            </div>

            <div class="feature">
                <div class="feature-icon">⚡</div>
                <div>
                    <div class="feature-name">Fast Predictions</div>
                    <div class="feature-text">
                        Generate predictions using your saved ML model.
                    </div>
                </div>
            </div>
        </div>
        """)

    with right:

        render_html("""
        <div class="panel">
            <div class="panel-title">🧠 Machine Learning Engine</div>
            <div class="panel-description">
                A text classification pipeline combining NLP,
                TF-IDF feature extraction and Linear SVM.
            </div>

            <div class="feature">
                <div class="feature-icon">📝</div>
                <div>
                    <div class="feature-name">Text Preprocessing</div>
                    <div class="feature-text">
                        Tokenization, stopword removal and stemming.
                    </div>
                </div>
            </div>

            <div class="feature">
                <div class="feature-icon">🔢</div>
                <div>
                    <div class="feature-name">TF-IDF Vectorization</div>
                    <div class="feature-text">
                        5,000 maximum features with unigrams and bigrams.
                    </div>
                </div>
            </div>

            <div class="feature">
                <div class="feature-icon">🎯</div>
                <div>
                    <div class="feature-name">Linear SVM</div>
                    <div class="feature-text">
                        Final classifier selected after model comparison.
                    </div>
                </div>
            </div>
        </div>
        """)

    render_html("""
    <div class="panel">
        <div class="panel-title">🔐 Security Reminder</div>
        <div class="panel-description">
            Never share OTPs, passwords or banking credentials
            through unexpected messages. A legitimate classification
            does not guarantee that a message is safe.
        </div>
    </div>
    """)


# ============================================================
# MESSAGE SCANNER
# ============================================================

elif page == "Message Scanner":

    page_header(
        "SECURITY / SCANNER",
        "Message Scanner",
        "Inspect a message using your trained AI classifier."
    )

    render_html("""
    <div class="hero">
        <div class="hero-tag">✦ AI-POWERED MESSAGE ANALYSIS</div>
        <h2>Is this message safe?</h2>
        <p>
            Paste a message below and let MailShield AI analyse
            its content for potential spam.
        </p>
    </div>
    """)

    render_html("""
    <div class="scanner">
        <div class="scanner-header">
            <div class="scanner-icon">📨</div>
            <div>
                <div class="scanner-heading">Message Input</div>
                <div class="scanner-caption">
                    Paste or type the message you want to inspect
                </div>
            </div>
        </div>
    </div>
    """)

    message = st.text_area(
        "Message",
        placeholder=(
            "Paste your message here...\n\n"
            "Example: Congratulations! You have won a reward. "
            "Click here to claim your prize."
        ),
        height=180,
        key="message_input",
        label_visibility="collapsed"
    )

    st.caption(
        "🔒 Message processing is performed locally using your trained model."
    )

    scan_col, clear_col = st.columns([3, 1])

    with scan_col:
        scan = st.button(
            "✦ Analyse Message",
            use_container_width=True
        )

    with clear_col:
        clear = st.button(
            "↻ Clear",
            use_container_width=True
        )

    if clear:
        st.session_state.pop("scan_result", None)
        st.session_state["message_input"] = ""
        st.rerun()

    if scan:

        if not message.strip():

            st.warning("Please enter a message before analysing.")

        else:

            try:

                with st.spinner(
                    "Analysing message with MailShield AI..."
                ):

                    processed = transform_text(message)

                    vector = tfidf.transform([processed])

                    prediction = model.predict(vector)[0]

                    probabilities = model.predict_proba(vector)[0]

                    classes = list(model.classes_)

                    spam_index = classes.index(1)
                    ham_index = classes.index(0)

                    spam_probability = (
                        probabilities[spam_index] * 100
                    )

                    ham_probability = (
                        probabilities[ham_index] * 100
                    )

                    st.session_state["scan_result"] = {
                        "prediction": int(prediction),
                        "spam_probability": float(spam_probability),
                        "ham_probability": float(ham_probability)
                    }

            except Exception as e:

                st.error(
                    "An error occurred during message analysis."
                )
                st.exception(e)

    if "scan_result" in st.session_state:

        result = st.session_state["scan_result"]

        prediction = result["prediction"]

        spam_probability = result["spam_probability"]
        ham_probability = result["ham_probability"]

        if prediction == 1:

            status = "SPAM DETECTED"
            heading = "Potential Threat Detected"
            symbol = "🚨"

            description = (
                "This message has been identified as potential spam. "
                "Be cautious with unexpected links, payment requests "
                "and requests for personal information."
            )

            result_class = "spam"
            confidence = spam_probability

        else:

            status = "MESSAGE CLASSIFIED AS LEGITIMATE"
            heading = "No Spam Detected"
            symbol = "🛡️"

            description = (
                "The message has been classified as legitimate by "
                "the trained model. Always verify unexpected requests "
                "before sharing sensitive information."
            )

            result_class = "ham"
            confidence = ham_probability

        render_html(f"""
        <div class="analysis-heading">Analysis Results</div>

        <div class="analysis-layout">

            <div class="analysis-result {result_class}">

                <div class="result-topline">
                    <div class="result-category">
                        MAILSHIELD AI / THREAT ANALYSIS
                    </div>
                    <div class="result-status">{status}</div>
                </div>

                <div class="result-main">
                    <div class="result-symbol">{symbol}</div>
                    <div>
                        <h2>{heading}</h2>
                        <div class="result-description">
                            {description}
                        </div>
                    </div>
                </div>

                <div class="result-footnote">
                    ✦ Analysis completed using your trained
                    Linear SVM classifier
                </div>

            </div>

            <div class="confidence-panel">

                <div class="confidence-label">
                    MODEL CONFIDENCE ESTIMATE
                </div>

                <div class="confidence-ring"
                     style="background: conic-gradient(
                        {'#ff6685' if prediction == 1 else '#36d9a5'}
                        {confidence}%,
                        #26374c {confidence}%
                     );">

                    <div class="confidence-inner">
                        <div class="confidence-number">
                            {confidence:.2f}%
                        </div>
                        <div class="confidence-caption">
                            Confidence estimate
                        </div>
                    </div>

                </div>

                <div class="confidence-note">
                    Based on the model's predicted class probability
                </div>

            </div>

        </div>

        <div class="model-tags">
            <div class="model-tag">🧠 Linear SVM</div>
            <div class="model-tag">🔢 TF-IDF Features</div>
            <div class="model-tag">⚡ NLP Processing</div>
            <div class="model-tag">✓ Prediction Complete</div>
        </div>

        <div class="probability-panel">

            <div class="probability-title">
                Class Probability Breakdown
            </div>

            <div class="probability-row">
                <div class="probability-info">
                    <div class="probability-name">
                        🟢 Legitimate Message
                    </div>
                    <div class="probability-value">
                        {ham_probability:.2f}%
                    </div>
                </div>

                <div class="probability-track">
                    <div class="probability-fill legitimate-fill"
                         style="width: {ham_probability}%;"></div>
                </div>
            </div>

            <div class="probability-row">
                <div class="probability-info">
                    <div class="probability-name">
                        🔴 Spam Message
                    </div>
                    <div class="probability-value">
                        {spam_probability:.2f}%
                    </div>
                </div>

                <div class="probability-track">
                    <div class="probability-fill spam-fill"
                         style="width: {spam_probability}%;"></div>
                </div>
            </div>

            <div class="probability-note">
                These values are model probability estimates,
                not guarantees. The final classification is
                determined by model.predict().
            </div>

        </div>
        """)


# ============================================================
# MODEL INSIGHTS
# ============================================================

elif page == "Model Insights":

    page_header(
        "INTELLIGENCE / MODEL",
        "Model Insights",
        "Explore the technology powering MailShield AI."
    )

    render_html("""
    <div class="hero">
        <div class="hero-tag">✦ MACHINE LEARNING ENGINE</div>
        <h2>Intelligence behind every prediction.</h2>
        <p>
            MailShield AI uses a machine learning pipeline designed
            to analyse text patterns and identify spam.
        </p>
    </div>
    """)

    render_html(
        '<div class="section-title">Model Configuration</div>'
    )

    a, b, c = st.columns(3)

    with a:
        render_html("""
        <div class="stat-card">
            <div class="stat-label">CLASSIFICATION MODEL</div>
            <div class="stat-value" style="font-size:23px;">
                Linear SVM
            </div>
            <p style="color:#8299b3;font-size:12px;">
                Linear kernel
            </p>
        </div>
        """)

    with b:
        render_html("""
        <div class="stat-card">
            <div class="stat-label">FEATURE EXTRACTION</div>
            <div class="stat-value" style="font-size:23px;">
                TF-IDF
            </div>
            <p style="color:#8299b3;font-size:12px;">
                Unigrams + Bigrams
            </p>
        </div>
        """)

    with c:

        record_count = (
            f"{metrics_data['dataset_records']:,}"
            if metrics_data is not None
            else "N/A"
        )

        render_html(f"""
        <div class="stat-card">
            <div class="stat-label">DATASET RECORDS</div>
            <div class="stat-value">{record_count}</div>
            <p style="color:#8299b3;font-size:12px;">
                Total records used for evaluation
            </p>
        </div>
        """)

    if metrics_data is not None:

        st.caption(
            f"Dataset composition: "
            f"{metrics_data['legitimate_records']:,} legitimate messages · "
            f"{metrics_data['spam_records']:,} spam messages"
        )

    render_html(
        '<div class="section-title">Final Test Performance</div>'
    )

    if metrics_data is not None:

        live_metrics_table = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],

            "Linear SVM": [
                f"{metrics_data['accuracy'] * 100:.2f}%",
                f"{metrics_data['precision'] * 100:.2f}%",
                f"{metrics_data['recall'] * 100:.2f}%",
                f"{metrics_data['f1'] * 100:.2f}%"
            ]
        })

        st.dataframe(
            live_metrics_table,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### Confusion Matrix")

        cm = metrics_data["confusion_matrix"]

        confusion_df = pd.DataFrame(
            cm,
            index=[
                "Actual Legitimate",
                "Actual Spam"
            ],
            columns=[
                "Predicted Legitimate",
                "Predicted Spam"
            ]
        )

        st.dataframe(
            confusion_df,
            use_container_width=True
        )

        st.markdown("#### Classification Report")

        report_df = pd.DataFrame(
            metrics_data["classification_report"]
        ).transpose()

        st.dataframe(
            report_df.round(3),
            use_container_width=True
        )

        st.caption(
            f"Evaluation performed on "
            f"{metrics_data['test_records']:,} test messages "
            f"from a {metrics_data['dataset_records']:,}-record "
            "dataset, using the same 80:20 stratified split "
            "as the notebook."
        )

    else:

        st.warning(
            "The evaluation report cannot be displayed because "
            f"the dataset could not be loaded. Details: {metrics_error}"
        )

    render_html("""
    <div class="panel">
        <div class="panel-title">⚙️ Text Processing Pipeline</div>

        <div class="feature">
            <div class="feature-icon">1️⃣</div>
            <div>
                <div class="feature-name">Text Cleaning</div>
                <div class="feature-text">
                    Lowercasing and URL replacement.
                </div>
            </div>
        </div>

        <div class="feature">
            <div class="feature-icon">2️⃣</div>
            <div>
                <div class="feature-name">Tokenization</div>
                <div class="feature-text">
                    Splitting text into individual tokens.
                </div>
            </div>
        </div>

        <div class="feature">
            <div class="feature-icon">3️⃣</div>
            <div>
                <div class="feature-name">
                    Stopword Removal & Stemming
                </div>
                <div class="feature-text">
                    Removing common words and reducing words to stems.
                </div>
            </div>
        </div>

        <div class="feature">
            <div class="feature-icon">4️⃣</div>
            <div>
                <div class="feature-name">TF-IDF Vectorization</div>
                <div class="feature-text">
                    Converting text into numerical feature vectors.
                </div>
            </div>
        </div>

        <div class="feature">
            <div class="feature-icon">5️⃣</div>
            <div>
                <div class="feature-name">Linear SVM Classification</div>
                <div class="feature-text">
                    Predicting legitimate or spam messages.
                </div>
            </div>
        </div>
    </div>
    """)


# ============================================================
# FOOTER
# ============================================================

render_html("""
<div class="footer">
    <b style="color:#42d4e5;">🛡️ MAILSHIELD AI</b><br>
    Intelligent Spam & Phishing Detection<br>
    Built with Python · Streamlit · NLP · Machine Learning
</div>
""")
