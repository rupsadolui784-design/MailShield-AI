# MailShield AI – Spam & Phishing Detection System

An AI-powered message classification application built using Python, Scikit-learn, and Streamlit. MailShield AI helps identify spam and potentially fraudulent messages using Natural Language Processing (NLP) and Machine Learning.

**GitHub Repository:** [MailShield AI](https://github.com/rupsadolui784-design/MailShield-AI)

## Features

- **Spam Detection:** Classifies messages as Spam or Ham (Legitimate).
- **Message Scanner:** Allows users to enter messages and receive predictions.
- **Interactive Dashboard:** Displays project and dataset insights.
- **Model Insights:** Presents model evaluation metrics and performance.
- **Text Preprocessing:** Cleans and processes messages before classification.
- **TF-IDF Vectorization:** Converts text into numerical features.
- **Linear SVM:** Uses a trained Support Vector Machine classifier.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Plotly
- TF-IDF
- Support Vector Machine (SVM)

## Machine Learning Workflow

1. Dataset loading and exploration
2. Data cleaning and preprocessing
3. Text normalization and stemming
4. TF-IDF feature extraction
5. Train-test splitting
6. Linear SVM model training
7. Model evaluation
8. Streamlit application development

## Model Performance

The application uses a Linear Support Vector Machine (SVM) classifier with TF-IDF feature extraction.

Model evaluation metrics are calculated using a separate test dataset. Detailed performance results, including accuracy, precision, recall, F1-score, and confusion matrix, are available in the training notebook.

## Project Structure

```text
MailShield-AI/
│
├── spam_app.py
├── Spam_email.ipynb
├── spam_detector_svm.pkl
├── vectorizer.pkl
├── spam.csv
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── dashboard.png
    ├── message_scanner.png
    └── model_insights.png
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/rupsadolui784-design/MailShield-AI.git
```

### 2. Navigate to the Project Folder

```bash
cd MailShield-AI
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run spam_app.py
```

## Application Screenshots

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Message Scanner

![Message Scanner](screenshots/message_scanner.png)

### Model Insights

![Model Insights](screenshots/model_insights.png)

## Future Improvements

- Improve detection of phishing and suspicious messages.
- Evaluate additional machine learning algorithms.
- Expand the dataset with more diverse messages.
- Improve model performance on previously unseen messages.

## Author

Developed as a Machine Learning and Natural Language Processing project.
