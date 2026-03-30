# =========================
# 1. IMPORT LIBRARIES
# =========================
import numpy as np
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# =========================
# 2. DOWNLOAD NLTK DATA
# =========================
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# =========================
# 3. LOAD DATA
# =========================
df = pd.read_csv("dataset/UpdatedResumeDataSet.csv")

print("Dataset size:", df.shape)
print("\nCategory distribution:\n", df['Category'].value_counts())

# =========================
# 4. TEXT CLEANING
# =========================
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'http\S+', '', str(text))
    text = re.sub(r'\W', ' ', text)
    text = text.lower()

    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]

    return " ".join(words)

df['cleaned_resume'] = df['Resume'].apply(clean_text)

# =========================
# 5. LABEL ENCODING
# =========================
le = LabelEncoder()
df['Category'] = le.fit_transform(df['Category'])

# =========================
# 6. TF-IDF
# =========================
tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(df['cleaned_resume']).toarray()
y = df['Category']

# =========================
# 7. TRAIN TEST SPLIT (FIXED)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 8. MODEL TRAINING
# =========================
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# =========================
# 9. PREDICTION
# =========================
y_pred = model.predict(X_test)

print("\nPredicted:", y_pred)
print("Actual:", y_test.values)

# =========================
# 10. EVALUATION
# =========================
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=1))

print("\nModel Training Completed Successfully!")

# =========================
# 11. TEST SAMPLE
# =========================
def predict_resume(text):
    text = clean_text(text)
    vector = tfidf.transform([text]).toarray()
    pred = model.predict(vector)
    return le.inverse_transform(pred)[0]

sample_resume = "Experienced Python developer with machine learning skills"
print("\nPredicted Category:", predict_resume(sample_resume))