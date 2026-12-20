import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
data=pd.read_csv('email.csv')
data = pd.DataFrame(data)
data = data[data['Category'].isin(['ham', 'spam'])]
data['Original_Message'] = data['Message'].copy()
data['Message'] = data['Message'].str.lower()
import re
def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text
data['Message'] = data['Message'].apply(clean_text)
data['Message'] = data['Message'].str.strip()
data['Message'] = data['Message'].str.replace(
    r'\s+', ' ', regex=True
)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data['Message'])
y = data['Category']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
model = MultinomialNB()
model.fit(X_train, y_train)
"""y_pred = model.predict(X_test)
print(y_pred[:10])
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy * 100)
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred, labels=['ham', 'spam'])

print(cm)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(
    y_test, y_pred, pos_label='spam'
))

print("Recall:", recall_score(
    y_test, y_pred, pos_label='spam'
))

print("F1 Score:", f1_score(
    y_test, y_pred, pos_label='spam'
))"""
joblib.dump(model, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

print("Model and Vectorizer saved successfully!")