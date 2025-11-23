# ============================================================
# SENTIMENT ANALYSIS PROJECT (AUTO-DETECT VERSION)
# DAY 1: Cleaning & Preprocessing
# DAY 2: EDA
# DAY 3: Model Training & Evaluation
# ============================================================

# -----------------------------
# 📘 DAY 1: DATA CLEANING & PREPROCESSING
# -----------------------------
import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# --- LOAD DATASET ---
df = pd.read_csv("chat.csv", encoding='utf-8')
print("Columns in dataset:", list(df.columns))
print("\nFirst 5 rows:")
print(df.head())

# --- DETECT TEXT & SENTIMENT COLUMNS ---
possible_text_cols = [c for c in df.columns if any(x in c.lower() for x in ['review','text','comment','message','content'])]
possible_sent_cols = [c for c in df.columns if any(x in c.lower() for x in ['sentiment','label','target','polarity','emotion'])]

text_col = possible_text_cols[0] if possible_text_cols else df.columns[0]
sent_col = possible_sent_cols[0] if possible_sent_cols else df.columns[-1]

print(f"\n✅ Detected text column: {text_col}")
print(f"✅ Detected sentiment column: {sent_col}")

# --- CLEAN DATA ---
df = df.drop_duplicates()
df = df.dropna(subset=[text_col, sent_col])

# --- TEXT CLEANING FUNCTION ---
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www.\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['cleaned_review'] = df[text_col].apply(clean_text)

# --- NORMALIZATION ---
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)

df['processed_review'] = df['cleaned_review'].apply(preprocess_text)

# --- SENTIMENT ENCODING (AUTO DETECT) ---
df[sent_col] = df[sent_col].astype(str).str.lower().str.strip()
print("\nUnique sentiment values in dataset:", df[sent_col].unique())

# Smart mapping for any label variation
mapping_dict = {
    'positive': 1, 'pos': 1, 'good': 1, 'favorable': 1, 'happy': 1,
    'negative': 0, 'neg': 0, 'bad': 0, 'unfavorable': 0, 'sad': 0,
    'neutral': 2, 'neu': 2, 'average': 2, 'ok': 2, 'mixed': 2
}

df['sentiment_encoded'] = df[sent_col].map(mapping_dict)

# If still NaN, fill neutrals
df['sentiment_encoded'] = df['sentiment_encoded'].fillna(2).astype(int)

# --- SAVE CLEANED DATASET ---
df.to_csv("cleaned_reviews.csv", index=False, encoding='utf-8')

print("\n✅ Data Cleaning & Preprocessing Completed Successfully!")
print(f"🧾 Cleaned dataset saved as 'cleaned_reviews.csv'")
print(f"📊 Total rows after cleaning: {len(df)}")
print(f"🔤 Columns: {list(df.columns)}")

# ============================================================
# 📗 DAY 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import itertools

# --- Load cleaned dataset ---
df = pd.read_csv("cleaned_reviews.csv", encoding='utf-8')
print("\nLoaded Cleaned Dataset:", df.shape)

# --- Basic Info ---
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())

# --- Sentiment Distribution ---
plt.figure(figsize=(6,4))
sns.countplot(x='sentiment_encoded', data=df, color='skyblue')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment (0=Negative, 1=Positive, 2=Neutral)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# --- Review Length Analysis ---
df['review_length'] = df['processed_review'].astype(str).apply(len)
plt.figure(figsize=(6,4))
sns.histplot(df['review_length'], bins=40, kde=True)
plt.title("Distribution of Review Lengths")
plt.xlabel("Number of Characters")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# --- Average Review Length by Sentiment ---
avg_len = df.groupby('sentiment_encoded')['review_length'].mean().reset_index()
plt.figure(figsize=(6,4))
sns.barplot(x='sentiment_encoded', y='review_length', data=avg_len, palette='coolwarm')
plt.title("Average Review Length per Sentiment")
plt.xlabel("Sentiment (0=Neg, 1=Pos, 2=Neu)")
plt.ylabel("Avg Review Length")
plt.tight_layout()
plt.show()

# --- Word Clouds for Each Sentiment ---
def generate_wordcloud(text, title):
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(' '.join(text))
    plt.figure(figsize=(8,4))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title, fontsize=14)
    plt.show()

sentiments = {0: "Negative", 1: "Positive", 2: "Neutral"}
for code, name in sentiments.items():
    if code in df['sentiment_encoded'].values:
        generate_wordcloud(df[df['sentiment_encoded'] == code]['processed_review'], f"Word Cloud - {name} Reviews")

# --- Top Frequent Words ---
def get_top_words(texts, n=15):
    words = list(itertools.chain.from_iterable([t.split() for t in texts]))
    return pd.DataFrame(Counter(words).most_common(n), columns=['word', 'count'])

top_words = get_top_words(df['processed_review'])
plt.figure(figsize=(8,4))
sns.barplot(y='word', x='count', data=top_words, palette='viridis')
plt.title("Top 15 Most Frequent Words (All Reviews)")
plt.xlabel("Count")
plt.ylabel("Word")
plt.tight_layout()
plt.show()

# --- Sentiment Ratio Summary ---
sentiment_counts = df['sentiment_encoded'].value_counts(normalize=True) * 100
print("\nSentiment Percentage Distribution (%):\n", sentiment_counts)
print("\n✅ EDA Completed Successfully!")

# ============================================================
# 📘 DAY 3: MODEL TRAINING & EVALUATION
# ============================================================
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# --- Prepare features and labels ---
X = df['processed_review']
y = df['sentiment_encoded']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining samples: {len(X_train)}, Testing samples: {len(X_test)}")

# --- TF-IDF Vectorization ---
tfidf = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
print("TF-IDF vectorization complete. Feature size:", X_train_tfidf.shape[1])

# --- Model Training ---
model = LogisticRegression(max_iter=200)
model.fit(X_train_tfidf, y_train)
print("✅ Model training complete!")

# --- Predictions ---
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print("\n📊 Model Performance Report")
print("----------------------------")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Negative', 'Positive', 'Neutral'],
            yticklabels=['Negative', 'Positive', 'Neutral'])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# --- Feature Importance ---
feature_names = np.array(tfidf.get_feature_names_out())
coefs = model.coef_

for i, label in enumerate(['Negative', 'Positive', 'Neutral']):
    top_words = feature_names[np.argsort(coefs[i])[-10:]]
    print(f"\nTop predictive words for {label}: {list(top_words)}")

# --- Save Model & Vectorizer ---
with open("sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("\n💾 Model and vectorizer saved as:")
print(" - sentiment_model.pkl")
print(" - tfidf_vectorizer.pkl")

# --- Quick Test Predictions ---
sample = ["The product quality is amazing!", "Worst service ever.", "It's okay, not great."]
sample_tfidf = tfidf.transform(sample)
pred = model.predict(sample_tfidf)
sent_map = {0:"Negative", 1:"Positive", 2:"Neutral"}

print("\n🔍 Sample Predictions:")
for s, p in zip(sample, pred):
    print(f"Text: {s} --> Sentiment: {sent_map[p]}")

print("\n✅ All Steps (Day 1–3) Completed Successfully! Ready for Dashboard Deployment.")
