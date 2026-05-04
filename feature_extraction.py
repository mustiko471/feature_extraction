# ==========================================
# IMPORT LIBRARY
# ==========================================
import streamlit as st
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# ==========================================
# DOWNLOAD NLTK RESOURCE
# ==========================================
nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

# ==========================================
# FUNCTION: LOAD DATASET (CSV)
# ==========================================
def load_dataset(uploaded_file):
    df = pd.read_csv(uploaded_file)

    # pastikan ada kolom 'text'
    if 'text' not in df.columns:
        st.error("Dataset harus memiliki kolom 'text'")
        return None

    return df['text'].tolist()


# ==========================================
# FUNCTION: PREPROCESSING
# ==========================================
def preprocess_text(text):

    text = re.sub('<.*?>', '', text)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)

    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]

    return " ".join(tokens)  # langsung return string


# ==========================================
# FUNCTION: TF-IDF FEATURE EXTRACTION
# ==========================================
def tfidf_extraction(docs):

    vectorizer = TfidfVectorizer(max_features=1000)
    X = vectorizer.fit_transform(docs)

    return X, vectorizer


# ==========================================
# STREAMLIT UI
# ==========================================
st.title("Feature Extraction - Corpus/Dataset")

uploaded_file = st.file_uploader("Upload Dataset CSV", type=["csv"])

if uploaded_file:

    documents = load_dataset(uploaded_file)

    if documents:

        if st.button("Start Feature Extraction"):

            with st.spinner("Processing..."):

                # Preprocessing semua dokumen
                processed_docs = [preprocess_text(doc) for doc in documents]

                # TF-IDF
                X, vectorizer = tfidf_extraction(processed_docs)

                feature_names = vectorizer.get_feature_names_out()

                # DataFrame
                df_tfidf = pd.DataFrame(
                    X.toarray(),
                    columns=feature_names
                )

                st.subheader("TF-IDF Matrix")
                st.dataframe(df_tfidf.head())

                # ==================================
                # TOP KEYWORDS PER DOCUMENT
                # ==================================
                st.subheader("Top Keywords per Document")

                for i, row in enumerate(X.toarray()):
                    top_idx = row.argsort()[-5:][::-1]
                    keywords = [feature_names[j] for j in top_idx]

                    st.write(f"Doc {i+1}: {', '.join(keywords)}")