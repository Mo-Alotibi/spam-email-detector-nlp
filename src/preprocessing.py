import pandas as pd
import re
import nltk
from nltk.stem import PorterStemmer


try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class Preprocessor:
    def __init__(self, remove_outliers=True, balance_data=True, apply_stemming=True):
        self.fill_values = {}
        self.remove_outliers = remove_outliers
        self.balance_data = balance_data
        self.apply_stemming = apply_stemming
        self.stemmer = PorterStemmer()

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 1. Fill Missing Values
        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                val = df[col].median()
                df[col] = df[col].fillna(val)
                self.fill_values[col] = val
            else:
                val = 'unknown' if col == 'text' else df[col].mode()[0]
                df[col] = df[col].fillna(val)
                self.fill_values[col] = val

        # 2. Hard Outlier Removal
        if self.remove_outliers:
            df['temp_len'] = df['text'].apply(lambda x: len(str(x)))
            df = df[df['temp_len'] <= 5000].drop(columns=['temp_len'])

        # 3. Data-Level Balancing
        if self.balance_data:
            spam_df = df[df['label_num'] == 1]
            ham_df = df[df['label_num'] == 0]
            ham_downsampled = ham_df.sample(n=len(spam_df), random_state=42)
            df = pd.concat([spam_df, ham_downsampled]).sample(frac=1, random_state=42).reset_index(drop=True)

        # 4. Clean and Optionally Stem Text
        df['cleaned_text'] = df['text'].apply(self.clean_text)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, val in self.fill_values.items():
            if col in df.columns:
                df[col] = df[col].fillna(val)
        df['cleaned_text'] = df['text'].apply(self.clean_text)
        return df

    def clean_text(self, text: str) -> str:
        text = str(text).lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()

        # Apply Stemming if enabled
        if self.apply_stemming:
            words = text.split()
            stemmed_words = [self.stemmer.stem(word) for word in words]
            text = " ".join(stemmed_words)

        return text