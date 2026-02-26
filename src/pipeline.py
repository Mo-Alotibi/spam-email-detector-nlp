import pandas as pd
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from src.preprocessing import Preprocessor
from src.tokenizer import SimpleTokenizer
from src.llm_model import TinyTransformer
from src.spam_model import SpamDetectorRF


class MLPipeline:
    def __init__(self, vocab_size=5000, max_len=64, embed_dim=64):
        self.preprocessor = Preprocessor()
        self.tokenizer = SimpleTokenizer(vocab_size=vocab_size, max_len=max_len)
        self.transformer = TinyTransformer(vocab_size=vocab_size, embed_dim=embed_dim, max_len=max_len)
        self.rf_model = SpamDetectorRF()

    def train(self, df: pd.DataFrame):
        print("1. Preprocessing data...")
        df_clean = self.preprocessor.fit_transform(df)

        print("2. Fitting Tokenizer...")
        self.tokenizer.fit(df_clean['cleaned_text'].tolist())

        print("3. Generating Embeddings via Transformer...")
        tokens = [self.tokenizer.encode(t) for t in df_clean['cleaned_text'].tolist()]
        tokens_tensor = torch.tensor(tokens, dtype=torch.long)

        embeddings = self.transformer.get_embeddings(tokens_tensor).numpy()
        labels = df_clean['label_num'].values

        print("4. Training Random Forest ML Model...")
        X_train, X_test, y_train, y_test = train_test_split(embeddings, labels, test_size=0.2, random_state=42,
                                                            stratify=labels)

        self.rf_model.fit(X_train, y_train)

        print("5. Evaluating Model...")
        metrics = self.rf_model.evaluate(X_test, y_test)
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")

    def save_pipeline(self, base_path: str = "models/"):
        import os
        os.makedirs(base_path, exist_ok=True)
        self.tokenizer.save(os.path.join(base_path, "tokenizer.json"))
        torch.save(self.transformer.state_dict(), os.path.join(base_path, "transformer.pth"))
        self.rf_model.save(os.path.join(base_path, "rf_model.pkl"))
        print(f"Pipeline components saved to {base_path}")

    def inference(self, raw_text: str) -> str:
        """Run prediction on a new incoming raw email."""
        cleaned = self.preprocessor.clean_text(raw_text)
        tokens = self.tokenizer.encode(cleaned)
        tokens_tensor = torch.tensor([tokens], dtype=torch.long)
        embedding = self.transformer.get_embeddings(tokens_tensor).numpy()

        pred = self.rf_model.predict(embedding)[0]
        return "Spam" if pred == 1 else "Not Spam (Ham)"
