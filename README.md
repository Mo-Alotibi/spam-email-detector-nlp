# 📧 Spam Email Detection Pipeline (NLP)

An end-to-end, production-ready machine learning pipeline for classifying emails as Spam or Ham. This project demonstrates advanced Natural Language Processing (NLP) techniques, data balancing, and the implementation of a custom-built PyTorch Transformer for text embeddings.

## 🚀 Project Overview

Most standard spam detectors rely on basic TF-IDF vectorization. To demonstrate deeper architectural understanding, this project extracts text embeddings using a **custom Transformer Encoder built from scratch in PyTorch**, complete with positional encoding. These deep contextual embeddings are then passed to a **Scikit-Learn Random Forest Classifier** for robust prediction.

## ✨ Key Engineering Features

* **Custom Transformer LLM**: Built an embedding layer and multi-head attention blocks from scratch using PyTorch to generate dense sequence embeddings.
* **Algorithmic Data Balancing**: Implemented random undersampling to perfectly balance the 71/29 Ham-to-Spam ratio, significantly boosting the model's Recall.
* **Advanced NLP Preprocessing**: 
  * NLTK-based `PorterStemmer` to reduce morphological variance.
  * Dynamic sequence truncation (`max_len=128`) to neutralize extreme outliers (32k+ character emails) without dropping data.
  * Smart missing-value imputation.
* **Modular OOP Architecture**: Codebase is separated into independent modules (`preprocessing`, `tokenizer`, `llm_model`, `spam_model`, `pipeline`) for easy scaling and API integration.

## 📊 Model Performance

After implementing data-level class balancing and NLP stemming, the Random Forest model achieved highly balanced and reliable metrics on the test set:

| Metric | Score | Note |
| :--- | :--- | :--- |
| **Accuracy** | `86.29%` | True accuracy on a perfectly balanced 1:1 dataset. |
| **Precision** | `87.05%` | High confidence when flagging an email as spam. |
| **Recall** | `85.21%` | Successfully catches the vast majority of true spam. |
| **F1-Score** | `86.12%` | Excellent harmonic mean demonstrating robust real-world utility. |
 
⚙️ Installation & Setup
Clone the repository:

Bash
git clone [https://github.com/Mo-Alotibi/spam-email-detector-nlp.git](https://github.com/Mo-Alotibi/spam-email-detector-nlp.git)
cd spam-email-detector-nlp
Create a virtual environment:

Bash
python -m venv .venv
source .venv/Scripts/activate  # On Windows
Install dependencies:

Bash
pip install -r requirements.txt
💻 Usage
To execute the entire pipeline (EDA generation -> Preprocessing -> Tokenization -> Transformer Embedding -> RF Training -> Inference), simply run:

Bash
python main.py
🛠️ Technologies Used
Python 3.12+

PyTorch

Scikit-Learn

Pandas & NumPy

NLTK

Matplotlib & Seaborn
## 📂 Repository Structure

```text
├── data/
│   ├── emails.csv                # The raw dataset
│   └── *.png                     # Auto-generated EDA visualizations
├── models/
│   ├── rf_model.pkl              # Saved Random Forest classifier
│   ├── tokenizer.json            # Saved vocabulary mappings
│   └── transformer.pth           # Saved PyTorch embedding weights
├── src/
│   ├── eda.py                    # Exploratory Data Analysis generator
│   ├── llm_model.py              # PyTorch Transformer architecture
│   ├── pipeline.py               # Orchestration of training & inference
│   ├── preprocessing.py          # Data cleaning, stemming, and balancing
│   ├── spam_model.py             # Classifier wrapper and evaluation logic
│   └── tokenizer.py              # Word-level text encoder
├── main.py                       # CLI Entry point
├── requirements.txt              # Project dependencies
└── README.md

 