import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


class EDAReport:
    def __init__(self, data_path: str):
        self.df = pd.read_csv(data_path)

    def generate_report(self, output_dir: str = "data/"):
        """Generates EDA summary and visualizations."""
        os.makedirs(output_dir, exist_ok=True)

        # Label Distribution
        plt.figure(figsize=(6, 4))
        sns.countplot(data=self.df, x='label')
        plt.title('Spam vs Ham Distribution')
        plt.savefig(os.path.join(output_dir, 'label_distribution.png'))
        plt.close()

        # Text Length Analysis
        self.df['text_len'] = self.df['text'].astype(str).apply(len)
        plt.figure(figsize=(8, 5))
        sns.histplot(self.df['text_len'], bins=50, kde=True)
        plt.title('Distribution of Email Text Lengths')
        plt.xlim(0, 5000)  # Trimmed for visual clarity due to extreme outliers
        plt.savefig(os.path.join(output_dir, 'text_length_dist.png'))
        plt.close()

        # Boxplot for Outliers
        plt.figure(figsize=(6, 4))
        sns.boxplot(x='label', y='text_len', data=self.df)
        plt.title('Text Length by Label')
        plt.ylim(0, 5000)
        plt.savefig(os.path.join(output_dir, 'length_boxplot.png'))
        plt.close()

        print(f"EDA Summary Statistics:\n{self.df.describe(include='all')}")
        print("\nEDA Visualizations saved to data/ directory.")