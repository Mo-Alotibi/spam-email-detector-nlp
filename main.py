import pandas as pd
from src.eda import EDAReport
from src.pipeline import MLPipeline


def main():
    data_path = "data/emails.csv"

    # 1. Run EDA (Will save plots to data/)
    print("--- Running EDA ---")
    eda = EDAReport(data_path)
    eda.generate_report()

    # 2. Load Data & Train Pipeline
    print("\n--- Initializing Pipeline ---")
    df = pd.read_csv(data_path)

    pipeline = MLPipeline(vocab_size=3000, max_len=128, embed_dim=64)
    pipeline.train(df)
    pipeline.save_pipeline()

    # 3. Inference Example
    print("\n--- Testing Inference ---")
    test_email_1 = "URGENT! You have won a $1,000,000 cash prize. Click here to claim your reward immediately!"
    test_email_2 = "Hey team, just checking in on the quarterly report deadline. Let me know if you need help."

    print(f"Email 1: {test_email_1} \nPrediction: {pipeline.inference(test_email_1)}")
    print(f"Email 2: {test_email_2} \nPrediction: {pipeline.inference(test_email_2)}")


if __name__ == "__main__":
    main()
