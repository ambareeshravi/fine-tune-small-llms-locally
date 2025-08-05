import pandas as pd

splits = {
    'train': 'synthetic_text_to_sql_train.snappy.parquet',
    'test': 'synthetic_text_to_sql_test.snappy.parquet'
}
train_df = pd.read_parquet("hf://datasets/gretelai/synthetic_text_to_sql/" + splits["train"])
train_df.to_csv("train.csv")
test_df = pd.read_parquet("hf://datasets/gretelai/synthetic_text_to_sql/" + splits["test"])
test_df.to_csv("test.csv")
