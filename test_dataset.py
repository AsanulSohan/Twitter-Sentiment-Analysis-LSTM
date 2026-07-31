import pandas as pd


columns = [
    "sentiment",
    "id",
    "date",
    "query",
    "user",
    "text"
]


data = pd.read_csv(
    "dataset/training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    names=columns
)


print(data.head())

print("\nDataset Shape:")
print(data.shape)