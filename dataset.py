import pandas as pd
from sklearn.model_selection import train_test_split


df = pd.read_csv("data/logs.csv")

groups = df[["group", "category"]].drop_duplicates()

train_groups, test_groups = train_test_split(
    groups,
    test_size=0.2,
    random_state=42,
    stratify=groups["category"]
)

train = df[df["group"].isin(train_groups["group"])]
test = df[df["group"].isin(test_groups["group"])]

if __name__ == "__main__":
    print("TRAINING")
    print(train["category"].value_counts())

    print("\nTESTING")
    print(test["category"].value_counts())

    print("\nTotal training:", len(train))
    print("Total testing:", len(test))