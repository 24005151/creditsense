"""Create the train/test split.

Usage: python -m src.make_split
Writes data/processed/train.csv and data/processed/test.csv.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import PROCESSED_DIR, RANDOM_STATE, RAW_FILE, TARGET, TEST_SIZE


def main():
    df = pd.read_csv(RAW_FILE)

    # Stratified 80/20 split so both sets keep the same default rate
    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print(f"train: {len(train)} rows, default rate {train[TARGET].mean():.3f}")
    print(f"test:  {len(test)} rows, default rate {test[TARGET].mean():.3f}")


if __name__ == "__main__":
    main()
