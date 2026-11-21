"""Create the train/test split.

Usage: python -m src.core.make_split
Writes data/processed/train.csv and data/processed/test.csv.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.core.config import PROCESSED_DIR, RANDOM_STATE, RAW_FILE, TARGET, TEST_SIZE


def main():
    df = pd.read_csv(RAW_FILE)

    # Stratify by the label to keep the default rate close in both sets.
    # The fixed seed keeps the same applications in each split on a rerun.
    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )

    # Write the two splits separately so training can read its own file.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    # Show the row counts and label rates to check the split.
    print(f"train: {len(train)} rows, default rate {train[TARGET].mean():.3f}")
    print(f"test:  {len(test)} rows, default rate {test[TARGET].mean():.3f}")


if __name__ == "__main__":
    main()
