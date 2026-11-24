"""I split the supplied applications into development and reserved test files.

I split first, before any exploration or modelling, so the reserved records can never influence a choice.
Usage: python -m src.core.make_split
Writes data/processed/train.csv (4,800 rows) and data/processed/test.csv (1,200 rows).
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.core.config import PROCESSED_DIR, RANDOM_STATE, RAW_FILE, TARGET, TEST_SIZE


def main():
    """I read the supplied file, split it 80/20 keeping the default rate equal, and write the two files."""
    df = pd.read_csv(RAW_FILE)

    # Stratifying on the label keeps the default rate (about 25.5%) the same in both files.
    # The fixed seed means a rerun puts exactly the same applications in each file.
    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )

    # Two separate files, so development code only ever needs to open train.csv.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    # I print the sizes and default rates as a quick check that stratification worked.
    print(f"train: {len(train)} rows, default rate {train[TARGET].mean():.3f}")
    print(f"test:  {len(test)} rows, default rate {test[TARGET].mean():.3f}")


if __name__ == "__main__":
    main()
