from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from src.config import TEST_SIZE, RANDOM_STATE, TARGET_COLUMN


def split_data(df):

    # Drop useless columns
    df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]

    # Encode target (M/B → 1/0)
    if y.dtype == "object":
        le = LabelEncoder()
        y = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test
