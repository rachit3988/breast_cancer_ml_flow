from sklearn.ensemble import RandomForestClassifier
from src.config import MODEL_PARAMS

def train_model(X_train, y_train):
    model = RandomForestClassifier(**MODEL_PARAMS)
    model.fit(X_train, y_train)
    return model
