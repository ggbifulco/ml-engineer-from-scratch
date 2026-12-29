"""Trains the model and declares how good it is"""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import training_table


def train(payments):
    """A bundle: the model, the threshold above which a payment is blocked, the AUC we promise"""
    X, y = training_table(payments)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    return {"model": model, "threshold": 0.5, "auc": float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))}
