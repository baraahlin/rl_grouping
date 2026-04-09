# evaluate_grouping.py

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score
)


def extract_selected_features(tasks, assignment):
    """
    Extract indices of features NOT discarded
    """
    selected = np.where(assignment != -1)[0]
    return selected


def evaluate_knn(X_train, y_train, X_test, y_test, feature_idx, k=5):
    """
    Train and evaluate KNN on selected features
    """

    if len(feature_idx) == 0:
        return None

    X_train_sel = X_train[:, feature_idx]
    X_test_sel = X_test[:, feature_idx]

    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X_train_sel, y_train)

    y_pred = clf.predict(X_test_sel)

    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, average="binary"),
        "recall": recall_score(y_test, y_pred, average="binary"),
        "precision": precision_score(y_test, y_pred, average="binary")
    }

    return results


def evaluate_grouping_result(result, X_train, y_train, X_test, y_test):
    """
    Full evaluation pipeline after RL grouping
    """

    assignment = result["best_assignment"]
    tasks = result["best_tasks"]

    selected_features = extract_selected_features(tasks, assignment)

    metrics = evaluate_knn(
        X_train, y_train,
        X_test, y_test,
        selected_features
    )

    return {
        "num_selected_features": len(selected_features),
        "metrics": metrics
    }