import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from src.models.logistic_custom_model import LogisticRegressionSGDModel
#from src.evaluation.plots import plot_metrics

def main():
    # 1. Load data
    df = pd.read_csv("data/preprocessed/combine_dataset.csv")

    X = df.drop("type", axis=1)
    y = df["type"]

    # 2. Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Init model
    model = LogisticRegressionSGDModel(
        learning_rate=0.001,
        max_iter=300
    )

    # 4. Train
    model.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    #plot_metrics(confusion_matrix(y_test, y_pred), y_test, y_score)

if __name__ == "__main__":
    main()
