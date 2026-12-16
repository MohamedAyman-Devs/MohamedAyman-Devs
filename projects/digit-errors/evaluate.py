"""Compare two classifiers on the same held-out handwritten digits."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def evaluate():
    x, y = load_digits(return_X_y=True)
    train, test, labels, truth = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )
    scores = {}
    for name, model in [("Majority", DummyClassifier(strategy="most_frequent")),
                        ("RBF SVM", SVC())]:
        pred = model.fit(train, labels).predict(test)
        scores[name] = (accuracy_score(truth, pred),
                        f1_score(truth, pred, average="macro"))
    return scores, confusion_matrix(truth, pred), test, truth, pred


if __name__ == "__main__":
    scores, matrix, test, truth, pred = evaluate()
    print(scores, "errors", sum(truth != pred), "of", len(test))
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), layout="constrained")
    fig.suptitle("Handwritten digits   /   errors on the test split",
                 fontsize=16, color="#143450")
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, (truth != pred).nonzero()[0]):
        ax.imshow(test[i].reshape(8, 8), cmap="Blues", vmin=0, vmax=16)
        ax.set_title(f"Actual {truth[i]}   ·   Predicted {pred[i]}", color="#156960")
    fig.savefig("errors.png", dpi=150)
    print(matrix)
