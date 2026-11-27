import argparse
import random
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


def breast():
    d = load_breast_cancer()
    # Positive class is malignant, not the original dataset's benign class.
    Xtr, Xte, ytr, yte = train_test_split(
        d.data, 1 - d.target, test_size=0.25, stratify=d.target, random_state=SEED
    )
    pipe = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)
    )
    grid = GridSearchCV(
        pipe,
        {"logisticregression__C": [0.01, 0.1, 1, 10]},
        scoring=["precision", "recall", "f1"],
        refit="recall",
        cv=CV,
    )
    grid.fit(Xtr, ytr)
    print("Pipeline: StandardScaler + LogisticRegression")
    print("Best parameters:", grid.best_params_)
    print("CV recall:", round(grid.best_score_, 4))
    for name, model in [
        ("Logistic Regression", pipe),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=SEED)),
    ]:
        s = cross_val_score(model, Xtr, ytr, cv=CV, scoring="accuracy")
        print(f"{name} 5-fold accuracy: mean={s.mean():.4f}, std={s.std():.4f}")
    print(
        "Test classification report (default threshold):\n",
        classification_report(
            yte,
            grid.predict(Xte),
            target_names=["benign", "malignant"],
            zero_division=0,
        ),
    )
    # Tune threshold using training-only out-of-fold probabilities; never test labels.
    # Nested CV prevents the held-out fold from influencing hyperparameter selection.
    oof = cross_val_predict(grid, Xtr, ytr, cv=CV, method="predict_proba")[:, 1]
    thresholds = np.unique(np.r_[0, oof, 1])
    valid = [t for t in thresholds if recall_score(ytr, oof >= t) >= 0.9]
    threshold = max(
        valid, key=lambda t: (precision_score(ytr, oof >= t, zero_division=0), t)
    )
    prob = grid.predict_proba(Xte)[:, 1]
    print(
        f"Threshold: {threshold:.4f}; training OOF recall: {recall_score(ytr, oof >= threshold):.4f}; held-out recall: {recall_score(yte, prob >= threshold):.4f}"
    )
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    RocCurveDisplay.from_predictions(yte, prob, ax=ax[0, 0])
    PrecisionRecallDisplay.from_predictions(yte, prob, ax=ax[0, 1])
    ConfusionMatrixDisplay.from_predictions(
        yte,
        prob >= threshold,
        display_labels=["benign", "malignant"],
        ax=ax[1, 0],
        colorbar=False,
    )
    sizes, tr, va = learning_curve(
        pipe, Xtr, ytr, cv=CV, train_sizes=np.linspace(0.2, 1, 5), scoring="accuracy"
    )
    ax[1, 1].plot(sizes, tr.mean(1), "o-", label="Train")
    ax[1, 1].plot(sizes, va.mean(1), "o-", label="CV")
    ax[1, 1].set(title="Learning curve", xlabel="Training examples", ylabel="Accuracy")
    ax[1, 1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "evaluation_curves.png", dpi=140)
    plt.close(fig)
    depths = range(1, 16)
    train = []
    test = []
    for depth in depths:
        m = DecisionTreeClassifier(max_depth=depth, random_state=SEED).fit(Xtr, ytr)
        train.append(m.score(Xtr, ytr))
        test.append(m.score(Xte, yte))
    # Descriptive heuristic, not a universal definition or hyperparameter selection.
    start = next((d for d, a, b in zip(depths, train, test) if a - b >= 0.05), None)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(depths), train, "o-", label="Train")
    ax.plot(list(depths), test, "o-", label="Test")
    if start:
        ax.axvline(start, ls="--", label=f"First gap >= 5 points: {start}")
    ax.set(
        xlabel="Maximum depth",
        ylabel="Accuracy",
        title="Decision tree depth experiment",
        xticks=list(depths),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "overfitting.png", dpi=150)
    plt.close(fig)
    print("First depth with train-test gap >= 5 percentage points:", start)
    print("Saved evaluation_curves.png and overfitting.png")


def synthetic():
    rng = random.Random(SEED)
    issues = {
        "low": [
            "request a new mouse",
            "change display theme",
            "update profile",
            "request documentation",
        ],
        "medium": [
            "email sync failing",
            "printer not responding",
            "VPN disconnecting",
            "application running slowly",
        ],
        "high": [
            "production unavailable",
            "database outage",
            "security incident",
            "payment service down",
        ],
    }
    rows = []
    for i in range(600):
        label = rng.choices(list(issues), weights=[0.5, 0.3, 0.2])[0]
        # Intentional ambiguity: some descriptions conflict with the underlying label.
        wording = rng.choice(list(issues)) if rng.random() < 0.25 else label
        text = f"{rng.choice(issues[wording])}; {rng.choice(['reported by staff', 'needs review', 'customer reported', 'support request'])}; case {i + 1}"
        rows.append({"ticket_id": i + 1, "text": text, "priority": label})
    return pd.DataFrame(rows)


def tickets(path):
    if path:
        df = pd.read_csv(path)
        source = f"Instructor/user supplied: {Path(path).name}"
    else:
        df = synthetic()
        source = "Locally generated synthetic tickets (not instructor-provided)"
        df.to_csv(OUT / "synthetic_tickets.csv", index=False)
    if not {"text", "priority"} <= set(df.columns):
        raise ValueError(
            "CSV requires text and priority columns; map instructor columns explicitly."
        )
    df = df.dropna(subset=["text", "priority"]).copy()
    df["text"] = df.text.astype(str)
    df["priority"] = df.priority.astype(str)
    df["normalized"] = (
        df.text.str.lower().str.replace(r"\bcase \d+\b", "", regex=True).str.strip()
    )
    # Group similar synthetic templates across split to avoid duplicate leakage.
    if not path:
        # Remove the case identifier and hold out groups of identical descriptions.
        df["text"] = df["normalized"]
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    a, b = next(splitter.split(df.text, df.priority, groups=df.normalized))
    tr, te = df.iloc[a], df.iloc[b]
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1),
        LogisticRegression(max_iter=2000, random_state=SEED, class_weight="balanced"),
    )
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(
        model, tr.text, tr.priority, groups=tr.normalized, cv=cv, scoring="f1_macro"
    )
    model.fit(tr.text, tr.priority)
    pred = model.predict(te.text)
    labels = model.classes_
    report = classification_report(te.priority, pred, labels=labels, zero_division=0)
    errors = te.loc[te.priority.to_numpy() != pred, ["text", "priority"]].copy()
    errors["predicted"] = pred[te.priority.to_numpy() != pred]
    errors = errors.head(20)
    errors["observation"] = ""
    for ix, row in errors.iterrows():
        errors.loc[ix, "observation"] = (
            "Urgent ticket underestimated; check impact and severity context."
            if row["priority"].lower() == "high"
            else "Urgency overestimated; verify whether the described issue matches the assigned priority."
            if row["predicted"].lower() == "high"
            else "Low/medium boundary unclear; add impact, affected users and workaround details."
        )
    errors.to_csv(OUT / "error_analysis.csv", index=False)
    te[["text", "priority"]].to_csv(OUT / "ticket_test_set.csv", index=False)
    joblib.dump(model, OUT / "ticket_model.joblib")
    print("Data:", source)
    print(
        f"Train={len(tr)}, Test={len(te)}, CV macro F1={scores.mean():.4f} +/- {scores.std():.4f}"
    )
    print(report)
    print("Confusion matrix:\n", confusion_matrix(te.priority, pred, labels=labels))
    print("Misclassified examples saved:", len(errors))
    print(errors[["priority", "predicted", "text"]].head(5).to_string(index=False))
    card = f"# Ticket priority model card\n\nData: {source}. Rows: {len(df)}; train {len(tr)}, test {len(te)}. Seed 42. Stratified group split and five-fold grouped CV prevent repeated normalized descriptions crossing folds. TF-IDF fitted only on training folds.\n\nCV macro F1: {scores.mean():.4f} +/- {scores.std():.4f}.\n\n```\n{report}\n```\n\nError analysis: {len(errors)} actual mistakes exported; observations require human review. Synthetic descriptions deliberately include ambiguity and label noise. Results do not establish production accuracy. Intended for training baseline, not automatic critical ticket routing. High-priority errors need human review. Use same test set for Day 11 comparison.\n"
    (OUT / "model_card.md").write_text(card, encoding="utf-8")
    print("Saved model, model card, test set and error analysis.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["metrics", "tickets", "all"])
    p.add_argument("--tickets", help="Instructor CSV with text,priority columns")
    args = p.parse_args()
    if args.task in ["metrics", "all"]:
        breast()
    if args.task in ["tickets", "all"]:
        tickets(args.tickets)
