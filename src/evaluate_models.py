import sys
import os
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from tabulate import tabulate


# ==========================================================
# PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

URL_DATASET = DATASET_DIR / "urls.csv"
EMAIL_DATASET = DATASET_DIR / "emails.csv"

URL_MODEL_PATH = MODEL_DIR / "url_model.pkl"
URL_FEATURES_PATH = MODEL_DIR / "url_features.pkl"

EMAIL_MODEL_PATH = MODEL_DIR / "email_model.pkl"
EMAIL_VECTORIZER_PATH = MODEL_DIR / "email_vectorizer.pkl"

OUTPUT_CSV = RESULTS_DIR / "model_evaluation_metrics.csv"


# ==========================================================
# IMPORT URL FEATURE EXTRACTOR
# ==========================================================

sys.path.insert(0, str(BASE_DIR / "src"))

from url_features import extract_features


# ==========================================================
# HELPER: CONVERT URL FEATURES INTO DATAFRAME
# ==========================================================

def prepare_url_features(urls, model, saved_features=None):

    features_list = []

    for url in urls:

        extracted = extract_features(url)

        if isinstance(extracted, pd.DataFrame):
            extracted = extracted.iloc[0].to_dict()

        elif isinstance(extracted, pd.Series):
            extracted = extracted.to_dict()

        elif isinstance(extracted, dict):
            pass

        else:
            extracted = np.asarray(extracted).flatten().tolist()

            if hasattr(model, "feature_names_in_"):
                extracted = dict(
                    zip(model.feature_names_in_, extracted)
                )
            elif saved_features is not None:
                extracted = dict(
                    zip(saved_features, extracted)
                )
            else:
                raise ValueError(
                    "Cannot identify URL feature names."
                )

        features_list.append(extracted)

    X = pd.DataFrame(features_list)

    if hasattr(model, "feature_names_in_"):

        X = X.reindex(
            columns=model.feature_names_in_,
            fill_value=0
        )

    elif saved_features is not None:

        if isinstance(saved_features, dict):
            saved_features = list(saved_features.keys())

        X = X.reindex(
            columns=saved_features,
            fill_value=0
        )

    return X


# ==========================================================
# HELPER: GET ROC-AUC SCORE
# ==========================================================

def get_auc_score(model, X_test, y_test):

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(X_test)

        if probabilities.ndim == 2:
            scores = probabilities[:, 1]
        else:
            scores = probabilities

    elif hasattr(model, "decision_function"):

        scores = model.decision_function(X_test)

    else:
        return None

    return roc_auc_score(y_test, scores)


# ==========================================================
# EVALUATION FUNCTION
# ==========================================================

def evaluate_model(model_name, model, X, y):

    print("\n" + "=" * 65)
    print(f"{model_name.upper()} MODEL EVALUATION")
    print("=" * 65)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Predict using the saved trained model
    y_pred = model.predict(X_test)

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # ======================================================
    # PERFORMANCE METRICS
    # ======================================================

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )

    # False Negative Rate
    fnr = (
        fn / (fn + tp)
        if (fn + tp) > 0 else 0
    )

    # False Positive Rate
    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0 else 0
    )

    try:
        auc = get_auc_score(
            model,
            X_test,
            y_test
        )
    except Exception as error:
        print("ROC-AUC calculation failed:", error)
        auc = None

    # ======================================================
    # PERFORMANCE TABLE
    # ======================================================

    metrics_table = [

        ["Accuracy", f"{accuracy * 100:.2f}%"],

        ["Precision", f"{precision * 100:.2f}%"],

        ["Recall", f"{recall * 100:.2f}%"],

        ["Specificity", f"{specificity * 100:.2f}%"],

        ["False Negative Rate (FNR)", f"{fnr * 100:.2f}%"],

        ["False Positive Rate (FPR)", f"{fpr * 100:.2f}%"],

        ["F1-Score", f"{f1 * 100:.2f}%"],

        ["ROC-AUC", f"{auc:.4f}" if auc is not None else "N/A"]

    ]

    print("\nPERFORMANCE METRICS")

    print(
        tabulate(
            metrics_table,
            headers=["Metric", "Score"],
            tablefmt="grid"
        )
    )

    # ======================================================
    # CONFUSION MATRIX
    # ======================================================

    confusion_table = [

        ["True Negative (TN)", tn],

        ["False Positive (FP)", fp],

        ["False Negative (FN)", fn],

        ["True Positive (TP)", tp]

    ]

    print("\nCONFUSION MATRIX")

    print(
        tabulate(
            confusion_table,
            headers=["Category", "Count"],
            tablefmt="grid"
        )
    )

    print("\nCONFUSION MATRIX FORMAT")

    print(
        tabulate(
            [
                [tn, fp],
                [fn, tp]
            ],
            headers=["Predicted Legitimate", "Predicted Phishing"],
            showindex=["Actual Legitimate", "Actual Phishing"],
            tablefmt="grid"
        )
    )

    # ======================================================
    # CLASSIFICATION REPORT
    # ======================================================

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate", "Phishing"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    print("\nCLASSIFICATION REPORT")

    print(
        tabulate(
            report_df.round(4),
            headers="keys",
            tablefmt="grid",
            showindex=True
        )
    )

    # ======================================================
    # SAVE RESULTS
    # ======================================================

    result = {

        "Model": model_name,

        "Accuracy (%)": round(accuracy * 100, 2),

        "Precision (%)": round(precision * 100, 2),

        "Recall (%)": round(recall * 100, 2),

        "Specificity (%)": round(specificity * 100, 2),

        "False Negative Rate (%)": round(fnr * 100, 2),

        "False Positive Rate (%)": round(fpr * 100, 2),

        "F1-Score (%)": round(f1 * 100, 2),

        "ROC-AUC": round(auc, 4) if auc is not None else None,

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp)

    }

    return result


# ==========================================================
# MAIN FUNCTION
# ==========================================================

def main():

    results = []

    # ======================================================
    # LOAD URL MODEL
    # ======================================================

    print("\nLoading URL model...")

    try:

        url_model = joblib.load(URL_MODEL_PATH)

        url_saved_features = None

        if URL_FEATURES_PATH.exists():
            url_saved_features = joblib.load(URL_FEATURES_PATH)

        url_df = pd.read_csv(URL_DATASET)

        required_columns = ["url", "label"]

        for column in required_columns:

            if column not in url_df.columns:
                raise ValueError(
                    f"Missing URL dataset column: {column}"
                )

        url_df = url_df.dropna(
            subset=["url", "label"]
        )

        url_df["label"] = pd.to_numeric(
            url_df["label"],
            errors="coerce"
        )

        url_df = url_df.dropna(
            subset=["label"]
        )

        url_df["label"] = url_df["label"].astype(int)

        url_df = url_df[
            url_df["label"].isin([0, 1])
        ]

        url_df = url_df.drop_duplicates(
            subset=["url"]
        )

        X_url = prepare_url_features(
            url_df["url"].tolist(),
            url_model,
            url_saved_features
        )

        y_url = url_df["label"]

        url_result = evaluate_model(
            "URL Detection",
            url_model,
            X_url,
            y_url
        )

        results.append(url_result)

    except Exception as error:

        print("\nURL MODEL EVALUATION FAILED:")
        print(error)

    # ======================================================
    # LOAD EMAIL MODEL
    # ======================================================

    print("\nLoading Email model...")

    try:

        email_model = joblib.load(
            EMAIL_MODEL_PATH
        )

        email_vectorizer = joblib.load(
            EMAIL_VECTORIZER_PATH
        )

        email_df = pd.read_csv(
            EMAIL_DATASET
        )

        required_columns = [
            "email_text",
            "label"
        ]

        for column in required_columns:

            if column not in email_df.columns:
                raise ValueError(
                    f"Missing Email dataset column: {column}"
                )

        email_df = email_df.dropna(
            subset=["email_text", "label"]
        )

        email_df["label"] = pd.to_numeric(
            email_df["label"],
            errors="coerce"
        )

        email_df = email_df.dropna(
            subset=["label"]
        )

        email_df["label"] = email_df["label"].astype(int)

        email_df = email_df[
            email_df["label"].isin([0, 1])
        ]

        email_df = email_df.drop_duplicates(
            subset=["email_text"]
        )

        X_email = email_vectorizer.transform(
            email_df["email_text"].astype(str)
        )

        y_email = email_df["label"]

        email_result = evaluate_model(
            "Email Detection",
            email_model,
            X_email,
            y_email
        )

        results.append(email_result)

    except Exception as error:

        print("\nEMAIL MODEL EVALUATION FAILED:")
        print(error)

    # ======================================================
    # FINAL COMPARISON
    # ======================================================

    if results:

        results_df = pd.DataFrame(results)

        print("\n" + "=" * 75)
        print("FINAL MODEL COMPARISON")
        print("=" * 75)

        print(
            tabulate(
                results_df,
                headers="keys",
                tablefmt="grid",
                showindex=False
            )
        )

        results_df.to_csv(
            OUTPUT_CSV,
            index=False
        )

        print("\nEvaluation completed successfully!")

        print("\nResults saved at:")

        print(OUTPUT_CSV)

    else:

        print("\nNo model was successfully evaluated.")


# ==========================================================
# PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()