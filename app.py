import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, roc_curve
)

st.set_page_config(page_title="Breast Cancer Binary Classification", page_icon="🧬", layout="wide")

@st.cache_resource
def train_model():
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000)
    )
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    return data, df, X, y, X_test, y_test, model, probabilities

data, df, X, y, X_test, y_test, model, probabilities = train_model()

st.title("Breast Cancer Binary Classification")
st.caption("Machine Learning project | Logistic Regression | Scikit-learn Breast Cancer Wisconsin dataset")
st.warning(
    "Educational demonstration only. This model is not a medical device and must not be used "
    "for diagnosis, screening, or treatment decisions."
)

st.header("1. Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Total records", f"{df.shape[0]:,}")
c2.metric("Input features", f"{X.shape[1]}")
c3.metric("Missing values", f"{int(df.isna().sum().sum())}")

class_counts = y.map({0: "Malignant", 1: "Benign"}).value_counts()
st.subheader("Class distribution")
fig, ax = plt.subplots()
ax.bar(class_counts.index, class_counts.values)
ax.set_ylabel("Number of records")
ax.set_title("Breast Cancer Dataset Class Distribution")
st.pyplot(fig)
plt.close(fig)

with st.expander("Preview dataset"):
    st.dataframe(df.head(10), use_container_width=True)

st.header("2. Logistic Regression model")
st.write(
    "The data is split into 80% training and 20% testing records using stratification. "
    "A StandardScaler and LogisticRegression model are combined in a pipeline."
)
st.code("train_test_split(test_size=0.2, random_state=42, stratify=y)\\n"
        "make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))")

threshold = st.slider("Classification threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
predictions = (probabilities >= threshold).astype(int)

st.header("3. Model evaluation")
tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
metrics = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision (Benign)": precision_score(y_test, predictions, zero_division=0),
    "Recall (Benign)": recall_score(y_test, predictions, zero_division=0),
    "F1 score (Benign)": f1_score(y_test, predictions, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, probabilities),
    "Specificity (Malignant)": tn / (tn + fp) if (tn + fp) else 0.0,
}
cols = st.columns(3)
for i, (name, value) in enumerate(metrics.items()):
    cols[i % 3].metric(name, f"{value:.3f}")

left, right = st.columns(2)
with left:
    st.subheader("Confusion matrix")
    fig, ax = plt.subplots()
    matrix = np.array([[tn, fp], [fn, tp]])
    ax.imshow(matrix)
    ax.set_xticks([0, 1], ["Malignant", "Benign"])
    ax.set_yticks([0, 1], ["Malignant", "Benign"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Confusion Matrix")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center")
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"TN={tn} | FP={fp} | FN={fn} | TP={tp}")

with right:
    st.subheader("ROC curve")
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    auc_value = roc_auc_score(y_test, probabilities)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"Logistic Regression (AUC={auc_value:.3f})")
    ax.plot([0, 1], [0, 1], "--", label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

st.header("4. Threshold comparison")
rows = []
for t in [0.30, 0.50, 0.70]:
    p = (probabilities >= t).astype(int)
    rows.append({
        "Threshold": t,
        "Accuracy": accuracy_score(y_test, p),
        "Precision (Benign)": precision_score(y_test, p, zero_division=0),
        "Recall (Benign)": recall_score(y_test, p, zero_division=0),
        "F1 score (Benign)": f1_score(y_test, p, zero_division=0),
    })
st.dataframe(pd.DataFrame(rows).set_index("Threshold").style.format("{:.3f}"), use_container_width=True)

st.header("5. Demonstration prediction")
st.write("Choose a record from the held-out test set to see the model output for that dataset record.")
sample_number = st.number_input(
    "Test record number (0 to 113)", min_value=0, max_value=len(X_test)-1, value=0, step=1
)
sample = X_test.iloc[[int(sample_number)]]
sample_probability = model.predict_proba(sample)[0, 1]
sample_class = int(sample_probability >= threshold)
class_name = "Benign" if sample_class == 1 else "Malignant"
st.metric("Model predicted class", class_name)
st.write(f"Predicted probability of the Benign class: **{sample_probability:.2%}**")
actual_class = int(y_test.iloc[int(sample_number)])
st.write(f"Dataset's actual label for this record: **{data.target_names[actual_class].title()}**")
st.caption("This is a demonstration using an existing dataset record, not a prediction for a real person.")

with st.expander("Classification report"):
    st.text(classification_report(
        y_test, predictions, target_names=["Malignant", "Benign"], zero_division=0
    ))

st.header("6. Project information")
st.write("Algorithm: Logistic Regression | Dataset: Scikit-learn Breast Cancer Dataset | Task: Binary classification")
st.write("Target encoding in this dataset: 0 = Malignant, 1 = Benign.")
st.caption("Developed for academic learning and project deployment.")
