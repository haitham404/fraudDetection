from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_curve
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


def get_best_threshold(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = (2 * precision * recall) / (precision + recall + 1e-8)
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx]


def evaluate_model(model, model_comparison, path, name, X_val, y_val):

    y_prob = model.predict_proba(X_val)[:, 1]
    plot_precision_recall(y_val, y_prob, path, name)
    plot_roc_curve(y_val, y_prob, path, name)

    
    best_threshold = get_best_threshold(y_val, y_prob)

    y_pred = (y_prob >= best_threshold).astype(int)

    print(f"\n{name}")
    print(f"Best Threshold: {best_threshold:.4f}")
    print(classification_report(y_val, y_pred))

    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title(name)
    plt.savefig(f"{path}/{name}_cm.png")
    plt.close()

    # Save metrics
    model_comparison[name] = {
        "F1": f1_score(y_val, y_pred),
        "Threshold": best_threshold
    }

    return model_comparison


def plot_precision_recall(y_true, y_prob, path, name):

    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{name} PR Curve")
    plt.savefig(f"{path}/{name}_pr_curve.png")
    plt.close()




from sklearn.metrics import roc_curve, auc

def plot_roc_curve(y_true, y_prob, path, name):

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{name} ROC Curve")
    plt.legend()
    plt.savefig(f"{path}/{name}_roc_curve.png")
    plt.close()




