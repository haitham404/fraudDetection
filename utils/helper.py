import os
import yaml
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)


def save_model(models, path):
    joblib.dump(models, path)
    print(f"Model saved at: {path}")


def save_model_comparison(model_comparison, path):
    df = pd.DataFrame(model_comparison).T

    plt.figure(figsize=(12, 8))
    sns.heatmap(df, annot=True, fmt=".2f")
    plt.title("Model Comparison")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()