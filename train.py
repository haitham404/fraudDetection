import os
import argparse
import datetime
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from utils.helper import load_config, save_model, save_model_comparison
from utils.data import load_data, scale_data, balance_data
from utils.eval import evaluate_model


def train_logistic_regression(X_train, y_train, config):

    params = config['trainer']['Logistic_Regression']['parameters']

    model = LogisticRegression(**params)
    model.fit(X_train, y_train)

    return model


def train_neural_network(X_train, y_train, config):

    params = config['trainer']['Neural_Network']['parameters']

    model = MLPClassifier(
        hidden_layer_sizes=eval(params['hidden_layer_sizes']),
        activation=params['activation'],
        solver=params['solver'],
        max_iter=params['max_iter']
    )

    model.fit(X_train, y_train)

    return model


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yml")
    parser.add_argument("--trainer", default="trainer_config.yml")
    args = parser.parse_args()

    config = load_config("config/" + args.config)
    trainer = load_config("config/" + args.trainer)

    np.random.seed(config['random_seed'])

    # Load data
    X_train, y_train, X_val, y_val = load_data(config)

    # Scale
    X_train, X_val, scaler = scale_data(
        X_train,
        X_val,
        config['preprocessing']['scaler_type']
    )
    # Balance
    if config['balancing']['do_balance']:
        X_train, y_train =   balance_data(X_train, y_train, method="smote" if config['balancing']['method'] == 'smote' else config['balancing']['method'], sampling_strategy=config['balancing']['sampling_strategy'], random_state=config['random_seed'])

    model_comparison = {}
    models = {}

    # Path
    now = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M")
    path = f"models/{now}"
    os.makedirs(path, exist_ok=True)

    # Logistic Regression
    if trainer['trainer']['Logistic_Regression']['train']:
        lr = train_logistic_regression(X_train, y_train, trainer)
        models['Logistic Regression'] = lr
        model_comparison = evaluate_model(lr, model_comparison, path, "Logistic Regression", X_val, y_val)

    # Neural Network
    if trainer['trainer']['Neural_Network']['train']:
        nn = train_neural_network(X_train, y_train, trainer)
        models['Neural Network'] = nn
        model_comparison = evaluate_model(nn, model_comparison, path, "Neural Network", X_val, y_val)

    # Save
    save_model(models, f"{path}/models.pkl")
    save_model_comparison(model_comparison, f"{path}/comparison.png")

    print("\nFinal Comparison:")
    print(model_comparison)