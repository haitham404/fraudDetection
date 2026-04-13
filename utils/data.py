import pandas as pd
import numpy as np

from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler


# Load Data
def load_data(config):

    train = pd.read_csv(config['dataset']['train']['path'])
    val = pd.read_csv(config['dataset']['val']['path'])

    target = config['dataset']['target']
    features = config['dataset']['train_feature']

    X_train = train[features]
    y_train = train[target]

    X_val = val[features]
    y_val = val[target]

    return X_train, y_train, X_val, y_val


# Load Test
def load_test(config):

    test = pd.read_csv(config['dataset']['test']['path'])

    target = config['dataset']['target']
    features = config['dataset']['train_feature']

    X_test = test[features]
    y_test = test[target]

    return X_test, y_test






# Scaling
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler

def scale_data(X_train, X_val, scaler_type="robust"):

    if scaler_type == "robust":
        scaler = RobustScaler()
    elif scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError("Invalid scaler type")

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    return X_train, X_val, scaler


# Balance Data (SMOTE / Over / Under)

def balance_data(
    X_train,
    y_train,
    method="smote",
    sampling_strategy="auto",
    random_state=42
):

    print("\nBefore Balancing:")
    print(f"Non-fraud: {len(y_train[y_train == 0])}")
    print(f"Fraud:     {len(y_train[y_train == 1])}")

    if method == "smote":
        sampler = SMOTE(
            sampling_strategy=sampling_strategy,
            random_state=random_state
        )

    elif method == "over":
        sampler = RandomOverSampler(
            sampling_strategy=sampling_strategy,
            random_state=random_state
        )

    elif method == "under":
        sampler = RandomUnderSampler(
            sampling_strategy=sampling_strategy,
            random_state=random_state
        )

    else:
        raise ValueError("method لازم تكون: smote / over / under")

    X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)

    print("\nAfter Balancing:")
    print(f"Non-fraud: {len(y_resampled[y_resampled == 0])}")
    print(f"Fraud:     {len(y_resampled[y_resampled == 1])}")

    return X_resampled, y_resampled