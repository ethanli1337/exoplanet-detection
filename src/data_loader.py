import pandas as pd


def load_data(path):
    data = pd.read_csv(path)
    X = data.drop("LABEL", axis=1).to_numpy()
    y = data['LABEL'].to_numpy()

    return X, y