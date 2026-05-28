import pandas as pd
from sklearn.datasets import make_classification

def load_data(file_path=None):
    """
    Loads dataset from a CSV file if provided.
    Otherwise, generates a synthetic dataset for demonstration purposes.
    """
    if file_path:
        print(f"Loading data from {file_path}...")
        try:
            df = pd.read_csv(file_path)
            X = df.iloc[:, :-1].values
            y = df.iloc[:, -1].values
            return X, y
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            print("Falling back to synthetic data.")
    
    print("Generating synthetic phishing dataset...")
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=15, 
                               n_redundant=5, random_state=42, class_sep=0.8)
    return X, y
