from sklearn.ensemble import RandomForestClassifier

def get_model():
    """Returns an instance of the chosen classification model."""
    return RandomForestClassifier(n_estimators=100, random_state=42)
