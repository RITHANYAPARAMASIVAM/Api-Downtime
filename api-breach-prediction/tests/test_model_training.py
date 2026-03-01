# tests/test_model_training.py
import pandas as pd
import numpy as np
from src.model_training import train_model

def test_train_model():
    # Create small synthetic dataset
    np.random.seed(42)
    X = pd.DataFrame({
        'response_time': np.random.rand(20),
        'payload_size': np.random.rand(20),
        'header_count': np.random.randint(1, 10, 20)
    })
    y = np.random.randint(0, 2, 20)

    # Mock config
    cfg = {
        'model_type': 'rf',
        'n_estimators': [10],
        'max_depth': [5],
        'cv': 2,
        'scoring': 'f1',
        'model_path': 'models/test_model.pkl',
        'seed': 42
    }

    model, best_params, best_score = train_model(X, y, cfg)

    # Assertions
    assert model is not None, "Model training failed to return a model"
    assert isinstance(best_params, dict), "Best params should be a dictionary"
    assert best_score >= 0.0, "Model score should be valid"
