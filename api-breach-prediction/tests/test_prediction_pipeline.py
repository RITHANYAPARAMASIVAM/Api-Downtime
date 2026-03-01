# tests/test_prediction_pipeline.py
import pandas as pd
import numpy as np
from src.prediction_pipeline import BreachPredictor
from src.utils import save_model

def test_prediction_pipeline(tmp_path):
    # Create dummy config
    cfg = {
        'categorical_features': ['client_ip'],
        'numeric_features': ['response_time', 'payload_size', 'header_count'],
        'final_features': ['response_time', 'payload_size', 'header_count'],
        'scaler_path': str(tmp_path / "scaler.pkl"),
        'model_path': str(tmp_path / "model.pkl"),
        'rolling_window': 3
    }

    # Mock scaler and model
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier

    scaler = StandardScaler()
    scaler.fit(np.random.rand(10, 3))
    save_model(scaler, cfg['scaler_path'])

    model = RandomForestClassifier()
    X_train = np.random.rand(10, 3)
    y_train = np.random.randint(0, 2, 10)
    model.fit(X_train, y_train)
    save_model(model, cfg['model_path'])

    # Create synthetic input data
    df = pd.DataFrame({
        'client_ip': ['192.168.0.1'] * 5,
        'response_time': np.random.rand(5),
        'payload_size': np.random.rand(5),
        'header_count': np.random.randint(1, 10, 5),
        'timestamp': pd.date_range('2024-01-01', periods=5, freq='min')
    })

    # Initialize predictor and predict
    predictor = BreachPredictor(cfg)
    preds, probs = predictor.predict(df)

    # Assertions
    assert len(preds) == len(df), "Predictions length mismatch"
    assert all((p in [0, 1]) for p in preds), "Predictions must be 0 or 1"
