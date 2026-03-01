import os
import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils import load_config, ensure_dir, set_seed
from src.data_preprocessing import preprocess_pipeline
from src.feature_engineering import feature_pipeline
from src.feature_selection import select_via_tree
from src.model_training import train_model
from src.model_evaluation import evaluate_model

def main():
    # Load configuration
    cfg = load_config('configs/config.yaml')

    # Set random seed for reproducibility
    set_seed(cfg.get('seed', 42))

    # Ensure model directory exists
    ensure_dir(os.path.dirname(cfg.get('model_path')))

    # Load and preprocess raw data
    df = preprocess_pipeline('data/raw/api_logs_train.csv', cfg)
    df = feature_pipeline(df, cfg)

    # Prepare features and label
    feature_cols = cfg['numeric_features'] + cfg['categorical_features'] + ['hour', 'dayofweek', 'rolling_mean', 'rolling_std']
    label_col = cfg['label_column']
    X = df[feature_cols]
    y = df[label_col]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.get('test_size', 0.2),
        random_state=cfg.get('seed', 42)
    )

    # Feature selection
    top_feats, importances = select_via_tree(X_train, y_train, k=cfg.get('top_k', 10))
    cfg['final_features'] = top_feats
    print("Top features:", top_feats)

    # Model training
    model, best_params, best_score = train_model(X_train[top_feats], y_train, cfg)
    print("Best params:", best_params, "Best CV score:", best_score)

    # Evaluation
    preds, preds_proba = evaluate_model(model, X_test[top_feats], y_test)
    # Optionally, save evaluation report or plots here

if __name__ == '__main__':
    main()
