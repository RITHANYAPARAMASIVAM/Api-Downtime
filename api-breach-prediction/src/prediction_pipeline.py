import pandas as pd
from .utils import load_model
from .data_preprocessing import clean_data, encode_categorical, scale_features
from .feature_engineering import add_time_features, rolling_stats

class BreachPredictor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.scaler = load_model(cfg['scaler_path'])
        self.model = load_model(cfg['model_path'])
        # load encoders etc.
        self.encoders = {col: load_model(f"{col}_encoder.pkl")
                         for col in cfg['categorical_features']}

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        df = clean_data(df)
        for col, enc in self.encoders.items():
            df[col] = enc.transform(df[col].astype(str))
        # scale numeric
        df[self.cfg['numeric_features']] = self.scaler.transform(df[self.cfg['numeric_features']])
        return df

    def feature_engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_time_features(df)
        df = rolling_stats(df, 'client_ip', 'response_time',
                            window=self.cfg.get('rolling_window', 5))
        return df

    def predict(self, df: pd.DataFrame):
        df_proc = self.preprocess(df)
        df_feat = self.feature_engineer(df_proc)
        X = df_feat[self.cfg['final_features']]
        preds_proba = self.model.predict_proba(X)[:, 1]
        preds = self.model.predict(X)
        return preds, preds_proba
