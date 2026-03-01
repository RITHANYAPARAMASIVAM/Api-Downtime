import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from .utils import save_model

def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Drop duplicates
    df = df.drop_duplicates()
    # Fill missing response_time with median
    if 'response_time' in df.columns:
        df['response_time'] = df['response_time'].fillna(df['response_time'].median())
    # Fill missing user_agent with 'unknown'
    if 'user_agent' in df.columns:
        df['user_agent'] = df['user_agent'].fillna('unknown')
    return df

def encode_categorical(df: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        save_model(le, f'../data/processed/{col}_encoder.pkl')
    return df

def scale_features(df: pd.DataFrame, numeric_cols: list):
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    save_model(scaler, '../data/processed/scaler.pkl')
    return df, scaler  # returns a tuple (DataFrame, Scaler)

def preprocess_pipeline(raw_path: str, cfg: dict):
    df = load_raw(raw_path)
    df = clean_data(df)
    df = encode_categorical(df, cfg['categorical_features'])
    df, scaler = scale_features(df, cfg['numeric_features'])
    # Optionally drop unused columns here
    return df  # If you want, you can also return scaler as needed
