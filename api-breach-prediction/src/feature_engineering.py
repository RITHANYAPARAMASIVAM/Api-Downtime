import pandas as pd

def add_time_features(df: pd.DataFrame):
    # assuming 'timestamp' column
    df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
    df['dayofweek'] = pd.to_datetime(df['timestamp']).dt.dayofweek
    return df

def rolling_stats(df: pd.DataFrame, group_col: str, target_col: str, window: int = 5):
    # compute rolling mean, std over last `window` requests per group
    df = df.sort_values('timestamp')
    df['rolling_mean'] = df.groupby(group_col)[target_col].rolling(window).mean().reset_index(0, drop=True)
    df['rolling_std'] = df.groupby(group_col)[target_col].rolling(window).std().reset_index(0, drop=True)
    df = df.fillna(0)  # fill initial NaNs
    return df

def feature_pipeline(df: pd.DataFrame, cfg: dict):
    df = add_time_features(df)
    # Example: compute rolling on response_time per client_ip
    df = rolling_stats(df, 'client_ip', 'response_time', window=cfg.get('rolling_window', 5))
    # Possibly interactions, ratio features, etc.
    return df
