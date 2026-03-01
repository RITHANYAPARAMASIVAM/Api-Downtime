import pandas as pd
from src.data_preprocessing import clean_data, encode_categorical, scale_features

def test_clean_data():
    df = pd.DataFrame({
        'response_time': [1.0, None, 3.0, None],
        'user_agent': ['ua1', None, 'ua2', None]
    })
    df2 = clean_data(df)
    assert df2['response_time'].isnull().sum() == 0
    assert 'unknown' in df2['user_agent'].values

def test_encode_and_scale():
    df = pd.DataFrame({
        'cat': ['a', 'b', 'a', 'c'],
        'num': [1.0, 2.0, 3.0, 4.0]
    })
    df_enc = encode_categorical(df.copy(), ['cat'])
    df_enc2, scaler = scale_features(df_enc.copy(), ['num'])
    # after scaling, mean ~0
    assert abs(df_enc2['num'].mean()) < 1e-6
