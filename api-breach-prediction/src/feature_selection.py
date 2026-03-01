import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif

def correlation_filter(df: pd.DataFrame, threshold: float = 0.9):
    corr = df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    return [c for c in df.columns if c not in to_drop]

def select_via_tree(df_X: pd.DataFrame, y: pd.Series, k: int = 10):
    model = RandomForestClassifier(n_estimators=100)
    model.fit(df_X, y)
    importances = pd.Series(model.feature_importances_, index=df_X.columns)
    top_k = importances.nlargest(k).index.tolist()
    return top_k, importances

def select_kbest(df_X: pd.DataFrame, y: pd.Series, k: int = 10):
    selector = SelectKBest(score_func=f_classif, k=k)
    X_new = selector.fit_transform(df_X, y)
    selected_cols = df_X.columns[selector.get_support()].tolist()
    return selected_cols
