from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from .utils import save_model

def train_model(X, y, cfg):
    model_type = cfg.get('model_type', 'rf')
    if model_type == 'rf':
        base = RandomForestClassifier(random_state=cfg.get('seed', 42))
        param_grid = {
            'n_estimators': cfg.get('n_estimators', [100, 200]),
            'max_depth': cfg.get('max_depth', [None, 10, 20])
        }
    else:
        raise ValueError("Unsupported model")

    grid = GridSearchCV(base, param_grid, cv=cfg.get('cv', 5), scoring=cfg.get('scoring', 'f1'))
    grid.fit(X, y)
    best = grid.best_estimator_
    save_model(best, cfg.get('model_path', '../models/breach_model.pkl'))
    return best, grid.best_params_, grid.best_score_
