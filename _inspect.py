import pandas as pd, json, sys
from pathlib import Path
root = Path(__file__).resolve().parent
Xtr = pd.read_csv(root/'data/processed/X_train.csv')
Xte = pd.read_csv(root/'data/processed/X_test.csv')
ytr = pd.read_csv(root/'data/processed/y_train.csv').squeeze()
yte = pd.read_csv(root/'data/processed/y_test.csv').squeeze()
print('X_train:', Xtr.shape, '| y_train strokes:', int(ytr.sum()))
print('X_test:', Xte.shape, '| y_test strokes:', int(yte.sum()))
print('Features:', list(Xtr.columns))
# check packages
for pkg in ['catboost','sklearn','xgboost','optuna','imblearn','shap','lime']:
    try:
        m = __import__(pkg)
        print(f'  {pkg}: {getattr(m,"__version__","?")}')
    except ImportError:
        print(f'  {pkg}: MISSING')
