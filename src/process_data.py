import pandas as pd
import numpy as np
from src.features import add_date_features, create_dummies

def transform_and_predict(filePath, model, train_columns):
    original = pd.read_csv(filePath, index_col=0)
    work = original.copy()

    # preprocessing on the copy, same steps as in training
    work = add_date_features(work)
    work = create_dummies(work, 'state_holiday')
    work['store_ID'] = work['store_ID'].astype('category')

    # rows to predict
    mask = original['open'] == 1                 

    X_new = work.loc[mask, train_columns]

    preds = model.predict(X_new) 
    preds = np.clip(preds, 0, None).round().astype(int)

    # closed days: no sales
    original['Sales'] = 0                        
    original.loc[mask, 'Sales'] = preds

    original.to_csv('../data/processed/group2.csv', index=False)

    return original