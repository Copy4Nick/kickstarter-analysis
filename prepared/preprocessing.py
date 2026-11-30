# Преобразования из разделов 7.2–7.4 второй работы.
# Это шаблон: параметры обучаются внутри Pipeline на каждом фолде.
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer, OneHotEncoder

log_cols = ['usd_goal_real']
numeric_cols = ['duration_days', 'name_len', 'name_words', 'launch_year']
category_cols = ['main_category', 'category', 'country', 'currency']
pass_cols = ['name_missing', 'month_sin', 'month_cos', 'weekday_sin', 'weekday_cos']

log_pipeline = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
    ('scale', StandardScaler())])
numeric_pipeline = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale', StandardScaler())])
category_pipeline = Pipeline([
    ('impute', SimpleImputer(strategy='constant', fill_value='Unknown')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=True))])

preprocessor = ColumnTransformer([
    ('goal', log_pipeline, log_cols),
    ('numeric', numeric_pipeline, numeric_cols),
    ('category', category_pipeline, category_cols),
    ('bounded', 'passthrough', pass_cols),
], remainder='drop', sparse_threshold=1.0)
