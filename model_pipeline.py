"""Pipeline de classification Adult Income, adapté du notebook de l'atelier 1."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
COLUMNS = [
    'age','workclass','fnlwgt','education','education_num','marital_status',
    'occupation','relationship','race','sex','capital_gain','capital_loss',
    'hours_per_week','native_country','income'
]
NUMERIC_FEATURES = [
    'age', 'education_num', 'hours_per_week', 'capital_gain_log',
    'capital_loss_log', 'capital_net'
]
CATEGORICAL_FEATURES = [
    'workclass_grouped', 'marital_status', 'occupation', 'relationship',
    'race', 'sex', 'native_region'
]


def locate(filename):
    """Utilise le fichier local s'il existe, sinon l'URL UCI."""
    return filename if Path(filename).exists() else BASE_URL + filename


def regroup_workclass(value):
    if value == 'Private':
        return 'Private'
    if value in ('Federal-gov', 'State-gov', 'Local-gov'):
        return 'Government'
    if value in ('Self-emp-inc', 'Self-emp-not-inc'):
        return 'Self-employed'
    return 'Other/Unemployed'


def add_features(df):
    """Reprend le feature engineering de la cellule 57."""
    df['capital_net'] = df['capital_gain'] - df['capital_loss']
    df['has_capital_gain'] = (df['capital_gain'] > 0).astype(int)
    df['has_capital_loss'] = (df['capital_loss'] > 0).astype(int)
    df['age_group'] = pd.cut(
        df['age'], bins=[0, 25, 40, 60, 100],
        labels=['<=25 (jeune actif)', '26-40', '41-60', '60+ (senior)']
    )
    df['hours_category'] = pd.cut(
        df['hours_per_week'], bins=[0, 34, 40, 168],
        labels=['Temps partiel (<35h)', 'Temps plein (35-40h)', 'Heures sup. (>40h)']
    )
    df['is_married'] = df['marital_status'].isin(
        ['Married-civ-spouse', 'Married-AF-spouse']
    ).astype(int)
    return df


def prepare_data():
    """Charge UCI, nettoie les deux jeux et renvoie X/y train/test."""
    train = pd.read_csv(locate('adult.data'), header=None, names=COLUMNS,
                        na_values=['?'], skipinitialspace=True)
    test = pd.read_csv(locate('adult.test'), header=None, names=COLUMNS,
                       na_values=['?'], skipinitialspace=True, skiprows=1)
    test['income'] = test['income'].str.strip().str.rstrip('.')
    train = train.drop_duplicates().copy()  # Pas de suppression sur test

    for df in (train, test):
        for column in ['workclass', 'occupation', 'native_country']:
            df[column] = df[column].fillna('Unknown')
        df['native_region'] = np.where(
            df['native_country'] == 'United-States', 'United-States', 'Other'
        )
        df['workclass_grouped'] = df['workclass'].apply(regroup_workclass)
        df.drop(columns=['education', 'native_country', 'workclass'], inplace=True)
        add_features(df)
        df['capital_gain_log'] = np.log1p(df['capital_gain'])
        df['capital_loss_log'] = np.log1p(df['capital_loss'])
        df['income_binary'] = (df['income'] == '>50K').astype(int)

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return (train[features], test[features],
            train['income_binary'], test['income_binary'])


def train_model(X_train, y_train):
    """Entraîne la Random Forest et le prétraitement ensemble."""
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), NUMERIC_FEATURES),
        ('cat', OneHotEncoder(drop='if_binary', handle_unknown='ignore'),
         CATEGORICAL_FEATURES)
    ])
    model = Pipeline([
        ('prep', preprocessor),
        ('clf', RandomForestClassifier(
            n_estimators=300, max_depth=14, class_weight='balanced',
            random_state=42, n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Calcule les scores sur le jeu de test jamais utilisé pour l'entraînement."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        'accuracy': accuracy_score(y_test, predictions),
        'f1': f1_score(y_test, predictions),
        'auc_roc': roc_auc_score(y_test, probabilities)
    }
    print(classification_report(y_test, predictions, target_names=['<=50K', '>50K']))
    for key, value in metrics.items():
        print(f'{key}: {value:.3f}')
    return metrics


def save_model(model, path='adult_income_model.joblib'):
    """Enregistre le pipeline complet (prétraitement + modèle)."""
    joblib.dump(model, path)
    print(f'Modèle sauvegardé : {path}')


def load_model(path='adult_income_model.joblib'):
    """Recharge un pipeline déjà entraîné depuis un fichier de confiance."""
    return joblib.load(path)
