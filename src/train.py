import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.inspection import permutation_importance
from src.config import DATA_FILE, ARTIFACT_DIR, FEATURES

SEED = 42


def load_data(path):
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    if raw.shape[1] != len(FEATURES) + 1:
        raise ValueError('Expected 23 columns: label plus 22 features.')
    raw.columns = ['label', *FEATURES]
    if not set(raw['label']) == {'e', 'p'}:
        raise ValueError('Expected both e and p target labels.')
    if raw[FEATURES].eq('').any().any():
        raise ValueError('Unexpected blank value in dataset.')
    # The UCI question-mark code is retained as its own category.
    clean = raw.drop_duplicates().reset_index(drop=True)
    if clean.duplicated(subset=FEATURES).any():
        raise ValueError('Identical features with conflicting labels.')
    return clean, len(raw)


def make_pipeline(model):
    return Pipeline([
        ('encoding', ColumnTransformer([
            ('categorical', OneHotEncoder(handle_unknown='ignore'), FEATURES)
        ])),
        ('model', model),
    ])


def train(data_path=DATA_FILE, output_dir=ARTIFACT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df, raw_count = load_data(data_path)
    X = df[FEATURES]
    y = df['label'].map({'e': 0, 'p': 1})
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    candidates = {
        'Logistic Regression': LogisticRegression(max_iter=2000, random_state=SEED),
        'Linear SVM': SVC(kernel='linear', C=1.0, random_state=SEED),
        'SGD Classifier': SGDClassifier(loss='log_loss', max_iter=2000, random_state=SEED),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = []
    for name, model in candidates.items():
        scores = cross_validate(make_pipeline(model), X_train, y_train, cv=cv,
                                scoring={'f1': 'f1', 'recall': 'recall'},
                                error_score='raise')
        results.append({'model': name, 'cv_f1': float(scores['test_f1'].mean()),
                        'cv_recall': float(scores['test_recall'].mean())})
    # Selection uses training-fold results only, not test performance.
    results.sort(key=lambda r: (r['cv_f1'], r['cv_recall']), reverse=True)
    best = results[0]['model']
    pipeline = make_pipeline(candidates[best])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1]).tolist()
    # Interpretability: importance of original categorical fields on held-out data.
    imp = permutation_importance(pipeline, X_test, y_test, scoring='f1',
                                 n_repeats=3, random_state=SEED)
    importance = sorted([{'feature': f, 'importance': float(v)}
                         for f, v in zip(FEATURES, imp.importances_mean)],
                        key=lambda r: r['importance'], reverse=True)
    samples = []
    for label in [0, 1]:
        rows = X_test.loc[y_test[y_test == label].index].head(10)
        for _, row in rows.iterrows():
            samples.append({'sample_id': len(samples) + 1,
                            'features': row.to_dict(), 'actual_class': int(label)})
    metrics = {
        'selected_model': best, 'training_rows': len(X_train),
        'test_rows': len(X_test), 'raw_rows': raw_count,
        'duplicate_rows_removed': raw_count - len(df), 'seed': SEED,
        'accuracy': float(accuracy_score(y_test, pred)),
        'precision': float(precision_score(y_test, pred, zero_division=0)),
        'recall': float(recall_score(y_test, pred, zero_division=0)),
        'f1': float(f1_score(y_test, pred, zero_division=0)),
        'confusion_matrix': cm, 'false_negatives': cm[1][0],
        'cv_results': results, 'feature_importance': importance,
        'trained_at': datetime.now(timezone.utc).isoformat(),
        'sklearn_version': sklearn.__version__,
    }
    # One bundle keeps the model, metrics and sample IDs consistent.
    joblib.dump({'pipeline': pipeline, 'metrics': metrics, 'samples': samples},
                output_dir / 'bundle.joblib')
    (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in metrics.items() if k != 'feature_importance'}, indent=2))
    return metrics


if __name__ == '__main__':
    train()
