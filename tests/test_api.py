import os
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from api.main import create_app
from src.config import ARTIFACT_DIR, FEATURES


@pytest.fixture(scope='module')
def client():
    path = Path(os.environ.get('ARTIFACT_DIR', ARTIFACT_DIR))
    assert (path / 'bundle.joblib').is_file(), 'Run python -m src.train first.'
    with TestClient(create_app(path)) as c:
        yield c


def test_health(client):
    assert client.get('/health').json()['status'] == 'ok'


def test_samples(client):
    samples = client.get('/samples').json()
    assert samples and set(samples[0]['features']) == set(FEATURES)
    assert 'actual_class' not in samples[0]


def test_prediction(client):
    response = client.post('/predict', json={'sample_id': 1})
    assert response.status_code == 200
    result = response.json()
    assert result['predicted_class'] in {'Edible (dataset label)', 'Poisonous (dataset label)'}
    assert result['inference_ms'] >= 0 and 'warning' in result


@pytest.mark.parametrize('body', [{'sample_id': 0}, {}, {'sample_id': '1'}, {'sample_id': 1, 'extra': 2}])
def test_invalid_input(client, body):
    assert client.post('/predict', json=body).status_code == 422


def test_unknown_sample(client):
    assert client.post('/predict', json={'sample_id': 999999}).status_code == 404


def test_metrics(client):
    metrics = client.get('/metrics').json()
    assert 0 <= metrics['f1'] <= 1
    assert sum(map(sum, metrics['confusion_matrix'])) == metrics['test_rows']
    assert metrics['false_negatives'] == metrics['confusion_matrix'][1][0]
