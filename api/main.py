from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from src.config import ARTIFACT_DIR, FEATURES, WARNING

LABELS = {0: 'Edible (dataset label)', 1: 'Poisonous (dataset label)'}


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    sample_id: int = Field(ge=1)


def create_app(artifact_dir=ARTIFACT_DIR):
    @asynccontextmanager
    async def lifespan(app):
        path = Path(artifact_dir) / 'bundle.joblib'
        if not path.is_file():
            raise RuntimeError('Model missing. Run python -m src.train first.')
        # Only load artifacts generated locally by the training script.
        app.state.bundle = joblib.load(path)
        yield

    app = FastAPI(title='MushroomAI Research API', version='1.0.0', lifespan=lifespan)

    @app.get('/health')
    def health():
        return {'status': 'ok', 'model': app.state.bundle['metrics']['selected_model']}

    @app.get('/metrics')
    def metrics():
        return app.state.bundle['metrics']

    @app.get('/samples')
    def samples():
        return [{'sample_id': row['sample_id'], 'features': row['features']}
                for row in app.state.bundle['samples']]

    @app.post('/predict')
    def predict(request: PredictionRequest):
        bundle = app.state.bundle
        sample = next((s for s in bundle['samples'] if s['sample_id'] == request.sample_id), None)
        if sample is None:
            raise HTTPException(status_code=404, detail='Unknown held-out sample ID')
        frame = pd.DataFrame([sample['features']], columns=FEATURES)
        start = perf_counter()
        predicted = int(bundle['pipeline'].predict(frame)[0])
        elapsed = (perf_counter() - start) * 1000
        return {'sample_id': request.sample_id, 'predicted_class': LABELS[predicted],
                'actual_class': LABELS[sample['actual_class']],
                'correct': predicted == sample['actual_class'],
                'model': bundle['metrics']['selected_model'],
                'inference_ms': round(elapsed, 3), 'warning': WARNING}

    return app


app = create_app()
