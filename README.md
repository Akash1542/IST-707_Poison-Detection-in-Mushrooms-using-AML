# MushroomAI — local ML engineering extension

This is a new deployment extension of the original IST 707 team research. It uses the UCI Mushroom categorical benchmark and does not deploy the original MobileNetV2 image experiment. It is not a mushroom identification or food safety application. Do not use it to decide whether a real mushroom is safe to eat.

## Windows setup (PowerShell)
From the cloned repository root, extract the supplied ZIP so that `deployment/` is a new sibling of `finalAML.ipynb` and `report.md`. Run the commands from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
cd deployment
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.download_data
python -m src.train
python -m pytest -q
```

If downloading fails, manually download https://archive.ics.uci.edu/static/public/73/mushroom.zip and extract `agaricus-lepiota.data` into `deployment/data/`. Do not rename a ZIP as a data file. Dataset citation: UCI Mushroom, DOI https://doi.org/10.24432/C5959T.

Open two terminals, both in the `deployment` directory with the repository virtual environment activated (`..\.venv\Scripts\Activate.ps1` if necessary).

Terminal 1:
```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Terminal 2:
```powershell
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

- UI: http://127.0.0.1:8501
- API docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

Test the REST endpoint in a third PowerShell terminal:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body '{"sample_id":1}'
```

## Docker (optional)
After training, stop both native servers (Ctrl+C in each terminal), start Docker Desktop, and run from `deployment/`:
```powershell
docker compose up --build
```
Use the same URLs above. `docker compose down` stops the services (run in a separate terminal). First build requires internet access. The containers load the locally trained bundle from a read-only bind mount; no retraining occurs on startup. Train with the pinned scikit-learn version to keep the artifact compatible with Docker. Only load your own trusted joblib artifacts.

## Engineering decisions
- Fixed 80/20 stratified split; exact duplicate rows removed prior to splitting; conflicting duplicate labels rejected.
- All 22 categorical fields are one-hot encoded inside the pipeline; `?` is retained as an explicit category. Encoding is fitted within each training fold.
- Logistic regression, linear SVM and SGD classifier are compared via five-fold CV on the training partition; highest mean F1 wins, with mean recall as a tie-breaker.
- Held-out test metrics use poisonous as the positive class. Confusion matrix row = actual, column = predicted. Permutation importance measures F1 decrease when a feature is shuffled, not causality.
- One persisted bundle contains the selected model pipeline, held-out examples and metrics. API validates the sample ID and computes inference live using model inputs from a held-out example. Arbitrary real-world mushroom inputs are deliberately out of scope.
- Random record splits cannot establish species-level generalization. No production deployment, cloud monitoring or calibrated confidence is claimed.
- Original notebook and report remain intact. Explain which parts were team research and which parts you have personally implemented, understood, and verified in the deployment extension.

## Reproducibility
Dataset and model artifacts are ignored by Git and generated locally. Run `python -m src.download_data` and `python -m src.train` on a new clone before starting the application. The metrics displayed come from the new run, not historical notebook values.
