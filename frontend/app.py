import os
import pandas as pd
import requests
import streamlit as st

API = os.environ.get('API_URL', 'http://127.0.0.1:8000').rstrip('/')
st.set_page_config(page_title='MushroomAI', page_icon='🍄', layout='wide')
st.title('MushroomAI | ML Research Demo')
st.caption('UCI Mushroom benchmark · Reproducible training · Local REST inference')
st.warning('Educational benchmark only. Never use this application to determine whether a real mushroom is safe to eat.')


def call(method, path, **kwargs):
    response = requests.request(method, API + path, timeout=10, **kwargs)
    response.raise_for_status()
    return response.json()


try:
    health = call('GET', '/health')
    metrics = call('GET', '/metrics')
    samples = call('GET', '/samples')
except requests.RequestException as exc:
    st.error(f'Backend unavailable. Start FastAPI and refresh. Details: {exc}')
    st.stop()

st.sidebar.success('API connected')
st.sidebar.write('Selected model:', health['model'])
st.sidebar.write('Training rows:', metrics['training_rows'])
st.sidebar.write('Test rows:', metrics['test_rows'])
predict_tab, evaluation_tab, about_tab = st.tabs(['Live inference', 'Model evaluation', 'About'])
with predict_tab:
    st.subheader('Run inference on a held-out dataset sample')
    selected = st.selectbox('Sample ID', [s['sample_id'] for s in samples])
    sample = next(s for s in samples if s['sample_id'] == selected)
    st.dataframe(pd.DataFrame(list(sample['features'].items()), columns=['Feature', 'UCI code']),
                 hide_index=True, use_container_width=True)
    if st.button('Run prediction', type='primary'):
        try:
            result = call('POST', '/predict', json={'sample_id': selected})
            left, right = st.columns(2)
            left.metric('Predicted class', result['predicted_class'])
            right.metric('Actual benchmark label', result['actual_class'])
            st.write('Inference latency:', f"{result['inference_ms']:.3f} ms")
            st.write('Matches dataset label:', result['correct'])
            with st.expander('Raw API response'):
                st.json(result)
        except requests.RequestException as exc:
            st.error(f'Prediction failed: {exc}')
with evaluation_tab:
    st.subheader('Held-out evaluation')
    for col, key in zip(st.columns(4), ['accuracy', 'precision', 'recall', 'f1']):
        col.metric(key.upper(), f"{metrics[key]:.2%}")
    st.write('Positive class: poisonous; false negatives:', metrics['false_negatives'])
    st.dataframe(pd.DataFrame(metrics['confusion_matrix'],
                 index=['Actual edible', 'Actual poisonous'],
                 columns=['Predicted edible', 'Predicted poisonous']), use_container_width=True)
    st.subheader('5-fold cross-validation (training set only)')
    st.dataframe(pd.DataFrame(metrics['cv_results']), hide_index=True, use_container_width=True)
    st.subheader('Top 10 permutation importances (held-out F1 decrease)')
    st.bar_chart(pd.DataFrame(metrics['feature_importance'][:10]).set_index('feature'))
with about_tab:
    st.markdown('Original research: IST 707 Applied Machine Learning. This extension deploys a tabular classification pipeline as a REST service and dashboard.')
    st.markdown('Dataset: [UCI Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom), DOI: 10.24432/C5959T.')
    st.write('The records cover hypothetical samples from a limited set of species; random splits do not validate generalization to unseen species.')
    st.write('The original image experiment is not part of this deployment.')
    st.write('Model trained:', metrics['trained_at'])
