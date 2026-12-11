import os, json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from predict_attention import DeepCLGAttention

st.set_page_config(page_title='DeepCLG | Network Anomaly Detection', page_icon='🛡️', layout='wide')
ROOT = os.path.dirname(os.path.abspath(__file__))
@st.cache_resource
def load_assets():
    prep = joblib.load(os.path.join(ROOT, 'preprocessing.joblib'))
    ckpt = torch.load(
    r'D:\PBL FINAL\deepclg_attention\deepclg_trained\deepclg_attention.pt',
    map_location='cpu',
    weights_only=False
)
    model = DeepCLGAttention(ckpt['n_features'])
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return prep, model

st.title('🛡️ DeepCLG')
st.subheader('Hybrid Deep Learning for Network Anomaly Detection')
st.caption('CNN + LSTM + GRU + Feature Attention + Capsule Network | UNSW-NB15 | Binary classification')
try:
    prep, model = load_assets()
except Exception as e:
    st.error(f'Could not load trained model assets: {e}')
    st.stop()

try:
    with open(os.path.join(ROOT, 'attention_training_results.json')) as f:
        results = json.load(f)['test_metrics']
    c1,c2,c3,c4 = st.columns(4)
    c1.metric('Test accuracy', f"{results['accuracy']*100:.2f}%")
    c2.metric('Attack precision', f"{results['precision_attack']*100:.2f}%")
    c3.metric('Attack recall', f"{results['recall_attack']*100:.2f}%")
    c4.metric('Attack F1-score', f"{results['f1_attack']*100:.2f}%")
except Exception:
    st.info('Training metrics file not found. Train the model to generate it.')

st.markdown('### Run a network-traffic scan')
st.write('Upload a CSV containing the original UNSW-NB15 feature columns. The app uses the saved training preprocessing and trained hybrid model.')
upload = st.file_uploader('Upload network traffic CSV', type=['csv'])
if upload is not None:
    df = pd.read_csv(upload)
    missing = [c for c in prep['feature_cols'] if c not in df.columns]
    if missing:
        st.error('Missing required feature columns: ' + ', '.join(missing))
    else:
        X = df[prep['feature_cols']].copy()
        for c in prep['num_cols']:
            X[c] = pd.to_numeric(X[c], errors='coerce')
        xn = prep['num_imputer'].transform(X[prep['num_cols']])
        xc = prep['cat_encoder'].transform(X[prep['cat_cols']].astype(str))
        values = prep['scaler'].transform(np.concatenate([xn, xc], axis=1)).astype('float32')
        probs=[]
        with torch.no_grad():
            for start in range(0, len(values), 1024):
                batch = torch.from_numpy(values[start:start+1024])
                probs.extend(torch.sigmoid(model(batch)).numpy().tolist())
        out = pd.DataFrame({'Attack probability': probs, 'Prediction': np.where(np.array(probs)>=0.5, 'Attack', 'Normal')})
        st.success(f'Analysis complete: {len(out):,} records processed.')
        a,b,c = st.columns(3)
        a.metric('Total records', f'{len(out):,}')
        b.metric('Potential attacks', f"{(out['Prediction']=='Attack').sum():,}")
        c.metric('Normal records', f"{(out['Prediction']=='Normal').sum():,}")
        st.dataframe(out.head(100), use_container_width=True)
        st.download_button('Download all predictions', out.to_csv(index=False).encode('utf-8'), 'deepclg_predictions.csv', 'text/csv')
else:
    st.info('Upload the supplied UNSW-NB15 testing CSV to demonstrate predictions on the test records.')

with st.expander('Model architecture and pipeline'):
    st.markdown('**Input → preprocessing → parallel CNN / LSTM / GRU branches → feature concatenation → feature attention → Capsule Network with dynamic routing → sigmoid classifier → Normal / Attack**')
    st.write('The recurrent branches currently receive one timestep per record. This implementation does not model a multi-packet time sequence.')
