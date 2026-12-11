# DeepCLG Attention Extension

This is a separate experimental version. It preserves the original working files and checkpoint.

## New architecture
CNN + LSTM + GRU → concatenation → Dense(160) → feature-wise attention → reshape (10,16) → Capsule Network (10 capsules, 16 dimensions, 3 routing iterations) → binary classifier.

The attention block learns a weight for each of the 160 fused representation dimensions. Softmax weights are scaled by 160 before multiplying the representation, preserving its approximate scale. This is feature-wise attention over the fused embedding, not Transformer self-attention over packet sequences.

## Setup
Place `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` in this folder. Install dependencies with `pip install -r requirements.txt`.

## Train
`python train.py --train UNSW_NB15_training-set.csv --test UNSW_NB15_testing-set.csv --epochs 5 --batch-size 512`

This writes `deepclg_attention.pt`, `preprocessing.joblib`, `attention_training_results.json`, and `attention_test_predictions.csv`. The training script fits preprocessing on the training-fit split only and uses a validation split for early stopping.

## Run the attention-model app
After training completes: `streamlit run app_attention.py`

Do not overwrite or mix the original `deepclg_hybrid.pt` checkpoint with the attention checkpoint. They have different architectures.
