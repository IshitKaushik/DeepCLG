# DeepCLG Hybrid Network Intrusion Detection

## Included model
A PyTorch implementation of a hybrid CNN + LSTM + GRU + Capsule Network for binary UNSW-NB15 classification.

## Training data
- UNSW_NB15_training-set.csv: 82,332 records
- UNSW_NB15_testing-set.csv: 175,341 records
- 42 input features after excluding `id`, `attack_cat`, and target `label`
- Target: `0 = Normal`, `1 = Attack`

## Test results from this run
- Accuracy: 88.30%
- Attack precision: 98.45%
- Attack recall: 84.13%
- Attack F1: 90.73%
- ROC-AUC: 97.94%
- Confusion matrix (rows actual [Normal, Attack], columns predicted [Normal, Attack]):
  [[54421, 1579], [18935, 100406]]

The model was trained for 5 epochs on CPU. These are experimental results for this run, not the published paper's results.

## Files
- `deepclg_hybrid.pt`: trained model weights and architecture metadata
- `preprocessing.joblib`: training-fitted imputer, categorical encoder, scaler, and feature names
- `training_results.json`: epoch history and test metrics
- `predict.py`: inference script for a CSV containing the same feature columns

## Run inference
Install dependencies:
```bash
pip install torch pandas numpy scikit-learn joblib
```
Then run:
```bash
python predict.py --csv UNSW_NB15_testing-set.csv --output predictions.csv
```

The input CSV must contain the original feature columns used during training. If it includes `label` or `attack_cat`, they are ignored because the saved feature list selects only model inputs.

## Important technical limitation
The LSTM and GRU branches receive one timestep containing the 42-feature vector, matching the structure of the inspected notebook. This is a hybrid recurrent architecture, but it does not model a multi-packet temporal sequence. The CNN treats the ordered feature vector as a one-channel sequence; feature order therefore matters.

## Reproducibility note
Preprocessing is fitted only on the training split and then applied unchanged to validation and test data. Unknown categorical values are handled by the saved ordinal encoder.
