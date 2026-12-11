# DeepCLG: train and demonstrate the hybrid model

This package contains a trained experimental PyTorch implementation and the code to reproduce training.

## 1. Project files
- `train.py`: full preprocessing, CNN+LSTM+GRU+Capsule training and test evaluation.
- `predict.py`: command-line batch prediction using saved artifacts.
- `app.py`: Streamlit demonstration interface.
- `deepclg_hybrid.pt`: trained weights and feature-count metadata.
- `preprocessing.joblib`: fitted imputer, categorical encoder, scaler and feature names.
- `training_results.json`: recorded run history and test metrics.

## 2. Install
Use Python 3.10 or 3.11 in a virtual environment. Install PyTorch using the official selector for your operating system/GPU, then:

```bash
pip install -r requirements.txt
```

## 3. Train it yourself
Put both CSV files in this folder, then run:

```bash
python train.py --train UNSW_NB15_training-set.csv --test UNSW_NB15_testing-set.csv --epochs 5 --batch-size 512
```

For a longer experiment, increase epochs after the first successful run. Training saves the model and fitted preprocessing in the current project folder by default. Do not use the test set to tune the model; it is reserved for final evaluation.

## 4. Launch the demonstration
After training (or using the included trained artifacts):

```bash
streamlit run app.py
```

Upload `UNSW_NB15_testing-set.csv` to demonstrate record-level predictions. The app requires the saved model and preprocessing files beside `app.py`.

## 5. Command-line prediction
```bash
python predict.py --csv UNSW_NB15_testing-set.csv --output predictions.csv
```

## Architecture
The 42 input features are sent to three parallel branches: a 1D CNN, an LSTM branch and a GRU branch. Their outputs are concatenated, projected into ten 16-dimensional input capsules, routed through a capsule layer (10 output capsules, 16 dimensions, 3 routing iterations), flattened, and passed through a dense sigmoid classifier.

## Reproducibility and limitations
The included checkpoint was trained for five epochs on CPU. Recorded test metrics: accuracy 88.30%, attack precision 98.45%, attack recall 84.13%, attack F1 90.73%, ROC-AUC 97.94%. These are results of this experimental run, not the paper's results and not a guarantee of performance after retraining. LSTM and GRU receive a single timestep per record, so this is not sequence-level temporal modelling. Feature order matters to the CNN branch.
