Employee Attrition Prediction using an ANN

A binary classification project that predicts whether an employee will leave or stay, built with TensorFlow/Keras and deployed with Streamlit.

Dataset

data/Employee Attrition.csv: about 59,600 employee records. The target is Attrition (Left = 1, Stayed = 0).

The classes are fairly balanced:

Attrition distribution

Project structure
ANN_project/
├── app.py                    # Streamlit application
├── data/Employee Attrition.csv
├── images/                   # plots used in this README
├── models/
│   ├── ann_model.keras       # best trained model
│   └── scaler.pkl            # imputers, scaler, encoder and feature order
├── notebook/ann_training.ipynb
├── src/
│   ├── preprocessing.py
│   └── prediction.py
└── requirements.txt
Setup
powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Usage
Train: open notebook/ann_training.ipynb and run all cells.
Predict from the command line:
powershell
python src/prediction.py
python src/prediction.py --input new.csv --output predictions.csv
Run the web app:
powershell
python -m streamlit run app.py
Preprocessing
Removed duplicates and the Employee ID column
80/20 stratified train-test split
Numerical features: median imputation and StandardScaler
Categorical features: most-frequent imputation and One-Hot Encoding
All transformers are fitted on the training data only
Model

Best architecture (dropout_0.4):

Layer	Units	Activation	Parameters
Dense	64	ReLU	3,328
Dropout	rate 0.4	-	0
Dense	32	ReLU	2,080
Dropout	rate 0.4	-	0
Output	1	Sigmoid	33
Optimizer: Adam (learning rate 0.001)
Loss: binary cross-entropy
Callbacks: ModelCheckpoint and EarlyStopping (patience 5, monitoring validation loss)
Validation split: 20% of the training data
Experiments

The baseline is two layers (64, 32), ReLU, no Dropout, batch size 64 and up to 50 epochs. The other runs mostly change one setting. Results are sorted by validation loss.

Experiment	Change	Epochs run	Train acc	Val loss	Val acc
dropout_0.4	Dropout 0.4	16	75.87%	0.4771	75.53%
dropout_0.2	Dropout 0.2	16	76.16%	0.4777	75.65%
one_layer	one layer (32)	17	75.83%	0.4821	75.60%
tanh	tanh activation	14	75.88%	0.4859	75.21%
batch_256	batch size 256	11	75.75%	0.4862	75.46%
more_neurons	layers (128, 64)	9	76.00%	0.4863	75.43%
epochs_10	max 10 epochs	9	75.55%	0.4880	75.42%
baseline	none	9	75.55%	0.4880	75.42%
deeper	layers (128, 64, 32)	8	75.38%	0.4919	75.07%
batch_32	batch size 32	11	75.57%	0.4956	75.10%

What changed the results

Dropout gave the two lowest validation losses and let training run longer before early stopping.
A bigger or deeper network did not help. The three-layer model had a higher validation loss than the single-layer one.
Batch size 256 did slightly better than the baseline, and batch size 32 did worse.
tanh was slightly better than ReLU on validation loss, but not on validation accuracy.
The 10-epoch limit had no effect, because the baseline already stopped after 9 epochs.
All differences are small (validation accuracy 75.07% to 75.65%, from a single seed), so the ranking could change on another run.
Results
Metric	Train	Test
Accuracy	75.87%	75.18%
Precision	73.97%	73.28%
Recall	75.99%	75.23%
F1-score	74.97%	74.24%

Test set, by class:

Class	Precision	Recall	F1-score	Support
Stayed	0.77	0.75	0.76	6,252
Left	0.73	0.75	0.74	5,668

Test confusion matrix:

	Predicted Stayed	Predicted Left
Actual Stayed	4,697	1,555
Actual Left	1,404	4,264
Training curves

Training curves

Observations
No significant overfitting: train and test accuracy differ by less than 1 percentage point.
Early stopping worked: validation loss was lowest around the 11th epoch, and training stopped after 16.
Better than guessing: always predicting Stayed would give about 52% test accuracy, compared with 75% for this model.
Balanced performance: the model finds about 75% of the employees who left.
Future improvements
Tune the learning rate and try class-threshold adjustment
Add new features, such as income relative to job level
Compare with Logistic Regression, Random Forest and Gradient Boosting