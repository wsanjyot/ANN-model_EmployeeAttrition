<div align="center">

# 👥 Employee Attrition Prediction

**Will an employee stay or leave? An Artificial Neural Network predicts it.**


**Problem statement: Companies often learn that an employee is unhappy only when they resign. Replacing people costs time and money. Can we estimate who is likely to leave from employee data?**

**Solution: An Artificial Neural Network that takes an employee's details and returns the probability of leaving, served through a Streamlit web app**


![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

| 🎯 Accuracy | 🔍 Precision | 📈 Recall | ⚖️ F1-score |
|:---:|:---:|:---:|:---:|
| **75.18%** | **73.28%** | **75.23%** | **74.24%** |

*Scores on unseen test data*

</div>

---

## 📌 Overview

This project uses about **59,600 employee records** to classify each employee as `Stayed` or `Left`. It covers preprocessing, model training, experiments and a Streamlit web app.

## 🚀 Quick start

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To retrain, run all cells in `notebook/ann_training.ipynb`. To predict from the terminal, run `python src/prediction.py`.

## 🗂️ Project structure

```
ANN_project/
├── 📄 app.py                 Streamlit web app
├── 📁 data/                  dataset
├── 📁 images/                README plots
├── 📁 models/                ann_model.keras, scaler.pkl
├── 📁 notebook/              ann_training.ipynb
├── 📁 src/                   preprocessing.py, prediction.py
└── 📄 requirements.txt
```

## ⚙️ How it works

**Data → Clean → Split 80/20 → Impute, scale, encode → ANN → Prediction**

- `Employee ID` and duplicate rows are removed.
- Numbers get median imputation and standard scaling.
- Categories get most-frequent imputation and one-hot encoding.
- Transformers learn from training data only.

## 🧠 Model

**Input → Dense 64 (ReLU) → Dropout 0.4 → Dense 32 (ReLU) → Dropout 0.4 → Output (Sigmoid)**

| Setting | Value |
|---|---|
| Optimizer | Adam (0.001) |
| Loss | Binary cross-entropy |
| Batch size | 64 |
| Callbacks | ModelCheckpoint, EarlyStopping (patience 5) |

## 📊 Results

### Data balance

<p align="center">
  <img src="images/attrition_distribution.png" alt="Attrition distribution" width="420">
</p>

### Training curves

<p align="center">
  <img src="images/training_curves.png" alt="Loss and accuracy curves" width="850">
</p>

### Train vs test

| Metric | Train | Test |
|---|:---:|:---:|
| Accuracy | 75.87% | 75.18% |
| Precision | 73.97% | 73.28% |
| Recall | 75.99% | 75.23% |
| F1-score | 74.97% | 74.24% |

### Confusion matrix (test)

| | Predicted Stayed | Predicted Left |
|---|:---:|:---:|
| **Actual Stayed** | ✅ 4,697 | ❌ 1,555 |
| **Actual Left** | ❌ 1,404 | ✅ 4,264 |

## 🧪 Experiments

| Experiment | Epochs run | Val loss | Val accuracy |
|---|:---:|:---:|:---:|
| 🏆 **dropout_0.4** | 16 | **0.4771** | 75.53% |
| dropout_0.2 | 16 | 0.4777 | 75.65% |
| one_layer | 17 | 0.4821 | 75.60% |
| tanh | 14 | 0.4859 | 75.21% |
| batch_256 | 11 | 0.4862 | 75.46% |
| more_neurons | 9 | 0.4863 | 75.43% |
| epochs_10 | 9 | 0.4880 | 75.42% |
| baseline | 9 | 0.4880 | 75.42% |
| deeper | 8 | 0.4919 | 75.07% |
| batch_32 | 11 | 0.4956 | 75.10% |

## 💡 Key takeaways

- **Dropout helped slightly**, giving the lowest validation loss.
- **Bigger networks did not help.**
- **No significant overfitting**, as train and test scores are close.
- **Differences between experiments are small**, so rankings could change with another seed.

## 🔮 Future work

- Tune the learning rate and decision threshold
- Engineer new features
- Compare with Random Forest and Gradient Boosting
