# 🍫 Chocolate Sales — ANN Regression Model

Predicting the number of **boxes shipped** from chocolate sales data using an Artificial Neural Network (ANN) built with TensorFlow/Keras.

---

## 📌 Project Overview

This project applies a fully connected ANN to a real-world chocolate sales dataset to predict box shipment volumes. It covers the full ML pipeline — data cleaning, feature engineering, label encoding, scaling, model building, training, and evaluation.

---

## 📂 Dataset

**File:** `Chocolate Sales.csv`  
**Rows:** 3,282 | **Columns:** 6

| Column | Description |
|---|---|
| `Sales Person` | Name of the sales representative |
| `Country` | Country of sale (UK, India, Australia, New Zealand, USA, Canada) |
| `Product` | Chocolate product name (22 variants) |
| `Date` | Transaction date (Feb 2022 – Aug 2024) |
| `Amount` | Revenue in USD (e.g. `$5,320.00`) |
| `Boxes Shipped` | **Target variable** — number of boxes shipped |

---

## 🛠️ Tech Stack

- **Python 3.11**
- **Pandas** — data loading and manipulation
- **NumPy** — numerical operations
- **Matplotlib / Seaborn** — visualization
- **Scikit-learn** — preprocessing, train/test split, evaluation metrics
- **TensorFlow / Keras** — ANN model

---

## ⚙️ Pipeline

### 1. Data Cleaning
- Strips `$` and `,` from the `Amount` column and converts it to integer
- Renames `Amount` → `Amount (in $)`

### 2. Feature Engineering
- Parses `Date` (format: `DD/MM/YYYY`) into three numeric columns: `Year`, `Month`, `Day`
- Drops the original `Date` column

### 3. Encoding
- Applies `LabelEncoder` to `Sales Person`, `Country`, and `Product`
- Applies `LabelEncoder` to the target `Boxes Shipped` (converts continuous values to class indices)

### 4. Scaling
- Standardizes all features using `StandardScaler`

### 5. Train/Test Split
- 80% training / 20% testing (`random_state=42`)

### 6. Model Architecture

```
Input → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Linear)
```

| Layer | Units | Activation |
|---|---|---|
| Input | — | — |
| Hidden 1 | 64 | ReLU |
| Hidden 2 | 32 | ReLU |
| Output | 1 | Linear |

### 7. Training
- **Optimizer:** Adam
- **Loss:** Mean Squared Error (MSE)
- **Metric:** Mean Absolute Error (MAE)
- **Epochs:** 20 | **Batch size:** 32 | **Validation split:** 20%

### 8. Evaluation
- MSE, MAE, and R² score on the test set
- Training vs. validation loss curve plotted across epochs

---

## 📊 Results

> Run the notebook to generate live metrics. Loss curves are plotted at the end of training.

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```

### Run

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```

2. Place `Chocolate Sales.csv` in the project root (or update the file path in the notebook).

3. Open and run the notebook:
   ```bash
   jupyter notebook ANNmodel_project.ipynb
   ```

---

## 📁 Project Structure

```
├── ANNmodel_project.ipynb   # Main notebook
├── Chocolate Sales.csv      # Dataset
└── README.md
```

---

## 📝 Notes

- The target `Boxes Shipped` is label-encoded before training, meaning the model solves a regression task on encoded class indices. For true regression on raw shipment counts, remove the `LabelEncoder` on `y` and train directly on the integer values.
- The file path in Cell 2 (`E:\ML Course\Projects\Chocolate Sales.csv`) should be updated to a relative path before sharing: `pd.read_csv('Chocolate Sales.csv')`.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
