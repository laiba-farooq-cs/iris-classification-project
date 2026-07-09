# 🌸 Iris Flower Classification using K-Nearest Neighbors (KNN)

A supervised machine learning project that classifies iris flowers into three
species — **Setosa**, **Versicolor**, and **Virginica** — based on sepal and
petal measurements.

This project was built as **Project 2** of the DecodeLabs AI Industrial
Training Kit (Batch 2026), focused on the fundamentals of supervised
learning and classification.

---

## 📌 Project Overview

| Item | Details |
|------|---------|
| Dataset | Iris Dataset (built into scikit-learn) |
| Samples | 150 (50 per class, balanced) |
| Features | Sepal Length, Sepal Width, Petal Length, Petal Width |
| Algorithm | K-Nearest Neighbors (KNN) |
| Split | 80% Training / 20% Testing |
| Metrics | Accuracy, F1 Score, Confusion Matrix |

---

## 🧠 How It Works

1. **Load Data** — The Iris dataset is loaded directly from `sklearn.datasets`.
2. **Explore Data** — Basic statistics and class distribution are printed.
3. **Preprocess** — Data is split into train/test sets and scaled using
   `StandardScaler` (mean = 0, variance = 1) so no feature dominates due to scale.
4. **Choose Best K** — The elbow method tests K values from 1–20 and picks
   the one with the lowest error rate.
5. **Train Model** — A `KNeighborsClassifier` is trained on the scaled
   training data.
6. **Evaluate** — The model predicts on the test set, and accuracy, F1 score,
   and a confusion matrix are generated.

---

## 📂 Project Structure

```
iris-classification-project/
├── src/
│   └── iris_classifier.py      # Main script (data → training → evaluation)
├── outputs/
│   ├── elbow_curve.png         # K-value tuning plot
│   └── confusion_matrix.png    # Model evaluation plot
├── requirements.txt             # Python dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ Installation & Usage

Clone the repository:
```bash
git clone https://github.com/<your-username>/iris-classification-project.git
cd iris-classification-project
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the project:
```bash
python src/iris_classifier.py
```

The script will:
- Print dataset info and class distribution to the console
- Print accuracy, F1 score, and classification report
- Save two plots inside the `outputs/` folder

---

## 📊 Results

- **Accuracy:** ~96–97%
- **F1 Score:** ~0.96
- Model correctly separates Setosa perfectly; minor confusion only between
  Versicolor and Virginica (expected, since these two overlap slightly in
  petal measurements).

---

## 🛠️ Tech Stack

- Python 3
- scikit-learn
- pandas
- matplotlib / seaborn

---

## 🚀 Future Improvements

- Compare KNN with other algorithms (Logistic Regression, SVM, Decision Tree)
- Add cross-validation instead of a single train/test split
- Deploy as a simple web app for live predictions

---

## 📄 License

This project is open-source under the MIT License.
