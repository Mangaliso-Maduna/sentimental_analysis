# 📊 365 Data Science Reviews — Naive Bayes Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-NLP-orange?logo=scikit-learn)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> An end-to-end NLP sentiment analysis pipeline that classifies 365 Data Science
> platform course reviews as **positive** or **negative** using TF-IDF feature
> extraction and a Multinomial Naive Bayes classifier.

---

## 🎯 Objective

Build and evaluate a text classification model that can automatically determine
whether a user review is positive (*good* — ≥ 4 stars) or negative (*bad* — < 4 stars),
handling real-world challenges such as noisy CSV data and severe class imbalance.

---

## 📁 Repository Structure

```
.
├── 365_User_Reviews_Naive_Bayes_Sentiment_Analysis.ipynb   # Main notebook
├── user_courses_review_09_2023.csv                         # Training data
├── user_courses_review_test_set.csv                        # Hold-out test data
└── README.md
```

---

## 📦 Dataset

| Split    | File                                  | Rows (approx.) |
|----------|---------------------------------------|---------------|
| Training | `user_courses_review_09_2023.csv`     | ~10,800       |
| Test     | `user_courses_review_test_set.csv`    | ~154          |

**Columns:** `course_name`, `lecture_name`, `review_rating` (1–5 stars), `review_comment`

**Class distribution (training):**

| Rating | Count | % of total |
|--------|-------|------------|
| 5 ⭐   | ~9,648 | ~89%      |
| 4 ⭐   | ~800  | ~7%        |
| 3 ⭐   | ~252  | ~2%        |
| 2 ⭐   | ~75   | ~1%        |
| 1 ⭐   | ~49   | ~0.5%      |

---

## 🔄 Pipeline Overview

```
Raw CSV
   │
   ▼
1. Data Loading & Validation    ← row-level CSV parsing with malformed-row logging
   │
   ▼
2. EDA                          ← rating distribution, comment length, regex pattern scan
   │
   ▼
3. Text Preprocessing           ← lowercase, strip punctuation
   │
   ▼
4. Baseline NB Model (5-class)  ← TF-IDF + MultinomialNB
   │
   ▼
5. Upsampling (5-class)         ← sklearn.utils.resample to balance classes
   │
   ▼
6. Binary Classification        ← collapse ratings to good / bad
   │
   ▼
7. Binary + Upsampling          ← best model for production
   │
   ▼
8. Hold-out Test Evaluation     ← generalisation check on unseen data
```

---

## 🧠 Model Architecture

```
TfidfVectorizer(stop_words='english')
        ↓
   MultinomialNB()
```

Wrapped in a `sklearn.pipeline.Pipeline` for clean, leak-free preprocessing.

---

## 📈 Key Results

| Model Variant             | Notes                                                   |
|---------------------------|---------------------------------------------------------|
| Baseline (5-class)        | High accuracy overall; very low recall on 1–3 star classes |
| Upsampled (5-class)       | Improved minority-class recall after balancing          |
| Binary (imbalanced)       | Near-zero recall for *bad* class — majority bias        |
| **Binary (upsampled)**    | **Best model — balanced recall across good/bad**        |
| Hold-out test set         | Validates generalisation to 154 unseen reviews          |

---

## 🛠️ Setup & Usage

### 1. Clone the repo

```bash
git clone https://github.com/Mangaliso-Maduna/<repo-name>.git
cd <repo-name>
```

### 2. Create and activate the Conda environment

```bash
conda create -n nlp_course_env python=3.11 -y
conda activate nlp_course_env
```

### 3. Install dependencies

```bash
pip install pandas scikit-learn matplotlib seaborn notebook
```

### 4. Launch Jupyter

```bash
jupyter notebook 365_User_Reviews_Naive_Bayes_Sentiment_Analysis.ipynb
```

---

## 📚 Key Concepts Demonstrated

- **TF-IDF vectorisation** — term frequency–inverse document frequency for text features
- **Multinomial Naive Bayes** — probabilistic classifier for discrete token counts
- **Class imbalance handling** — random oversampling with `sklearn.utils.resample`
- **Sklearn pipelines** — combining vectoriser and classifier for clean, reusable code
- **Binary vs. multi-class classification** — trade-offs and label engineering
- **Confusion matrix interpretation** — precision, recall, F1 for imbalanced datasets

---

## 🔭 Potential Improvements

- Add **bi-gram / tri-gram** features (`ngram_range=(1, 2)`)
- Compare with **Logistic Regression** or **LinearSVC**
- Explore **SMOTE** for synthetic minority oversampling
- Try **sentence-transformers** for semantic embedding features
- Add **cross-validation** for more robust evaluation

---

## 👤 Author

**Mangaliso Maduna**  
Software Engineer & Data Scientist | MSc Applied Data Sciences (UJ)  
🔗 [GitHub: Mangaliso-Maduna](https://github.com/Mangaliso-Maduna)

---

*Part of the Mangaliso-Maduna data science portfolio.*
