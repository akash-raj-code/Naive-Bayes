# 🧠 Naive Bayes — Complete Guide

> Part of the [ML Series 1](../README.md) repository

**Video References:**
- 🎥 [Part 1 — In-Depth Intuition (Krish Naik)](https://youtu.be/7zpEuCTcdKk)
- 🎥 [Part 2 — Implementation (Krish Naik)](https://youtu.be/VIj6xS937E4)

---

## 📓 Notebook

[`Naive_Bayes_Complete_Guide.ipynb`](Naive_Bayes_Complete_Guide.ipynb)

---

## 📋 Topics Covered

| Section | Description |
|---------|-------------|
| Bayes' Theorem | Formula, terminology, Venn diagram visualisation |
| Why "Naive"? | Conditional independence assumption explained |
| Types of NB | GaussianNB vs MultinomialNB vs BernoulliNB |
| Manual Calculation | Step-by-step Play Tennis dataset (from scratch) |
| Gaussian NB | Continuous features, Iris dataset, decision boundary plot |
| Multinomial NB | Word-count features, 20 Newsgroups multiclass demo |
| Bernoulli NB | Binary features, comparison with other variants |
| Spam Detection | Real-world pipeline with CountVectorizer |
| Laplace Smoothing | Zero-frequency problem + alpha tuning plot |
| ROC Curve | AUC evaluation comparing classifier variants |

---

## ▶️ Run the Notebook

```bash
# From the root of the repository
pip install -r requirements.txt
jupyter notebook "Naive Bayes ML/Naive_Bayes_Complete_Guide.ipynb"
```

---

## 🔑 Key Formulas

**Bayes' Theorem:**
$$P(C|X) = \frac{P(X|C) \cdot P(C)}{P(X)}$$

**Decision Rule:**
$$\hat{y} = \arg\max_c \; P(C=c) \cdot \prod_{i=1}^{n} P(x_i | C=c)$$

**Gaussian Likelihood:**
$$P(x_i | C) = \frac{1}{\sqrt{2\pi\sigma_c^2}} \exp\!\left(-\frac{(x_i - \mu_c)^2}{2\sigma_c^2}\right)$$
