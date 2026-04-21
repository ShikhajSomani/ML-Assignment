# 🌸 Linear Discriminant Analysis (LDA) from Scratch on Iris Dataset

## 📌 Overview
This project implements **Linear Discriminant Analysis (LDA)** from scratch using Python and applies it to the Iris Flower Dataset.

The goal is to:
- Perform dimensionality reduction
- Improve class separability
- Evaluate classification performance using a simple nearest centroid classifier

---

## 🚀 Features
- Custom implementation of LDA (no sklearn LDA used)
- Dimensionality reduction (4D → 2D)
- Data visualization (Before vs After LDA)
- Model evaluation:
  - Accuracy
  - Confusion Matrix
  - Classification Report

---

## 🧠 What is LDA?

Linear Discriminant Analysis (LDA) is a supervised dimensionality reduction technique that:
- Maximizes between-class variance
- Minimizes within-class variance

This results in better class separation in lower dimensions.

---

## 📂 Project Structure

.
├── lda_model.py          
├── lda.py                
├── README.md             

---

## ⚙️ Installation

Install required libraries:

```bash
pip install numpy matplotlib seaborn scikit-learn