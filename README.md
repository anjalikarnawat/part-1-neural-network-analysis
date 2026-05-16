# Part 1: Neural Network Fundamentals and Training Behavior Analysis

## Project Overview
This project builds and analyzes a feed-forward neural network to predict **customer churn** using a structured tabular dataset. The goal is to demonstrate how neural networks learn through forward pass, loss calculation, backpropagation, and parameter updates.

## Dataset
- **File:** `customer_churn_nn.csv`
- **Source:** [Masai Module 5 Assignment Dataset](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing)
- **Rows:** 2,000 customers
- **Columns:** 17 (15 features + customer_id + target)
- **Target:** `churn` — 0 = Retained, 1 = Churned
- **Class Distribution:** 98.45% Retained (1969), 1.55% Churned (31)

## Features
| Type | Columns |
|---|---|
| Categorical | region, plan_type, contract_type, payment_method |
| Numerical | tenure_months, monthly_charges_inr, avg_login_days_per_month, support_tickets_last_90_days, payment_delay_days, data_usage_gb, satisfaction_score, last_complaint_days_ago, discount_percent, autopay_enabled, referral_count |
| Identifier (dropped) | customer_id |

## Repository Structure
```
part-1-neural-network-analysis/
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── task1_target_distribution.png
    ├── task1_feature_distributions.png
    ├── task2_correlation_heatmap.png
    ├── task4_training_curves.png
    ├── evaluation_outputs.png          ← confusion matrix
    ├── model_comparison_table.csv      ← hyperparameter results
    ├── model_comparison_table.png      ← comparison bar chart
    └── task5_all_training_curves.png
```

## Tasks Completed

### Task 1: Dataset Understanding
- Explored 2000 rows × 17 columns
- Identified 4 categorical and 11 numerical features
- Confirmed no missing values
- Analyzed class imbalance: 98.45% vs 1.55%
- Plotted target distribution and feature histograms

### Task 2: Data Preprocessing
- Dropped `customer_id` (identifier, not predictive)
- No missing values found — confirmed
- Applied **One-Hot Encoding** to 4 categorical columns → 24 final features
- **Stratified Train-Test Split** (80/20) to preserve class ratio
- Applied **StandardScaler** (fit on train only, transform on test — no data leakage)

### Task 3: Neural Network Model Building
Built a **feed-forward neural network** using TensorFlow/Keras:
```
Input Layer    : 24 neurons (one per encoded feature)
Hidden Layer 1 : 64 neurons, ReLU activation
Hidden Layer 2 : 32 neurons, ReLU activation
Output Layer   : 1 neuron, Sigmoid activation
Loss Function  : Binary Crossentropy
Optimizer      : Adam (lr=0.001)
```

### Task 4: Training and Evaluation
| Metric | Value |
|---|---|
| Training Accuracy | 98.44% |
| Testing Accuracy | 98.50% |
| Training Loss | 0.036 |
| Testing Loss | 0.057 |

Note: High accuracy is due to class imbalance. Churned class recall is 0% — a known limitation.

### Task 5: Hyperparameter Experimentation

| Experiment | Layers | Neurons | Activation | LR | Batch | Epochs | Train Acc | Test Acc |
|---|---|---|---|---|---|---|---|---|
| Exp 1 – Baseline | 2 | 64, 32 | ReLU | 0.001 | 32 | 21 | 0.9844 | 0.9850 |
| Exp 2 – Deeper | 3 | 128,64,32 | ReLU | 0.001 | 32 | 19 | 0.9887 | 0.9875 |
| Exp 3 – Higher LR | 2 | 64, 32 | ReLU | 0.01 | 32 | 17 | 0.9912 | 0.9850 |
| Exp 4 – tanh | 2 | 64, 32 | tanh | 0.001 | 64 | 41 | 0.9875 | 0.9850 |
| Exp 5 – Small+LowLR | 2 | 32, 16 | ReLU | 0.0001 | 16 | 97 | 0.9844 | 0.9850 |

**Key Observations:**
- Exp 2 (deeper network) achieved the highest test accuracy (98.75%)
- Exp 3 (higher LR) converged fastest (17 epochs) but was slightly less stable
- Exp 5 (very low LR) needed 97 epochs to converge — slow but stable
- Exp 4 (tanh) needed more epochs than ReLU for similar accuracy

### Task 6: Final Reflection

**Weights and Biases:** Weights scale each input's influence on the next layer; biases shift the activation independently. Both are updated by backpropagation to minimize the loss. Formula: `output = activation(W · x + b)`.

**Activation Functions:** Without them, stacked layers are equivalent to one linear layer — no complex patterns can be learned. ReLU introduces non-linearity and avoids vanishing gradients in hidden layers. Sigmoid at the output converts raw scores to churn probabilities (0 to 1).

**Learning Rate:** Too high → loss oscillates/diverges. Too low → extremely slow convergence. Our experiments showed lr=0.01 (Exp 3) was faster but less stable; lr=0.0001 (Exp 5) was very slow (97 epochs). lr=0.001 (baseline) gave the best balance.

**Underfitting/Overfitting:** Our model shows neither — train and test accuracy are nearly identical (~98.5%). However, this is misleading due to severe class imbalance. The model essentially predicts "Retained" for everything. True evaluation requires recall and F1 for the Churned class, which are near 0%. This is a case of **class imbalance masking true underfitting on the minority class**.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

## Requirements
See `requirements.txt`
