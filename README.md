# Credit-Scoring-Model
CodeAlpha Task 3

Credit Scoring Model Project

Overview
This project predicts the **creditworthiness of loan applicants** using both a **Random Forest** model and a **Deep Learning Neural Network**.  
It uses the **German Credit Data** from the **UCI Machine Learning Repository (via OpenML)** to classify applicants as **good** or **bad credit risks** based on financial and demographic attributes.

---

Features
- Data preprocessing: encoding and scaling  
- Random Forest baseline model  
- Deep Learning model using TensorFlow/Keras  
- Performance comparison between models  
- Confusion matrix and accuracy visualization  

---

Tech Stack
- Python 3.x  
- TensorFlow / Keras  
- Scikit-learn  
- Pandas, NumPy, Matplotlib, Seaborn  
- OpenML  

---

Installation & Setup

 Clone the repository
```bash
git clone https://github.com/<your-username>/credit-scoring-model.git
cd credit-scoring-model

2️⃣ Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow openml

3️⃣ Run the script
You can execute the code directly in Google Colab (recommended for GPU) or locally:
python credit_scoring.py

🚀 Instructions to Run

Ensure internet access for loading the dataset via OpenML.
Run each section of the code step by step:
Import all required libraries.
Load the German Credit dataset using OpenML.
Encode categorical features with LabelEncoder
Scale numerical data using StandardScaler.
Split data into training (80%) and testing (20%).
Train the Random Forest model:
Observe accuracy and classification report.
Train the Neural Network:
The network uses two hidden layers (64 and 32 neurons) with ReLU activations and Dropout for regularization.
Output layer uses a sigmoid activation for binary classification.
Training runs for 20 epochs with validation.
Evaluate both models:
Generate confusion matrix and accuracy metrics.
Visualize:
Confusion matrix (heatmap)
Accuracy vs. Epochs plot
