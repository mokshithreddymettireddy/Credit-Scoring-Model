# ============================
# CREDIT SCORING MODEL PROJECT
# ============================

# STEP 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from sklearn.ensemble import RandomForestClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# ======================
# STEP 2: Load Dataset
# ======================
# We'll use the German Credit Data from UCI repo via OpenML
!pip install openml -q
import openml

dataset = openml.datasets.get_dataset(31)  # German Credit dataset
df, *_ = dataset.get_data()

print("Dataset shape:", df.shape)
df.head()

# ============================
# STEP 3: Preprocessing
# ============================
# Encode categorical variables
label_encoders = {}
for column in df.select_dtypes(include=['category', 'object']):
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])
    label_encoders[column] = le

# Features and target
X = df.drop("class", axis=1)   # 'class' is the target column in German Credit dataset
y = df["class"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalization
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================
# STEP 4: Baseline Model (Random Forest)
# ============================
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# ============================
# STEP 5: Deep Learning Model
# ============================
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train on GPU (Colab automatically uses GPU if enabled in Runtime > Change runtime type > GPU)
history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=20, batch_size=32, verbose=1)

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print("Neural Network Accuracy:", accuracy)

# ============================
# STEP 6: Visualizations
# ============================
# Confusion Matrix for NN
y_pred_nn = (model.predict(X_test) > 0.5).astype("int32")
cm = confusion_matrix(y_test, y_pred_nn)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Neural Network")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Plot accuracy curves
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Model Training Performance")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
