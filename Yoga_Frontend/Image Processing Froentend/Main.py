from tkinter import *
from tkinter import filedialog, messagebox
import os
import numpy as np
import joblib
import pandas as pd
import cv2

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, RidgeClassifier 
from sklearn.tree import DecisionTreeClassifier 
from sklearn.ensemble import HistGradientBoostingClassifier 
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageTk

# ================= GLOBAL VARIABLES =================
filename = ""
X = None
Y = None
x_train = x_test = y_train = y_test = None
categories = []
model_folder = "model"
metrics_overall = []

# ================= UTILITY FUNCTIONS =================
def clearText():
    text.delete('1.0', END)

def uploadDataset():
    clearText()
    global filename, categories
    filename = filedialog.askdirectory(initialdir="Dataset")
    if not filename: return
    text.insert(END, f"Folder Loaded:\n{filename}\n\n")
    categories = [d for d in os.listdir(filename) if os.path.isdir(os.path.join(filename, d))]
    text.insert(END, "Subfolders found:\n")
    for label in categories:
        text.insert(END, f"- {label}\n")

def processDataset():
    clearText()
    global X, Y
    X_file, Y_file = os.path.join(model_folder, "X.txt.npy"), os.path.join(model_folder, "Y.txt.npy")
    
    if not os.path.exists(X_file):
        if not filename:
            messagebox.showwarning("Warning", "Upload dataset first!")
            return
        X, Y = [], []
        text.insert(END, "Creating dataset arrays...\n")
        for label in categories:
            label_path = os.path.join(filename, label)
            for img_name in os.listdir(label_path):
                img = cv2.imread(os.path.join(label_path, img_name))
                if img is None: continue
                img = cv2.resize(img, (64, 64)) / 255.0
                X.append(img.flatten())
                Y.append(categories.index(label))
        X, Y = np.array(X), np.array(Y)
        os.makedirs(model_folder, exist_ok=True)
        np.save(X_file, X)
        np.save(Y_file, Y)
    else:
        X, Y = np.load(X_file), np.load(Y_file)
        
    text.insert(END, "Arrays Loaded successfully!\n")
    text.insert(END, f"X shape: {X.shape}\nY shape: {Y.shape}\n")

def trainTestSplit():
    clearText()
    global X, Y, x_train, x_test, y_train, y_test
    if X is None:
        messagebox.showwarning("Warning","Please run Preprocessing first!")
        return
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.20, random_state=77)
    text.insert(END, "Train-Test Split Completed!\n")
    text.insert(END, f"x_train shape: {x_train.shape}\nx_test shape: {x_test.shape}\n")

# ================= METRICS LOGIC =================
def calculateMetrics(model_name, predict, testY, labels):
    acc = accuracy_score(testY, predict) * 100
    prec = precision_score(testY, predict, average='macro', zero_division=0) * 100
    rec = recall_score(testY, predict, average='macro', zero_division=0) * 100
    f1 = f1_score(testY, predict, average='macro', zero_division=0) * 100

    text.insert(END, f"\n{model_name} RESULTS\n" + "-"*45 + "\n")
    text.insert(END, f"Accuracy  : {acc:.2f} %\nPrecision : {prec:.2f} %\n")
    text.insert(END, f"Recall    : {rec:.2f} %\nF1-Score  : {f1:.2f} %\n")

    metrics_overall.append({
        "Model": model_name, 
        "Accuracy": acc, 
        "Precision": prec, 
        "Recall": rec, 
        "F1-Score": f1
    })
    
    plt.figure(figsize=(5, 5))
    sns.heatmap(confusion_matrix(testY, predict), annot=True, fmt="d", cmap="Blues", 
                xticklabels=labels, yticklabels=labels)
    plt.title(f"{model_name} Confusion Matrix")
    plt.show()

# ================= ALGORITHM LOGIC =================
def run_model(model_obj, model_name, file_name):
    clearText()
    if x_train is None:
        messagebox.showwarning("Warning", "Perform Split Data first!")
        return
    model = model_obj
    model.fit(x_train, y_train)
    joblib.dump(model, os.path.join(model_folder, file_name))
    y_pred = model.predict(x_test)
    calculateMetrics(model_name, y_pred, y_test, categories)

def trainLR(): 
    run_model(LogisticRegression(max_iter=10), "Logistic Regression", "lr.pkl")

def trainDTC(): 
    run_model(DecisionTreeClassifier(max_depth=2), "Decision Tree", "dtc.pkl")

def trainRidge(): 
    run_model(RidgeClassifier(alpha=1000), "Ridge Classifier", "ridge.pkl")

def trainHGBC(): 
    run_model(HistGradientBoostingClassifier(max_iter=200), "HGBC Classifier", "hgbc.pkl")

# ================= COMPARISON & PREDICTION =================
def modelComparison():
    clearText()
    if not metrics_overall:
        messagebox.showwarning("Warning", "Run models first!")
        return
    
    df = pd.DataFrame(metrics_overall)
    df.set_index("Model", inplace=True)
    
    # Groups Accuracy, Precision, Recall, and F1-Score together for each model
    df.plot(kind="bar", figsize=(10, 6))
    plt.title("Algorithm Performance Comparison")
    plt.ylabel("Score (%)")
    plt.xticks(rotation=45)
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.show()
    text.insert(END, "Comparison chart displayed.\n")

def predictImage():
    clearText()
    model_path = os.path.join(model_folder, "hgbc.pkl")
    if not os.path.exists(model_path):
        messagebox.showwarning("Warning", "Train HGBC first!")
        return
    model = joblib.load(model_path)
    path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
    if not path: return
    img = cv2.imread(path)
    img_res = cv2.resize(img, (64, 64)) / 255.0
    pred = model.predict(img_res.flatten().reshape(1, -1))[0]
    text.insert(END, f"Prediction: {categories[pred]}")
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(f"Predicted Pose: {categories[pred]}")
    plt.show()

# ================= UI SETUP =================
main = Tk()
main.title("Yoga Pose Detection - Detailed Metrics")
sw, sh = main.winfo_screenwidth(), main.winfo_screenheight()
main.geometry(f"{sw}x{sh}")

img_path = "background.png"
if os.path.exists(img_path):
    bg_img = Image.open(img_path).resize((sw, sh), Image.LANCZOS)
    bg_photo = ImageTk.PhotoImage(bg_img)
    Label(main, image=bg_photo).place(x=0, y=0, relwidth=1, relheight=1)

Label(main, text="Yoga Pose Detection System", bg="gold2", font=('times', 15, 'bold'), height=3, width=120).place(x=0, y=5)

btns = [
    ("Dataset", uploadDataset, "#1ABC9C"), ("Preprocessing", processDataset, "#3498DB"),
    ("Split Data", trainTestSplit, "#F1C40F"), ("Logistic Regression", trainLR, "#D35400"),
    ("Decision Tree", trainDTC, "#27AE60"), ("Ridge Classifier", trainRidge, "#2980B9"),
    ("HGBC Classifier", trainHGBC, "#C0392B"), ("Comparison", modelComparison, "#16A085"),
    ("Predict Image", predictImage, "#34495E")
]

y_pos = 130
for txt, cmd, clr in btns:
    Button(main, text=txt, command=cmd, font=('times', 12, 'bold'), bg=clr, 
           fg="white" if clr!="#F1C40F" else "black", width=20).place(x=20, y=y_pos)
    y_pos += 45

text = Text(main, height=22, width=80, font=('times', 13, 'bold'))
text.place(x=280, y=130)

main.mainloop()