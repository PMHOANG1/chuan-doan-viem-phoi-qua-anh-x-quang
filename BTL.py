import os, random
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

# reproducible
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

DATA_DIR = os.path.join("x-quang", "dataxray")
IMG_SIZE = (128, 128)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

def safe_listdir(path):
    try:
        return sorted(os.listdir(path))
    except:
        return []

def load_images(path, feature="hog"):
    """Trích đặc trưng HOG hoặc RAW pixel"""
    X, y = [], []
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(path, class_name)
        if not os.path.isdir(class_dir):
            continue
        files = safe_listdir(class_dir)
        for fname in files:
            if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            fpath = os.path.join(class_dir, fname)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, IMG_SIZE)
            if feature == "hog":
                feat = hog(img,
                           pixels_per_cell=(16,16),
                           cells_per_block=(2,2),
                           orientations=9,
                           visualize=False,
                           feature_vector=True)
                X.append(feat)
            elif feature == "raw":
                X.append(img.flatten())
            else:
                raise ValueError("Unknown feature: " + str(feature))
            y.append(label)
    return np.array(X), np.array(y)

def load_images_transfer(path, base_model, target_size=(224,224)):
    """Trích đặc trưng từ CNN pretrain (ResNet50)"""
    X, y = [], []
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(path, class_name)
        if not os.path.isdir(class_dir):
            continue
        files = safe_listdir(class_dir)
        for fname in files:
            if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            fpath = os.path.join(class_dir, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue
            img = cv2.resize(img, target_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            arr = np.expand_dims(img.astype("float32"), axis=0)
            arr = preprocess_input(arr)
            feat = base_model.predict(arr, verbose=0)
            X.append(feat.flatten())
            y.append(label)
    return np.array(X), np.array(y)

# --- EDA: đếm số ảnh ---
for folder in ["train", "val"]:
    path = os.path.join(DATA_DIR, folder)
    print(f"\n📂 {folder.upper()}:")
    for c in os.listdir(path):
        print(f" - {c}: {len(os.listdir(os.path.join(path,c)))} ảnh")

# --- EDA: hiển thị ảnh mẫu từ mỗi lớp ---
plt.figure(figsize=(8,4))
for i, sample_class in enumerate(CLASS_NAMES):
    sample_path = os.path.join(DATA_DIR, "train", sample_class)
    img_file = random.choice(os.listdir(sample_path))
    img = plt.imread(os.path.join(sample_path, img_file))
    plt.subplot(1, len(CLASS_NAMES), i+1)
    plt.imshow(img, cmap="gray")
    plt.title(sample_class)
    plt.axis("off")
plt.tight_layout()
plt.show()

# --- load datasets ---
X_train_hog, y_train = load_images(os.path.join(DATA_DIR, "train"), feature="hog")
X_val_hog, y_val = load_images(os.path.join(DATA_DIR, "val"), feature="hog")

X_train_raw, _ = load_images(os.path.join(DATA_DIR, "train"), feature="raw")
X_val_raw, _ = load_images(os.path.join(DATA_DIR, "val"), feature="raw")

print("HOG shapes:", X_train_hog.shape, X_val_hog.shape)
print("RAW shapes:", X_train_raw.shape, X_val_raw.shape)

# --- ResNet50 feature extractor ---
resnet = ResNet50(weights="imagenet", include_top=False, pooling="avg")

print("Extracting ResNet50 features...")
X_train_res, y_train_res = load_images_transfer(os.path.join(DATA_DIR, "train"), resnet)
X_val_res, y_val_res = load_images_transfer(os.path.join(DATA_DIR, "val"), resnet)
print("ResNet50 shapes:", X_train_res.shape, X_val_res.shape)

# define base models
base_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(),
    "SVM": SVC(kernel="linear")
}

results = []

# feature sets dictionary
feature_sets = {
    "HOG": (X_train_hog, X_val_hog, y_train, y_val),
    "RAW": (X_train_raw, X_val_raw, y_train, y_val),
    "ResNet50": (X_train_res, X_val_res, y_train_res, y_val_res) 
}

for feat_name, (Xtr, Xv, ytr, yv) in feature_sets.items():
    Xtr_curr, Xv_curr = Xtr.copy(), Xv.copy()

    # nếu RAW: giảm chiều bằng PCA
    if feat_name == "RAW":
        print("Applying PCA to RAW features...")
        n_comp = 200 if Xtr_curr.shape[1] > 200 else min(100, Xtr_curr.shape[1])
        pca = PCA(n_components=n_comp, random_state=42)
        Xtr_curr = pca.fit_transform(Xtr_curr)
        Xv_curr = pca.transform(Xv_curr)
        print("PCA ->", Xtr_curr.shape)

    for model_name, base_model in base_models.items():
        clf = clone(base_model)

        # scale cho các model nhạy scale
        if model_name in ["Logistic Regression", "KNN", "SVM"]:
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        else:
            pipe = Pipeline([("clf", clf)])

        pipe.fit(Xtr_curr, ytr)
        y_pred = pipe.predict(Xv_curr)

        acc = accuracy_score(yv, y_pred)
        prec_macro = precision_score(yv, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(yv, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(yv, y_pred, average="macro", zero_division=0)

        results.append([feat_name, model_name, acc, prec_macro, rec_macro, f1_macro])

        print(f"\n🔹 {feat_name} + {model_name}")
        print(classification_report(yv, y_pred, target_names=CLASS_NAMES, zero_division=0))

        cm = confusion_matrix(yv, y_pred)
        plt.figure(figsize=(4,3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title(f"Confusion Matrix ({feat_name} + {model_name})")
        plt.ylabel("True")
        plt.xlabel("Pred")
        plt.show()

# tổng hợp kết quả
df_results = pd.DataFrame(results, columns=["Feature","Model","Accuracy","Precision_macro","Recall_macro","F1_macro"])
print("\n📊 Kết quả so sánh:")
print(df_results)

# plot
plt.figure(figsize=(10,6))
sns.barplot(data=df_results, x="Model", y="F1_macro", hue="Feature")
plt.ylim(0,1)
plt.title("So sánh F1_macro giữa mô hình và đặc trưng (HOG/RAW/ResNet50)")
plt.show()

plt.figure(figsize=(10,6))
sns.barplot(data=df_results, x="Model", y="Accuracy", hue="Feature")
plt.ylim(0,1)
plt.title("So sánh Accuracy giữa mô hình và đặc trưng (HOG/RAW/ResNet50)")
plt.show()
