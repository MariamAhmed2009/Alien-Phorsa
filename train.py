import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# مسار البيانات والموديل
DATA_FILE = "data/confirmed_planets.csv"  # غيريه لو اسم الملف مختلف
MODEL_PATH = "model.pkl"

def load_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"❌ CSV file not found: {DATA_FILE}")
    
    df = pd.read_csv(DATA_FILE)
    print(f"✅ Loaded {DATA_FILE}, shape={df.shape}")
    return df

def preprocess(data):
    # إضافة عمود label تلقائي من koi_disposition
    if "koi_disposition" not in data.columns:
        raise ValueError("❌ 'koi_disposition' column not found in dataset.")
    
    data["label"] = data["koi_disposition"].map({
        "CONFIRMED": 1,
        "CANDIDATE": 0,
        "FALSE POSITIVE": 0
    })
    
    # فصل العمود المستهدف
    y = data["label"]
    
    # إزالة العمود النصي الأصلي
    X = data.drop(["label", "koi_disposition"], axis=1)
    
    # تحويل أي أعمدة نصية لأرقام
    for col in X.columns:
        if X[col].dtype == "object":
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
    
    # إزالة القيم الفارغة
    X = X.fillna(0)
    y = y.fillna(0)
    
    print(f"📊 Features shape: {X.shape}, Labels shape: {y.shape}")
    return X, y

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    print(f"🎯 Model trained with accuracy: {acc:.3f}")
    return model

if __name__ == "__main__":
    data = load_data()
    X, y = preprocess(data)
    model = train_model(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"✅ Model saved to {MODEL_PATH}")
