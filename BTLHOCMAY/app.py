# app.py
from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
import os
from pyvi import ViTokenizer
from sentence_transformers import SentenceTransformer
import json

app = Flask(__name__)

# ================= LOAD MÔ HÌNH & DỮ LIỆU =================
print("Đang khởi động ứng dụng...")

# Load SBERT
print("Đang tải Vietnamese SBERT...")
sbert_model = SentenceTransformer('keepitreal/vietnamese-sbert')

# Load vectorizer
with open('features/bow_vectorizer.pkl', 'rb') as f:
    bow_vectorizer = pickle.load(f)
with open('features/tfidf_vectorizer.pkl', 'rb') as f:
    tfidf_vectorizer = pickle.load(f)

# Load tất cả mô hình
models = {}
model_list = [
    ("Naive Bayes (BoW)", "NaiveBayes_BoW_best.pkl", "BoW", bow_vectorizer),
    ("Naive Bayes (TF-IDF)", "NaiveBayes_TF-IDF_best.pkl", "TF-IDF", tfidf_vectorizer),
    ("Decision Tree (BoW)", "DecisionTree_BoW_best.pkl", "BoW", bow_vectorizer),
    ("Decision Tree (TF-IDF)", "DecisionTree_TF-IDF_best.pkl", "TF-IDF", tfidf_vectorizer),
    ("Random Forest (BoW)", "RandomForest_BoW_best.pkl", "BoW", bow_vectorizer),
    ("Random Forest (TF-IDF)", "RandomForest_TF-IDF_best.pkl", "TF-IDF", tfidf_vectorizer),
    ("Decision Tree (Embeddings)", "DecisionTree_Embeddings_best.pkl", "Embeddings", None),
    ("Random Forest (Embeddings)", "RandomForest_Embeddings_best.pkl", "Embeddings", None),
]

for name, file, typ, vec in model_list:
    path = f"models/{file}"
    if os.path.exists(path):
        with open(path, 'rb') as f:
            models[name] = {
                'model': pickle.load(f),
                'type': typ,
                'vectorizer': vec
            }

# Load dữ liệu phân tích
try:
    df_analyze = pd.read_csv("train_preprocessed.csv")
    df_analyze['word_count'] = df_analyze['processed_text'].apply(lambda x: len(str(x).split()))
except:
    df_analyze = None

# Load kết quả so sánh
comparison_data = []
if os.path.exists("results/model_comparison.txt"):
    with open("results/model_comparison.txt", "r", encoding="utf-8") as f:
        lines = f.read().split("Kết quả cho ")
        for block in lines[1:]:
            if "Accuracy" in block:
                model = block.split(":")[0].strip()
                acc = float([l for l in block.split("\n") if "Accuracy" in l][0].split(":")[1])
                comparison_data.append({"model": model, "accuracy": acc})

# Tiền xử lý văn bản
def preprocess(text):
    return ViTokenizer.tokenize(text.lower())

# Dự đoán
def predict(text, model_name):
    if model_name not in models:
        return None
    info = models[model_name]
    try:
        processed = preprocess(text)
        if info['type'] == "Embeddings":
            X = sbert_model.encode([processed])
        else:
            X = info['vectorizer'].transform([processed]).toarray()
        pred = int(info['model'].predict(X)[0])
        return pred
    except:
        return None

# ================= ROUTES =================
@app.route("/")
def index():
    return render_template("index.html", models=list(models.keys()))

@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.json
    text = data.get("text", "").strip()
    model_name = data.get("model", "")

    if not text or not model_name:
        return jsonify({"error": "Vui lòng nhập đủ thông tin!"})

    pred = predict(text, model_name)
    if pred is None:
        return jsonify({"error": "Dự đoán thất bại!"})

    labels = ["Tiêu cực", "Trung tính", "Tích cực"]
    colors = ["danger", "warning", "success"]
    return jsonify({
        "sentiment": labels[pred],
        "label": pred,
        "color": colors[pred]
    })

@app.route("/compare")
def compare():
    return render_template("compare.html", data=comparison_data)

@app.route("/analyze")
def analyze():
    if df_analyze is None:
        return render_template("analyze.html", error="Không có dữ liệu phân tích!")
    
    sentiment_counts = df_analyze['sentiment'].value_counts().sort_index().to_dict()
    topic_counts = df_analyze['topic'].value_counts().sort_index().to_dict()
    word_stats = {
        "avg": round(df_analyze['word_count'].mean(), 1),
        "min": int(df_analyze['word_count'].min()),
        "max": int(df_analyze['word_count'].max())
    }
    crosstab = pd.crosstab(df_analyze['topic'], df_analyze['sentiment']).to_dict()

    return render_template("analyze.html",
                           sentiment=sentiment_counts,
                           topic=topic_counts,
                           word_stats=word_stats,
                           crosstab=crosstab)

if __name__ == "__main__":
    print("Ứng dụng đang chạy tại: http://127.0.0.1:5000")
    app.run(debug=False, port=5000)