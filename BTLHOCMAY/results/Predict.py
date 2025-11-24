import pandas as pd
import numpy as np
import pickle
import os
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sentence_transformers import SentenceTransformer
import sys
from pyvi import ViTokenizer

# ----------------- Hàm tiền xử lý -----------------
def preprocess_text(text):
    try:
        text = text.lower()
        text = ViTokenizer.tokenize(text)
        return text
    except:
        return text


# ----------------- Hàm dự đoán văn bản mới -----------------
def predict_new_text(text, model, vectorizer=None, sbert_model=None, feature_type="BoW"):
    try:
        processed_text = preprocess_text(text)

        if feature_type == "Embeddings":
            if sbert_model is None:
                raise ValueError("Chưa tải SBERT")
            X = np.array([sbert_model.encode(processed_text)])

        else:  # BoW hoặc TF-IDF
            X = vectorizer.transform([processed_text]).toarray()

        return model.predict(X)[0]

    except Exception as e:
        print("Lỗi khi dự đoán:", e)
        return None


# ----------------- Lưu dự đoán ra CSV -----------------
def save_predictions(predictions, texts, labels, filename):
    try:
        df = pd.DataFrame({
            'text': texts,
            'true_label': labels,
            'predicted_label': predictions
        })
        df.to_csv(filename, index=False, encoding='utf-8')
        print(f"Đã lưu: {filename}")
    except Exception as e:
        print("Lỗi khi lưu CSV:", e)


# ==========================================================
#                    LOAD DỮ LIỆU TEST
# ==========================================================
try:
    df_test = pd.read_csv('test_preprocessed.csv', encoding='utf-8')
    X_test_bow = np.load('features/test_bow.npy')
    X_test_tfidf = np.load('features/test_tfidf.npy')
    y_test = np.load('features/test_labels.npy')
    print("Đã tải test BoW + TF-IDF")

    X_test_embeddings = None
    try:
        X_test_embeddings = np.load('features/test_embeddings.npy')
        print("Đã tải test Embeddings")
    except:
        print("Không có test Embeddings")

except Exception as e:
    print("Lỗi load test:", e)
    sys.exit(1)


# ==========================================================
#                    LOAD VECTORIZER
# ==========================================================
try:
    with open('features/bow_vectorizer.pkl', 'rb') as f:
        bow_vectorizer = pickle.load(f)

    with open('features/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf_vectorizer = pickle.load(f)

    print("Đã load vectorizer")
except Exception:
    print("Lỗi load vectorizer")
    sys.exit(1)


# ==========================================================
#                           LOAD SBERT
# ==========================================================
sbert_model = None
try:
    sbert_model = SentenceTransformer('keepitreal/vietnamese-sbert')
    print("Đã load SBERT")
except:
    print("Không load được SBERT (Embeddings sẽ bị bỏ qua)")


# ==========================================================
#                     DANH SÁCH MÔ HÌNH CẦN TEST
# ==========================================================
models_features = [
    ("NaiveBayes", "BoW", bow_vectorizer),
    ("NaiveBayes", "TF-IDF", tfidf_vectorizer),
    ("DecisionTree", "BoW", bow_vectorizer),
    ("DecisionTree", "TF-IDF", tfidf_vectorizer),
    ("RandomForest", "BoW", bow_vectorizer),
    ("RandomForest", "TF-IDF", tfidf_vectorizer),
]

if sbert_model is not None and X_test_embeddings is not None:
    models_features.extend([
        ("DecisionTree", "Embeddings", None),
        ("RandomForest", "Embeddings", None),
        # NaiveBayes không dùng Embeddings
    ])


os.makedirs("results", exist_ok=True)


# ==========================================================
#                     TIẾN HÀNH DỰ ĐOÁN TEST
# ==========================================================
for model_base, feature_type, vectorizer in models_features:

    model_filename = f"models/{model_base}_{feature_type}_best.pkl"

    if not os.path.exists(model_filename):
        print(f"❌ Không tìm thấy {model_filename} → bỏ qua")
        continue

    try:
        with open(model_filename, "rb") as f:
            model = pickle.load(f)
        print(f"\nĐã load model {model_filename}")

        # chọn đặc trưng
        if feature_type == "BoW":
            X_test = X_test_bow
        elif feature_type == "TF-IDF":
            X_test = X_test_tfidf
        else:
            X_test = X_test_embeddings

        # dự đoán test
        y_pred = model.predict(X_test)

        # lưu CSV
        save_predictions(
            y_pred,
            df_test["processed_text"],
            y_test,
            f"results/{model_base}_{feature_type}_test_predictions.csv"
        )

        # in thử vài ví dụ
        print(f"Ví dụ dự đoán của {model_base}_{feature_type}:")
        for i in range(3):
            print("Text:", df_test['processed_text'].iloc[i][:60], "...")
            print("Thực:", y_test[i], "→ Dự đoán:", y_pred[i])

    except Exception as e:
        print(f"Lỗi với mô hình {model_base}_{feature_type}: {e}")


# ==========================================================
#                INTERACTIVE PREDICT
# ==========================================================
def interactive_predict():
    print("\n=== Dự đoán văn bản mới ===")
    print("Nhập 'exit' để thoát.\n")

    while True:
        text = input("Nhập văn bản: ")
        if text.lower() == "exit":
            break

        for model_base, feature_type, vectorizer in models_features:
            model_filename = f"models/{model_base}_{feature_type}_best.pkl"

            if not os.path.exists(model_filename):
                continue

            try:
                with open(model_filename, "rb") as f:
                    model = pickle.load(f)

                pred = predict_new_text(text, model, vectorizer,
                                        sbert_model, feature_type)

                print(f"{model_base}_{feature_type} → {pred}")

            except:
                pass


if __name__ == "__main__":
    interactive_predict()

print("\nHoàn thành dự đoán test!")
