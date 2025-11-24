import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import pickle
import sys

# Hàm lưu mô hình
def save_model(model, filename):
    try:
        with open(filename, 'wb') as f:
            pickle.dump(model, f)
        print(f"Đã lưu mô hình vào '{filename}'")
    except Exception as e:
        print(f"Lỗi khi lưu mô hình {filename}: {e}")

# Hàm lưu kết quả đánh giá
def save_results(results, filename):
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(results)
        print(f"Đã lưu kết quả đánh giá vào '{filename}'")
    except Exception as e:
        print(f"Lỗi khi lưu kết quả {filename}: {e}")

# Hàm đánh giá mô hình
def evaluate_model(y_true, y_pred, model_name, dataset_name):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    report = classification_report(y_true, y_pred)
    
    result_str = f"--- Đánh giá {model_name} trên {dataset_name} ---\n"
    result_str += f"Accuracy: {accuracy:.4f}\n"
    result_str += f"Precision: {precision:.4f}\n"
    result_str += f"Recall: {recall:.4f}\n"
    result_str += f"F1-Score: {f1:.4f}\n"
    result_str += f"\nBáo cáo chi tiết:\n{report}\n"
    
    print(result_str)
    return result_str

# Hàm huấn luyện và đánh giá một mô hình
def train_and_evaluate(X_train, X_val, X_test, y_train, y_val, y_test, model, model_name, feature_type):
    try:
        # Huấn luyện mô hình
        print(f"\nHuấn luyện {model_name} trên đặc trưng {feature_type}...")
        model.fit(X_train, y_train)
        
        # Lưu mô hình
        os.makedirs("models", exist_ok=True)
        save_model(model, f"models/{model_name}_{feature_type}.pkl")
        
        # Đánh giá trên tập validation
        y_val_pred = model.predict(X_val)
        val_results = evaluate_model(y_val, y_val_pred, model_name, f"{feature_type}_validation")
        
        # Đánh giá trên tập test
        y_test_pred = model.predict(X_test)
        test_results = evaluate_model(y_test, y_test_pred, model_name, f"{feature_type}_test")
        
        # Lưu kết quả
        os.makedirs("results", exist_ok=True)
        save_results(val_results + "\n" + test_results, f"results/{model_name}_{feature_type}_results.txt")
        
        return model
    except Exception as e:
        print(f"Lỗi khi huấn luyện/đánh giá {model_name} trên {feature_type}: {e}")
        return None

# Tải dữ liệu đặc trưng và nhãn
try:
    X_train_bow = np.load('features/train_bow.npy')
    X_val_bow = np.load('features/val_bow.npy')
    X_test_bow = np.load('features/test_bow.npy')
    X_train_tfidf = np.load('features/train_tfidf.npy')
    X_val_tfidf = np.load('features/val_tfidf.npy')
    X_test_tfidf = np.load('features/test_tfidf.npy')
    y_train = np.load('features/train_labels.npy')
    y_val = np.load('features/val_labels.npy')
    y_test = np.load('features/test_labels.npy')
    print("Đã tải dữ liệu BoW và TF-IDF thành công!")
    
    # Kiểm tra Sentence Embeddings
    X_train_embeddings, X_val_embeddings, X_test_embeddings = None, None, None
    try:
        X_train_embeddings = np.load('features/train_embeddings.npy')
        X_val_embeddings = np.load('features/val_embeddings.npy')
        X_test_embeddings = np.load('features/test_embeddings.npy')
        print("Đã tải dữ liệu Sentence Embeddings thành công!")
    except FileNotFoundError:
        print("Không tìm thấy file Sentence Embeddings. Chỉ sử dụng BoW và TF-IDF.")
    except Exception as e:
        print(f"Lỗi khi tải Sentence Embeddings: {e}. Chỉ sử dụng BoW và TF-IDF.")
except FileNotFoundError as e:
    print(f"Lỗi: Không tìm thấy file đặc trưng hoặc nhãn. Vui lòng chạy VectorVB.py trước! {e}")
    sys.exit(1)
except Exception as e:
    print(f"Lỗi khi tải dữ liệu: {e}")
    sys.exit(1)

# Kiểm tra kích thước dữ liệu
print(f"Kích thước train BoW: {X_train_bow.shape}, TF-IDF: {X_train_tfidf.shape}")
if X_train_embeddings is not None:
    print(f"Kích thước train Embeddings: {X_train_embeddings.shape}")
print(f"Kích thước validation BoW: {X_val_bow.shape}, TF-IDF: {X_val_tfidf.shape}")
if X_val_embeddings is not None:
    print(f"Kích thước validation Embeddings: {X_val_embeddings.shape}")
print(f"Kích thước test BoW: {X_test_bow.shape}, TF-IDF: {X_test_tfidf.shape}")
if X_test_embeddings is not None:
    print(f"Kích thước test Embeddings: {X_test_embeddings.shape}")
print(f"Kích thước nhãn train: {y_train.shape}, validation: {y_val.shape}, test: {y_test.shape}")

# Khởi tạo các mô hình
models = [
    (LogisticRegression(max_iter=1000), "LogisticRegression"),
    (LinearSVC(max_iter=1000), "SVM"),
    (RandomForestClassifier(n_estimators=100, random_state=42), "RandomForest")
]

# Huấn luyện và đánh giá trên các loại đặc trưng
feature_types = [("BoW", X_train_bow, X_val_bow, X_test_bow), 
                 ("TF-IDF", X_train_tfidf, X_val_tfidf, X_test_tfidf)]
if X_train_embeddings is not None:
    feature_types.append(("Embeddings", X_train_embeddings, X_val_embeddings, X_test_embeddings))

for model, model_name in models:
    for feature_type, X_train, X_val, X_test in feature_types:
        train_and_evaluate(X_train, X_val, X_test, y_train, y_val, y_test, model, model_name, feature_type)

print("\nHoàn thành huấn luyện và đánh giá mô hình!")