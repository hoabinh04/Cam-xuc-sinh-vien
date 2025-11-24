import numpy as np
import os
import pickle
import sys
import time
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# ----------------- Hàm lưu mô hình -----------------
def save_model(model, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"Đã lưu mô hình vào '{filename}'")

# ----------------- Hàm lưu kết quả -----------------
def save_results(results, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(results)
    print(f"Đã lưu kết quả vào '{filename}'")

# ----------------- Hàm đánh giá mô hình -----------------
def evaluate_model(y_true, y_pred, model_name, dataset_name):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    report = classification_report(y_true, y_pred, zero_division=0)
    
    result_str = f"--- Đánh giá {model_name} trên {dataset_name} ---\n"
    result_str += f"Accuracy: {accuracy:.4f}\n"
    result_str += f"Precision: {precision:.4f}\n"
    result_str += f"Recall: {recall:.4f}\n"
    result_str += f"F1-Score: {f1:.4f}\n"
    result_str += f"\nBáo cáo chi tiết:\n{report}\n"
    
    print(result_str)
    return result_str

# ----------------- Hàm huấn luyện + Randomized Search + đo thời gian -----------------
def train_and_evaluate_random(X_train, X_val, X_test, y_train, y_val, y_test,
                              model, param_dist, model_name, feature_type, n_iter=20):

    try:
        if model_name == "NaiveBayes" and feature_type == "Embeddings":
            print(f"BỎ QUA: {model_name} không hỗ trợ Embeddings.")
            return None

        print(f"\nTối ưu siêu tham số {model_name} ({feature_type}) bằng RandomizedSearchCV...")

        # Số siêu tham số
        num_params = sum(len(v) if isinstance(v, list) else 1 for v in param_dist.values())
        print(f"Số siêu tham số: {num_params}")

        start_time = time.time()

        search = RandomizedSearchCV(
            model,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring='f1_weighted',
            cv=5,
            n_jobs=-1,
            random_state=42
        )

        search.fit(X_train, y_train)

        train_time = time.time() - start_time
        print(f"⏱ Thời gian huấn luyện: {train_time:.2f} giây")
        print(f"Best params: {search.best_params_}")

        best_model = search.best_estimator_

        save_model(best_model, f"models/{model_name}_{feature_type}_best.pkl")

        # Validation
        y_val_pred = best_model.predict(X_val)
        val_results = evaluate_model(y_val, y_val_pred, model_name, f"{feature_type}_validation")

        # Test
        y_test_pred = best_model.predict(X_test)
        test_results = evaluate_model(y_test, y_test_pred, model_name, f"{feature_type}_test")

        # Lưu kết quả
        summary = (
            f"Thời gian huấn luyện: {train_time:.2f} giây\n"
            f"Số siêu tham số: {num_params}\n"
            f"Best params: {search.best_params_}\n\n"
            + val_results + "\n" + test_results
        )

        save_results(summary, f"results/{model_name}_{feature_type}_results.txt")

        return best_model

    except Exception as e:
        print(f"Lỗi khi huấn luyện {model_name} ({feature_type}): {e}")
        return None


# ----------------- Tải dữ liệu -----------------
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

    print("Đã tải dữ liệu BoW & TF-IDF")

    X_train_embeddings, X_val_embeddings, X_test_embeddings = None, None, None
    try:
        X_train_embeddings = np.load('features/train_embeddings.npy')
        X_val_embeddings = np.load('features/val_embeddings.npy')
        X_test_embeddings = np.load('features/test_embeddings.npy')
        print("Đã load Embeddings")
    except:
        print("Không có Embeddings")

except FileNotFoundError as e:
    print("Thiếu dữ liệu:", e)
    sys.exit()


# ----------------- Siêu tham số -----------------
models_params = [
    (MultinomialNB(), "NaiveBayes",
     {'alpha': [0.01, 0.1, 0.5, 1.0],
      'fit_prior': [True, False]}),

    (DecisionTreeClassifier(random_state=42), "DecisionTree",
     {'max_depth': [None, 10, 20, 30],
      'min_samples_split': [2, 5, 10],
      'min_samples_leaf': [1, 2, 4],
      'criterion': ['gini', 'entropy']}),

    (RandomForestClassifier(random_state=42), "RandomForest",
     {'n_estimators': [50, 100, 150],
      'max_depth': [None, 20, 40],
      'min_samples_split': [2, 5, 10],
      'min_samples_leaf': [1, 2, 4],
      'max_features': ['sqrt', 'log2', None]})
]

# ----------------- Bộ đặc trưng -----------------
feature_sets = [
    ("BoW", X_train_bow, X_val_bow, X_test_bow),
    ("TF-IDF", X_train_tfidf, X_val_tfidf, X_test_tfidf)
]
if X_train_embeddings is not None:
    feature_sets.append(("Embeddings", X_train_embeddings, X_val_embeddings, X_test_embeddings))

# ----------------- Chạy tối ưu tất cả mô hình -----------------
for model, model_name, param_dist in models_params:
    for feature_name, X_train, X_val, X_test in feature_sets:
        train_and_evaluate_random(
            X_train, X_val, X_test,
            y_train, y_val, y_test,
            model, param_dist,
            model_name, feature_name,
            n_iter=20
        )

print("\nHoàn thành training + hyperparameter tuning!")
