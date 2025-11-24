import pandas as pd
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Danh sách các mô hình và đặc trưng (NaiveBayes thay LogisticRegression; DecisionTree thay SVM)
models_features = [
    "NaiveBayes_BoW",
    "NaiveBayes_TF-IDF",
    "NaiveBayes_Embeddings",
    "DecisionTree_BoW",
    "DecisionTree_TF-IDF",
    "DecisionTree_Embeddings",
    "RandomForest_BoW",
    "RandomForest_TF-IDF",
    "RandomForest_Embeddings"
]

# Hàm tính và in số liệu đánh giá
def evaluate_model_predictions(true_labels, pred_labels, model_name):
    try:
        accuracy = accuracy_score(true_labels, pred_labels)
        precision = precision_score(true_labels, pred_labels, average='weighted', zero_division=0)
        recall = recall_score(true_labels, pred_labels, average='weighted', zero_division=0)
        f1 = f1_score(true_labels, pred_labels, average='weighted', zero_division=0)
        report = classification_report(true_labels, pred_labels, zero_division=0)
        
        result = {
            'model': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'report': report
        }

        print(f"\nKết quả cho {model_name}:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"Báo cáo chi tiết:\n{report}")
        return result

    except Exception as e:
        print(f"Lỗi khi đánh giá {model_name}: {e}")
        return None


# Tạo danh sách để lưu kết quả
results = []

# Đọc và đánh giá từng file dự đoán
for model_name in models_features:
    file_path = f'C:/KHMT/HocMay/BTL/results/{model_name}_test_predictions.csv'
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
        # Hỗ trợ cả khi cột là 'true'/'pred' hoặc 'true_label'/'predicted_label'
        if 'true_label' in df.columns and 'predicted_label' in df.columns:
            true_labels = df['true_label']
            pred_labels = df['predicted_label']
        elif 'true' in df.columns and 'pred' in df.columns:
            true_labels = df['true']
            pred_labels = df['pred']
        else:
            # cố gắng lấy 2 cột đầu làm true và pred
            true_labels = df.iloc[:, 0]
            pred_labels = df.iloc[:, 1]

        result = evaluate_model_predictions(true_labels, pred_labels, model_name)
        if result:
            results.append(result)

    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy {file_path}. Vui lòng chạy Predict.py trước!")
    except Exception as e:
        print(f"Lỗi khi đọc {file_path}: {e}")


# Tìm mô hình có độ chính xác cao nhất
if results:
    best_model = max(results, key=lambda x: x['accuracy'])

    print("\n=== Mô hình có độ chính xác cao nhất ===")
    print(f"Mô hình: {best_model['model']}")
    print(f"Accuracy: {best_model['accuracy']:.4f}")
    print(f"Precision: {best_model['precision']:.4f}")
    print(f"Recall: {best_model['recall']:.4f}")
    print(f"F1-Score: {best_model['f1']:.4f}")
    print(f"Báo cáo chi tiết:\n{best_model['report']}")

    # Lưu kết quả so sánh vào file
    os.makedirs("results", exist_ok=True)

    with open('results/model_comparison.txt', 'w', encoding='utf-8') as f:
        for result in results:
            f.write(f"\nKết quả cho {result['model']}:\n")
            f.write(f"Accuracy: {result['accuracy']:.4f}\n")
            f.write(f"Precision: {result['precision']:.4f}\n")
            f.write(f"Recall: {result['recall']:.4f}\n")
            f.write(f"F1-Score: {result['f1']:.4f}\n")
            f.write(f"Báo cáo chi tiết:\n{result['report']}\n")

        f.write("\n=== Mô hình tốt nhất ===\n")
        f.write(f"Mô hình: {best_model['model']}\n")
        f.write(f"Accuracy: {best_model['accuracy']:.4f}\n")
        f.write(f"Precision: {best_model['precision']:.4f}\n")
        f.write(f"Recall: {best_model['recall']:.4f}\n")
        f.write(f"F1-Score: {best_model['f1']:.4f}\n")
        f.write(f"Báo cáo chi tiết:\n{best_model['report']}\n")

    print("Đã lưu so sánh vào 'results/model_comparison.txt'")

else:
    print("Không tìm thấy kết quả nào. Vui lòng chạy Predict.py trước!")
