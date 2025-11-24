import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sentence_transformers import SentenceTransformer
import pickle
import os
import sys
print("Python executable:", sys.executable)
print("Python version:", sys.version)

# Hàm lưu ma trận đặc trưng và vectorizer
def save_features(X, filename):
    np.save(filename, X)
    print(f"Đã lưu ma trận đặc trưng vào '{filename}'")

def save_vectorizer(vectorizer, filename):
    with open(filename, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Đã lưu vectorizer vào '{filename}'")

# Hàm vector hóa một tập dữ liệu
def vectorize_dataset(df, bow_vectorizer=None, tfidf_vectorizer=None, sbert_model=None):
    texts = df['processed_text'].tolist()
    
    # 1. Bag-of-Words (BoW)
    if bow_vectorizer is None:
        bow_vectorizer = CountVectorizer(max_features=5000)
        X_bow = bow_vectorizer.fit_transform(texts).toarray()
    else:
        X_bow = bow_vectorizer.transform(texts).toarray()
    print(f"Kích thước BoW: {X_bow.shape}")
    
    # 2. TF-IDF
    if tfidf_vectorizer is None:
        tfidf_vectorizer = TfidfVectorizer(max_features=5000)
        X_tfidf = tfidf_vectorizer.fit_transform(texts).toarray()
    else:
        X_tfidf = tfidf_vectorizer.transform(texts).toarray()
    print(f"Kích thước TF-IDF: {X_tfidf.shape}")
    
    # 3. Sentence Embeddings
    if sbert_model is None:
        sbert_model = SentenceTransformer('keepitreal/vietnamese-sbert')
    X_embeddings = sbert_model.encode(texts, show_progress_bar=True)
    print(f"Kích thước Embeddings: {X_embeddings.shape}")
    
    return X_bow, X_tfidf, X_embeddings, bow_vectorizer, tfidf_vectorizer, sbert_model

# Đọc các file đã tiền xử lý
try:
    df_train = pd.read_csv('train_preprocessed.csv', encoding='utf-8')
    df_val = pd.read_csv('val_preprocessed.csv', encoding='utf-8')
    df_test = pd.read_csv('test_preprocessed.csv', encoding='utf-8')
    print("Đã đọc các file tiền xử lý thành công!")
except FileNotFoundError as e:
    print(f"Lỗi: Không tìm thấy file CSV. Vui lòng chạy XuLyVanBan.py trước! {e}")
    exit()
except Exception as e:
    print(f"Lỗi khi đọc file: {e}")
    exit()

# Tạo thư mục để lưu đặc trưng
os.makedirs("features", exist_ok=True)

# Vector hóa tập train (fit vectorizer)
print("\n=== Vector hóa tập train ===")
X_train_bow, X_train_tfidf, X_train_embeddings, bow_vectorizer, tfidf_vectorizer, sbert_model = vectorize_dataset(df_train)

# Lưu đặc trưng và vectorizer
save_features(X_train_bow, 'features/train_bow.npy')
save_features(X_train_tfidf, 'features/train_tfidf.npy')
save_features(X_train_embeddings, 'features/train_embeddings.npy')
save_vectorizer(bow_vectorizer, 'features/bow_vectorizer.pkl')
save_vectorizer(tfidf_vectorizer, 'features/tfidf_vectorizer.pkl')

# Vector hóa tập validation (sử dụng vectorizer đã fit từ train)
print("\n=== Vector hóa tập validation ===")
X_val_bow, X_val_tfidf, X_val_embeddings, _, _, _ = vectorize_dataset(df_val, bow_vectorizer, tfidf_vectorizer, sbert_model)

# Lưu đặc trưng
save_features(X_val_bow, 'features/val_bow.npy')
save_features(X_val_tfidf, 'features/val_tfidf.npy')
save_features(X_val_embeddings, 'features/val_embeddings.npy')

# Vector hóa tập test
print("\n=== Vector hóa tập test ===")
X_test_bow, X_test_tfidf, X_test_embeddings, _, _, _ = vectorize_dataset(df_test, bow_vectorizer, tfidf_vectorizer, sbert_model)

# Lưu đặc trưng
save_features(X_test_bow, 'features/test_bow.npy')
save_features(X_test_tfidf, 'features/test_tfidf.npy')
save_features(X_test_embeddings, 'features/test_embeddings.npy')

# Lưu nhãn (sentiment) để sử dụng sau
np.save('features/train_labels.npy', df_train['sentiment'].values)
np.save('features/val_labels.npy', df_val['sentiment'].values)
np.save('features/test_labels.npy', df_test['sentiment'].values)
print("\nĐã lưu nhãn vào thư mục 'features'")