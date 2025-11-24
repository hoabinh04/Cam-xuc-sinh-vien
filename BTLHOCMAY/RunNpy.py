import numpy as np

# Mở file train_bow.npy
try:
    X_train_bow = np.load('C:/KHMT/HocMay/BTL/features/train_bow.npy')
    print("Đã mở train_bow.npy")
    print("Kích thước:", X_train_bow.shape)
    print("5 đặc trưng đầu tiên của mẫu đầu tiên:", X_train_bow[0, :5])
except FileNotFoundError:
    print("Lỗi: Không tìm thấy train_bow.npy. Vui lòng chạy VectorVB.py trước!")
except Exception as e:
    print(f"Lỗi khi mở train_bow.npy: {e}")

# Mở file train_tfidf.npy
try:
    X_train_tfidf = np.load('C:/KHMT/HocMay/BTL/features/train_tfidf.npy')
    print("Đã mở train_tfidf.npy")
    print("Kích thước:", X_train_tfidf.shape)
    print("5 đặc trưng đầu tiên của mẫu đầu tiên:", X_train_tfidf[0, :5])
except FileNotFoundError:
    print("Lỗi: Không tìm thấy train_tfidf.npy. Vui lòng chạy VectorVB.py trước!")
except Exception as e:
    print(f"Lỗi khi mở train_tfidf.npy: {e}")

# Mở file train_embeddings.npy
try:
    X_train_embeddings = np.load('C:/KHMT/HocMay/BTL/features/train_embeddings.npy')
    print("Đã mở train_embeddings.npy")
    print("Kích thước:", X_train_embeddings.shape)
    print("5 đặc trưng đầu tiên của mẫu đầu tiên:", X_train_embeddings[0, :5])
except FileNotFoundError:
    print("Lỗi: Không tìm thấy train_embeddings.npy. Có thể SBERT không được chạy!")
except Exception as e:
    print(f"Lỗi khi mở train_embeddings.npy: {e}")