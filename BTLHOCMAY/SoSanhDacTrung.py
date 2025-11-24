import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Hàm trực quan hóa ma trận nhiệt
def plot_heatmap(X, title, filename, num_samples=50, num_features=50):
    plt.figure(figsize=(10, 8))
    X_subset = X[:num_samples, :num_features]
    sns.heatmap(X_subset, cmap='viridis', cbar=True)
    plt.title(title)
    plt.xlabel('Features')
    plt.ylabel('Samples')
    plt.savefig(filename)
    plt.close()
    print(f"Đã lưu ma trận nhiệt vào '{filename}'")

# Hàm trực quan hóa phân phối giá trị
def plot_distribution(X, title, filename):
    plt.figure(figsize=(10, 6))
    plt.hist(X.ravel(), bins=50, alpha=0.7, label=title)
    plt.title(f'Distribution of {title}')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.savefig(filename)
    plt.close()
    print(f"Đã lưu biểu đồ phân phối vào '{filename}'")

# Tạo thư mục visualizations
os.makedirs("C:/KHMT/HocMay/BTL/visualizations", exist_ok=True)

# Mở và trực quan hóa các đặc trưng
try:
    X_train_bow = np.load('C:/KHMT/HocMay/BTL/features/train_bow.npy')
    print("BoW:", X_train_bow.shape)
    plot_heatmap(X_train_bow, 'Heatmap of BoW Features (Train)', 'C:/KHMT/HocMay/BTL/visualizations/train_bow_heatmap.png')
except Exception as e:
    print(f"Lỗi khi mở/visualize BoW: {e}")

try:
    X_train_tfidf = np.load('C:/KHMT/HocMay/BTL/features/train_tfidf.npy')
    print("TF-IDF:", X_train_tfidf.shape)
    plot_heatmap(X_train_tfidf, 'Heatmap of TF-IDF Features (Train)', 'C:/KHMT/HocMay/BTL/visualizations/train_tfidf_heatmap.png')
except Exception as e:
    print(f"Lỗi khi mở/visualize TF-IDF: {e}")

try:
    X_train_embeddings = np.load('C:/KHMT/HocMay/BTL/features/train_embeddings.npy')
    print("Embeddings:", X_train_embeddings.shape)
    plot_heatmap(X_train_embeddings, 'Heatmap of Embeddings Features (Train)', 'C:/KHMT/HocMay/BTL/visualizations/train_embeddings_heatmap.png')
except Exception as e:
    print(f"Lỗi khi mở/visualize Embeddings: {e}")

# So sánh phân phối giá trị của cả 3 đặc trưng
plt.figure(figsize=(12, 6))
try:
    plt.hist(X_train_bow.ravel(), bins=50, alpha=0.3, label='BoW', color='blue')
except:
    pass
try:
    plt.hist(X_train_tfidf.ravel(), bins=50, alpha=0.3, label='TF-IDF', color='green')
except:
    pass
try:
    plt.hist(X_train_embeddings.ravel(), bins=50, alpha=0.3, label='Embeddings', color='red')
except:
    pass
plt.title('Distribution of Feature Values')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.legend()
plt.savefig('C:/KHMT/HocMay/BTL/visualizations/feature_distribution_comparison.png')
plt.close()
print("Đã lưu so sánh phân phối vào 'visualizations/feature_distribution_comparison.png'")