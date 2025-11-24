import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dữ liệu (thay đổi đường dẫn nếu cần)
df_train = pd.read_csv('vietnamese_students_feedback_train.csv')
df_val = pd.read_csv('vietnamese_students_feedback_validation.csv')
df_test = pd.read_csv('vietnamese_students_feedback_test.csv')

# Tập trung vào train set để khám phá (có thể thay bằng val/test nếu muốn)
df = df_train

# 1. Kiểm tra cấu trúc dữ liệu
print("Cấu trúc tập dữ liệu (train set):")
print(df.info())
print("\nDữ liệu mẫu (5 dòng đầu):")
print(df.head())

# 2. Thống kê cơ bản
print("\nThống kê cơ bản:")
print(f"Tổng số mẫu: {len(df)}")
print("Phân phối nhãn sentiment (0: negative, 1: neutral, 2: positive):")
print(df['sentiment'].value_counts(normalize=True) * 100)  # Phần trăm
print("Phân phối nhãn topic (0: lecturer, 1: training_program, 2: facility, 3: others):")
print(df['topic'].value_counts(normalize=True) * 100)  # Phần trăm

# 3. Phân tích độ dài văn bản
df['text_length'] = df['sentence'].apply(len)
print("\nThống kê độ dài văn bản:")
print(df['text_length'].describe())

# 4. Trực quan hóa phân phối nhãn sentiment
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.countplot(x='sentiment', data=df)
plt.title('Phân phối nhãn cảm xúc (Train set)')
plt.xlabel('Sentiment (0: negative, 1: neutral, 2: positive)')
plt.ylabel('Số lượng')

# Trực quan hóa phân phối nhãn topic
plt.subplot(1, 2, 2)
sns.countplot(x='topic', data=df)
plt.title('Phân phối nhãn chủ đề (Train set)')
plt.xlabel('Topic (0: lecturer, 1: training_program, 2: facility, 3: others)')
plt.ylabel('Số lượng')

plt.tight_layout()
plt.show()

# Lưu thống kê vào file (tùy chọn)
df.describe().to_csv('data_statistics.csv')
print("\nĐã lưu thống kê cơ bản vào 'data_statistics.csv'")