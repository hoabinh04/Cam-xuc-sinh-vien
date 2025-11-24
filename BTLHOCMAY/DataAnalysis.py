import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Đọc dữ liệu
try:
    df = pd.read_csv("C:/KHMT/HocMay/BTL/vietnamese_students_feedback_train.csv", encoding='utf-8')
    print("Dữ liệu đầu vào:")
    print(df.head())
    print("\nCác cột trong file:", df.columns.tolist())
except FileNotFoundError:
    print("Lỗi: Không tìm thấy file train.csv. Vui lòng kiểm tra đường dẫn!")
    exit(1)
except Exception as e:
    print(f"Lỗi khi đọc file train.csv: {e}")
    exit(1)

# Kiểm tra sự tồn tại của cột 'sentence', 'sentiment', và 'topic'
required_columns = ['sentence', 'sentiment', 'topic']
if not all(col in df.columns for col in required_columns):
    print(f"Lỗi: File train.csv không chứa các cột cần thiết {required_columns}. Các cột hiện có: {df.columns.tolist()}")
    exit(1)

# 1. Phân bố nhãn sentiment
plt.figure(figsize=(6, 4))
ax = sns.countplot(x="sentiment", hue="sentiment", data=df, palette="Set2", legend=False)

# Ghi số lượng lên trên mỗi cột
for p in ax.patches:
    height = p.get_height()
    ax.text(
        p.get_x() + p.get_width() / 2,  # Vị trí X giữa cột
        height + 5,                     # Vị trí Y (cao hơn cột một chút)
        int(height),                    # Số lượng
        ha="center"
    )

plt.title("Phân bố nhãn sentiment")
plt.xlabel("Sentiment (0, 1, 2)")
plt.ylabel("Số lượng")
plt.show()
print("Hiển thị biểu đồ phân bố nhãn sentiment")

# 2. Biểu đồ tương quan giữa sentiment và topic
ct = pd.crosstab(df["sentiment"], df["topic"])
plt.figure(figsize=(6, 4))
sns.heatmap(ct, annot=True, fmt="d", cmap="Blues")
plt.title("Tương quan giữa Sentiment và Topic")
plt.xlabel("Topic")
plt.ylabel("Sentiment")
plt.show()
print("Hiển thị biểu đồ tương quan sentiment-topic")

# 3. Phân bố nhãn topic
plt.figure(figsize=(6, 4))
ax = sns.countplot(x="topic", hue="topic", data=df, palette="Set3", legend=False)

# Ghi số lượng lên trên mỗi cột
for p in ax.patches:
    height = p.get_height()
    ax.text(
        p.get_x() + p.get_width() / 2,  # Vị trí X giữa cột
        height + 5,                     # Vị trí Y cao hơn cột một chút
        int(height),                    # Số lượng
        ha="center"
    )

plt.title("Phân bố nhãn topic")
plt.xlabel("Topic (0, 1, 2, 3)")
plt.ylabel("Số lượng")
plt.show()
print("Hiển thị biểu đồ phân bố nhãn topic")

# 4. Phân bố topic trong từng sentiment
plt.figure(figsize=(8, 5))
ax = sns.countplot(x="sentiment", hue="topic", data=df, palette="Set2")

plt.title("Phân bố Topic trong từng Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Số lượng")
plt.legend(title="Topic")

# Ghi số lượng trên mỗi cột
for p in ax.patches:
    height = int(p.get_height())
    if height > 0:
        ax.annotate(height,
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='bottom',
                    fontsize=9, color="black")

plt.show()
print("Hiển thị biểu đồ topic trong sentiment")

# 5. Ma trận tương quan giữa sentiment và topic
corr = df[["sentiment", "topic"]].corr()
plt.figure(figsize=(5, 4))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", cbar=True)
plt.title("Ma trận tương quan giữa Sentiment và Topic")
plt.show()
print("Hiển thị ma trận tương quan sentiment-topic")

# 6. Phân bố số lượng từ trong câu
df["word_count"] = df["sentence"].apply(lambda x: len(str(x).split()))
bins = [0, 5, 10, 15, 20, 25, 30, float("inf")]
labels = ["1-5", "6-10", "11-15", "16-20", "21-25", "26-30", ">30"]
df["word_bin"] = pd.cut(df["word_count"], bins=bins, labels=labels, right=True)

plt.figure(figsize=(8, 5))
ax = sns.countplot(x="word_bin", hue="word_bin", data=df, palette="Set3", order=labels, legend=False)

# Ghi số lượng trên cột
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}",
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha="center", va="bottom", fontsize=10)

plt.title("Phân bố số lượng từ trong câu")
plt.xlabel("Số lượng từ (bins)")
plt.ylabel("Số câu")
plt.show()
print("Hiển thị biểu đồ phân bố số lượng từ")

# 7. Phân bố Topic theo độ dài câu (stacked bar chart)
ct = pd.crosstab(df["word_bin"], df["topic"])
ax = ct.plot(kind="bar", stacked=True, figsize=(10, 6), colormap="Set3")

# Ghi số liệu trên cột chồng
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(str(int(p.get_height())),
                    (p.get_x() + p.get_width() / 2., p.get_y() + p.get_height() / 2),
                    ha="center", va="center", fontsize=8, color="black")

plt.title("Phân bố Topic theo độ dài câu (số từ)")
plt.xlabel("Độ dài câu (số từ)")
plt.ylabel("Số lượng câu")
plt.legend(title="Topic")
plt.tight_layout()
plt.show()
print("Hiển thị biểu đồ topic theo độ dài câu")

# 8. Phân bố Sentiment theo độ dài câu (stacked bar chart)
ct = pd.crosstab(df["word_bin"], df["sentiment"])
ax = ct.plot(kind="bar", stacked=True, figsize=(10, 6), colormap="Set2")

# Ghi số liệu trên cột chồng
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(str(int(p.get_height())),
                    (p.get_x() + p.get_width() / 2., p.get_y() + p.get_height() / 2),
                    ha="center", va="center", fontsize=8, color="black")

plt.title("Phân bố Sentiment theo độ dài câu (số từ)")
plt.xlabel("Độ dài câu (số từ)")
plt.ylabel("Số lượng câu")
plt.legend(title="Sentiment")
plt.tight_layout()
plt.show()
print("Hiển thị biểu đồ sentiment theo độ dài câu")

# 9. Phân bố Sentiment theo từng Topic
plt.figure(figsize=(8, 6))
ax = sns.countplot(x="topic", hue="sentiment", data=df, palette="Set2")

plt.title("Phân bố Sentiment theo từng Topic")
plt.xlabel("Topic")
plt.ylabel("Số lượng")
plt.legend(title="Sentiment")

# Ghi số lượng trên cột
for p in ax.patches:
    height = int(p.get_height())
    if height > 0:
        ax.annotate(height,
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='bottom', fontsize=9, color="black")

plt.show()
print("Hiển thị biểu đồ sentiment theo topic")

# 10. Phân bố độ dài câu trong từng Sentiment
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for i, sentiment in enumerate(sorted(df["sentiment"].unique())):
    sub_df = df[df["sentiment"] == sentiment]
    ax = axes[i]
    
    # Vẽ biểu đồ đếm
    sns.countplot(x="word_bin", hue="word_bin", data=sub_df, palette="Set2", ax=ax, order=labels, legend=False)
    
    # Thêm số lượng trên cột
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(str(int(height)),
                    (p.get_x() + p.get_width() / 2., height),
                    ha="center", va="bottom", fontsize=9)
    
    ax.set_title(f"Phân bố độ dài câu - Sentiment {sentiment}")
    ax.set_xlabel("Độ dài câu (số từ)")
    if i == 0:
        ax.set_ylabel("Số lượng")
    else:
        ax.set_ylabel("")

plt.tight_layout()
plt.show()
print("Hiển thị biểu đồ độ dài câu theo sentiment")