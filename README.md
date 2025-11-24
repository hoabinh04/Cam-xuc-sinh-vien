# Phân loại cảm xúc trong phản hồi của sinh viên 

### Bài làm về gì?
Dự án xây dựng hệ thống tự động **phân loại cảm xúc (Tích cực – Trung tính – Tiêu cực)** từ phản hồi bằng tiếng Việt của sinh viên về giảng viên, môn học và cơ sở vật chất.  
Dữ liệu sử dụng: **UIT-VSFC** (Vietnamese Students’ Feedback Corpus) – hơn 11.000 mẫu thực tế từ sinh viên Việt Nam.

Mục tiêu thực tế: giúp giảng viên và nhà trường nhanh chóng nắm bắt tâm tư, cảm xúc của sinh viên để cải thiện chất lượng đào tạo.

### Công nghệ & Thuật toán sử dụng

| Thành phần                  | Công nghệ / Thư viện / Thuật toán                                                                 |
|-----------------------------|----------------------------------------------------------------------------------------------------|
| Ngôn ngữ lập trình          | Python 3.10+                                                                                      |
| Web Framework               | Flask                                                                                             |
| Xử lý văn bản tiếng Việt    | PyVi (tách từ), regex, stopword tự xây dựng                                                       |
| Trích xuất đặc trưng        | - Bag-of-Words (BoW)<br>- TF-IDF<br>- Vietnamese Sentence-BERT (sentence-transformers)           |
| Mô hình học máy             | - Multinomial Naive Bayes<br>- Decision Tree<br>- **Random Forest** (kết quả tốt nhất)           |
| Tối ưu siêu tham số         | RandomizedSearchCV + Cross-validation 5-fold                                                      |
| Đánh giá                    | Accuracy, Precision, Recall, F1-weighted                                                          |
| Vẽ biểu đồ phân tích        | Matplotlib, Seaborn                                                                               |
| Giao diện web               | Bootstrap 5 + glassmorphism + hiệu ứng hiện đại                                                   |

**Kết quả cao nhất**: **Random Forest + BoW → 89.2% Accuracy, 89.0% F1-weighted** (tập test độc lập)

### Cách chạy dự án

```bash
# 1. Clone repo
git clone https://github.com/hoabinh04/Cam-xuc-sinh-vien.git
cd Cam-xuc-sinh-vien

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Chạy ứng dụng
python app.py
