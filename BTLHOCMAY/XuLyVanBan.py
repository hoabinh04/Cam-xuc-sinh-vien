import pandas as pd
import re
from pyvi import ViTokenizer  # Cần cài: pip install pyvi

# Hàm tiền xử lý văn bản
def preprocess_text(text):
    # Chuyển về chữ thường
    text = text.lower()
    # Loại bỏ ký tự đặc biệt, số và khoảng trắng thừa
    text = re.sub(r'[^\w\s]', '', text)  # Loại dấu câu
    text = re.sub(r'\d+', '', text)      # Loại số
    text = re.sub(r'\s+', ' ', text).strip()  # Loại khoảng trắng thừa
    # Tách từ tiếng Việt
    text = ViTokenizer.tokenize(text)
    return text

# Hàm đọc và tiền xử lý một tập dữ liệu
def process_dataset(file_path, output_path):
    try:
        # Đọc file CSV
        df = pd.read_csv(file_path, encoding='utf-8')
        print(f"\nĐã đọc file {file_path} thành công!")
        print(f"Dữ liệu mẫu trước khi tiền xử lý ({file_path}):")
        print(df.head())

        # Áp dụng tiền xử lý lên cột 'sentence'
        df['processed_text'] = df['sentence'].apply(preprocess_text)

        # Hiển thị mẫu dữ liệu sau tiền xử lý
        print(f"\nDữ liệu mẫu sau khi tiền xử lý ({file_path}):")
        print(df[['sentence', 'processed_text']].head(10))

        # Lưu vào file CSV mới
        df.to_csv(output_path, index=False, encoding='utf-8')
        print(f"\nĐã lưu dữ liệu đã tiền xử lý vào '{output_path}'")
        return df
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file '{file_path}'. Vui lòng kiểm tra đường dẫn!")
        return None
    except Exception as e:
        print(f"Lỗi khi xử lý {file_path}: {e}")
        return None

# Danh sách các tập dữ liệu và đường dẫn đầu ra
datasets = [
    ('vietnamese_students_feedback_train.csv', 'train_preprocessed.csv'),
    ('vietnamese_students_feedback_validation.csv', 'val_preprocessed.csv'),
    ('vietnamese_students_feedback_test.csv', 'test_preprocessed.csv')
]

# Xử lý từng tập dữ liệu
for input_file, output_file in datasets:
    print(f"\n=== Xử lý tập {input_file} ===")
    process_dataset(input_file, output_file)