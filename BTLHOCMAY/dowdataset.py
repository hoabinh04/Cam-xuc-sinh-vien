import requests
import pandas as pd
import os
from datasets import Split

# Định nghĩa các URL
_URLS = {
    Split.TRAIN: {
        "sentences": "https://drive.google.com/uc?id=1nzak5OkrheRV1ltOGCXkT671bmjODLhP&export=download",
        "sentiments": "https://drive.google.com/uc?id=1ye-gOZIBqXdKOoi_YxvpT6FeRNmViPPv&export=download",
        "topics": "https://drive.google.com/uc?id=14MuDtwMnNOcr4z_8KdpxprjbwaQ7lJ_C&export=download",
    },
    Split.VALIDATION: {
        "sentences": "https://drive.google.com/uc?id=1sMJSR3oRfPc3fe1gK-V3W5F24tov_517&export=download",
        "sentiments": "https://drive.google.com/uc?id=1GiY1AOp41dLXIIkgES4422AuDwmbUseL&export=download",
        "topics": "https://drive.google.com/uc?id=1DwLgDEaFWQe8mOd7EpF-xqMEbDLfdT-W&export=download",
    },
    Split.TEST: {
        "sentences": "https://drive.google.com/uc?id=1aNMOeZZbNwSRkjyCWAGtNCMa3YrshR-n&export=download",
        "sentiments": "https://drive.google.com/uc?id=1vkQS5gI0is4ACU58-AbWusnemw7KZNfO&export=download",
        "topics": "https://drive.google.com/uc?id=1_ArMpDguVsbUGl-xSMkTF_p5KpZrmpSB&export=download",
    },
}

# Hàm tải file từ Google Drive
def download_file(url, dest_path):
    try:
        response = requests.get(url)
        if response.status_code == 200:
            with open(dest_path, 'wb') as f:
                f.write(response.content)
            print(f"Đã tải {dest_path}")
        else:
            print(f"Lỗi khi tải {url}: Status code {response.status_code}")
    except Exception as e:
        print(f"Lỗi khi tải {url}: {e}")

# Hàm đọc và kết hợp dữ liệu
def process_split(split_name, urls):
    # Tạo thư mục tạm để lưu file
    os.makedirs("temp_data", exist_ok=True)
    
    # Đường dẫn lưu file
    sentences_path = f"temp_data/{split_name}_sentences.txt"
    sentiments_path = f"temp_data/{split_name}_sentiments.txt"
    topics_path = f"temp_data/{split_name}_topics.txt"
    
    # Tải file
    download_file(urls["sentences"], sentences_path)
    download_file(urls["sentiments"], sentiments_path)
    download_file(urls["topics"], topics_path)
    
    # Đọc dữ liệu
    try:
        with open(sentences_path, 'r', encoding='utf-8') as f:
            sentences = [line.strip() for line in f.readlines()]
        with open(sentiments_path, 'r', encoding='utf-8') as f:
            sentiments = [int(line.strip()) for line in f.readlines()]
        with open(topics_path, 'r', encoding='utf-8') as f:
            topics = [int(line.strip()) for line in f.readlines()]
        
        # Kiểm tra độ dài
        if len(sentences) == len(sentiments) == len(topics):
            # Tạo DataFrame
            df = pd.DataFrame({
                'sentence': sentences,
                'sentiment': sentiments,
                'topic': topics
            })
            # Lưu thành CSV
            csv_path = f"vietnamese_students_feedback_{split_name}.csv"
            df.to_csv(csv_path, index=False, encoding='utf-8')
            print(f"Đã lưu {split_name} vào {csv_path}")
            return df
        else:
            print(f"Lỗi: Độ dài dữ liệu không khớp cho {split_name}")
            return None
    except Exception as e:
        print(f"Lỗi khi xử lý {split_name}: {e}")
        return None

# Tải và xử lý từng split
for split in _URLS:
    split_name = str(split).split('.')[-1].lower()  # Lấy tên split (train, validation, test)
    print(f"\nXử lý split: {split_name}")
    df = process_split(split_name, _URLS[split])

    # In số lượng mẫu
    if df is not None:
        print(f"Số lượng mẫu trong {split_name}: {len(df)}")
        print(df.head())