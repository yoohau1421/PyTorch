# 🔍 Image Similarity Search API

API tìm kiếm ảnh tương tự sử dụng CLIP model và FAISS vector database để thực hiện reverse image search cho sản phẩm.

## ✨ Tính năng

- **Indexing**: Thêm ảnh sản phẩm vào database với ID tương ứng
- **Search**: Tìm kiếm các sản phẩm tương tự bằng cách upload ảnh
- **Fast Retrieval**: Sử dụng FAISS để tìm kiếm vector nhanh chóng
- **CLIP Model**: Sử dụng OpenAI CLIP ViT-L-14 để mã hóa ảnh thành vector

## 🛠️ Công nghệ sử dụng

- **FastAPI**: Web framework hiệu suất cao
- **PyTorch**: Deep learning framework
- **OpenCLIP**: CLIP model implementation
- **FAISS**: Vector similarity search
- **PIL**: Image processing

## 📋 Yêu cầu hệ thống

- Python 3.8+
- CUDA (optional, để sử dụng GPU)

## 🚀 Cài đặt

1. Clone repository:

```bash
git clone <repository-url>
cd PyTorch
```

2. Cài đặt dependencies:

```bash
pip install -r requirements.txt
```

3. Nếu bạn có GPU NVIDIA, cài đặt CUDA-enabled PyTorch:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 💻 Sử dụng

### Khởi chạy server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Server sẽ chạy tại: `http://localhost:8000`

### API Documentation

Sau khi khởi chạy server, truy cập:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 📡 API Endpoints

### 1. Health Check

```http
GET /
```

Kiểm tra trạng thái server và số lượng vector đã index.

**Response:**

```json
{
  "status": "ok",
  "total_vectors": 100
}
```

### 2. Add Image to Index

```http
POST /index/add
```

Thêm ảnh sản phẩm vào FAISS index với ID tương ứng.

**Parameters:**

- `file` (file): File ảnh (JPG, PNG, ...)
- `product_id` (int): ID của sản phẩm

**Example (cURL):**

```bash
curl -X POST "http://localhost:8000/index/add" \
  -F "file=@product_image.jpg" \
  -F "product_id=12345"
```

**Response:**

```json
{
  "product_id": 12345,
  "vector_dim": 768,
  "total_vectors": 101
}
```

### 3. Search Similar Images

```http
POST /search/image
```

Tìm kiếm các sản phẩm có ảnh tương tự.

**Parameters:**

- `file` (file): File ảnh để tìm kiếm
- `top_k` (int, optional): Số kết quả trả về (default: 3)

**Example (cURL):**

```bash
curl -X POST "http://localhost:8000/search/image" \
  -F "file=@search_image.jpg" \
  -F "top_k=5"
```

**Response:**

```json
{
  "total_vectors": 101,
  "threshold": 0.8,
  "results": [
    {
      "product_id": 12345,
      "score": 0.95
    },
    {
      "product_id": 67890,
      "score": 0.87
    }
  ]
}
```

## ⚙️ Cấu hình

Các tham số có thể điều chỉnh trong `main.py`:

- `SCORE_THRESHOLD` (default: 0.8): Ngưỡng điểm tương đồng tối thiểu
- `INDEX_PATH` (default: "products.index"): Đường dẫn lưu FAISS index
- `model`: Có thể thay đổi CLIP model (ViT-L-14, ViT-B-32, ...)

## 📊 Workflow

1. **Indexing Phase**:

   - Upload ảnh sản phẩm + product_id
   - CLIP encode ảnh thành vector 768-dim
   - Lưu vector vào FAISS index với ID tương ứng
   - Persist index vào file `products.index`

2. **Search Phase**:
   - Upload ảnh query
   - CLIP encode ảnh query thành vector
   - FAISS tìm kiếm k-nearest neighbors
   - Lọc kết quả theo threshold
   - Trả về top-k sản phẩm tương tự nhất

## 🗂️ File Structure

```
PyTorch/
├── main.py              # FastAPI application
├── requirements.txt     # Python dependencies
├── products.index       # FAISS index file (auto-generated)
└── README.md           # Documentation
```

## 🔧 Troubleshooting

### Lỗi CUDA out of memory

- Giảm batch size hoặc sử dụng CPU:

```python
device = "cpu"
```

### Index bị reset sau khi restart

- File `products.index` sẽ tự động được lưu và load lại khi khởi động

### Không tìm thấy kết quả

- Giảm `SCORE_THRESHOLD` (ví dụ: 0.6-0.7)
- Tăng `top_k` parameter

## 📝 License

MIT License

## 👥 Author

WebSales Team

## 🤝 Contributing

Contributions, issues và feature requests đều được hoan nghênh!
