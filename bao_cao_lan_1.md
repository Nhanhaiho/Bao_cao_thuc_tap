# 📊 Báo cáo dự án RAG FPT — Lần 1

## 🟢 Tổng quan giai đoạn đầu

Dự án sử dụng kiến trúc Retrieval-Augmented Generation (RAG) để xây dựng chatbot tuyển sinh cho Trường Đại học FPT. Giai đoạn đầu đã hoàn thiện pipeline cơ bản gồm:

- Tiền xử lý và nhúng dữ liệu nội bộ
- Truy xuất ngữ cảnh từ vector DB
- Rerank bằng CrossEncoder
- Sinh câu trả lời bằng mô hình vit5-base đã fine-tune
- Giao diện Gradio đơn giản

---

## 📁 Tổ chức dữ liệu

Dữ liệu được lưu trong thư mục `data/`, gồm các file `.txt`, `.pdf`, `.csv` được phân loại theo thư mục con (ví dụ: `data/tuyensinh`, `data/campus`, v.v.).

Các file được xử lý và chuyển thành các đoạn văn bản nhỏ để đưa vào vector DB.

---

## 🧩 1. Tiền xử lý & tạo vector DB (`pre_vector_db.py`)

- Đọc dữ liệu từ thư mục `data/`
- Chuẩn hóa văn bản bằng Unicode NFC
- Tách văn bản thành các đoạn nhỏ (chunk)
- Nhúng bằng mô hình `BAAI/bge-m3`
- Lưu vào Chroma DB tại `vector_db/fpt_data`

```python
# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},  
    encode_kwargs={"batch_size": 4}
)

# Chia nhỏ văn bản
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_documents(docs)

# Tạo và lưu vector DB
persist_dir = "vector_db/fpt_data"
db = Chroma.from_documents(chunks, embeddings, persist_directory=persist_dir)
db.persist()
print(f"✅ Vector DB đã lưu tại: {persist_dir} với {len(chunks)} đoạn văn 
```

---

## 🧩 2. Truy xuất & rerank (`query_vector_db.py`)

- Truy vấn vector DB bằng similarity_search
- Rerank kết quả bằng BAAI/bge-reranker-large
- Trả về top_k đoạn có điểm cao nhất

```python
def retrieve_context(query, top_k_retrieve=10, top_k_rerank=3):
    docs = db.similarity_search(query, k=top_k_retrieve)
    pairs = [[query, d.page_content] for d in docs]
    scores = reranker.predict(pairs)
    reranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    best_docs = [doc for doc, score in reranked[:top_k_rerank]]
    best_scores = [score for _, score in reranked[:top_k_rerank]]
    context = "\n\n".join([
        f"[Đoạn {i+1} | điểm {best_scores[i]:.2f}]\n{best_docs[i].page_content}"
        for i in range(len(best_docs))
    ])
    return context, best_scores, best_docs
```

---

## 🧩 3. Sinh câu trả lời bằng LLM (`query_vector_llm.py`)
- Dùng mô hình VietAI/vit5-base đã fine-tune bằng LoRA
- Nhận query và context để sinh câu trả lời

```python
def ask_bot(query, context):
    prompt = f"""
    Bạn là trợ lý AI của Trường Đại học FPT. Chỉ trả lời dựa trên thông tin bên dưới.

    Thông tin liên quan:
    {context}

    Câu hỏi:
    {query}
    """
    inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        num_beams=4,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
```

---

## 🧩 4. Kiểm thử pipline (`main.py`)
- Nhập câu hỏi từ người dùng
- Truy xuất ngữ cảnh
- Gọi mô hình để sinh câu trả lời

```python
query = input("🔍 Nhập câu hỏi: ").strip()
context, scores, best_docs = retrieve_context(query)
top_doc = best_docs[0]
answer = ask_bot(query, context=top_doc.page_content)
```

---

## 🧩 5. Giao diện người dùng (`chatbot_gradio.py`)
- Giao diện Gradio đơn giản
- Gọi lại pipeline truy vấn và sinh câu trả lời

```python
def chat(query):
    context, scores, best_docs = retrieve_context(query)
    top_doc = best_docs[0]
    answer = ask_bot(query, context=top_doc.page_content)
    return answer
```

---

## ⚠️ Hạn chế ở giai đoạn này

| Vấn đề                  | Mô tả                                                                 |
|-------------------------|----------------------------------------------------------------------|
| Chỉ dùng `top_doc`      | Dễ thiếu thông tin nếu câu trả lời nằm ở nhiều đoạn                 |
| Prompt viết trực tiếp   | Không tách riêng, khó kiểm thử                                       |
| Không có phân đoạn rõ   | Mô hình dễ bị lẫn lộn khi context dài                                |
| Không có class tổng hợp | Khó mở rộng sang API hoặc nhiều giao diện                            |
| Không có kiểm thử riêng | Khó debug từng phần                                                  |

---

## 🟡 Tổng quan giai đoạn 2

Sau khi hoàn thiện pipeline cơ bản ở Giai đoạn 1, nhóm đã tiến hành cập nhật hệ thống để tăng độ chính xác, khả năng mở rộng và kiểm thử. Giai đoạn này tập trung vào:

- Cập nhật mô hình embedding và rerank
- Gộp nhiều đoạn ngữ cảnh có cấu trúc
- Tách riêng hàm định dạng prompt
- Đóng gói pipeline thành class
- Viết script kiểm thử riêng
- Chuẩn hóa tổ chức mã nguồn

---

## 🧩 1. Cập nhật mô hình embedding & rerank

### ✅ Model Embedding mới

```python
embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-base",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"batch_size": 2}
)
```
→ Mô hình multilingual-e5-base cho phép xử lý ngôn ngữ đa dạng hơn, cải thiện độ khớp ngữ nghĩa.

### ✅ Model Rerank 

```python
reranker = CrossEncoder("BAAI/bge-reranker-base")
```
→ Phiên bản base nhẹ hơn, nhanh hơn, vẫn đảm bảo độ chính xác cao.

---

## 🧩 2. Tách hàm định dạng ngữ cảnh & prompt (`utils_prompt.py`)

### ✅ Hàm định dạng ngữ cảnh

```python
def build_structured_context(best_docs, scores, max_docs=None):
    if max_docs is not None:
        best_docs = best_docs[:max_docs]
        scores = scores[:max_docs]

    context_parts = []
    for i, (doc, score) in enumerate(zip(best_docs, scores)):
        part = f"[Đoạn {i + 1} | điểm {score:.2f}]\n{doc.page_content}"
        context_parts.append(part)

    structured_context = "\n\n".join(context_parts)
    return structured_context
```
→ Giúp mô hình phân biệt rõ từng đoạn, tránh lẫn lộn thông tin.

### ✅ Hàm định dạng prompt

```python
def build_prompt(query, context):
    return f"""
    Bạn là trợ lý AI của Trường Đại học FPT. Chỉ trả lời nếu thông tin có trong ngữ cảnh bên dưới. Không suy đoán.

    Ngữ cảnh:
    {context}

    Câu hỏi:
    {query}
    """
```
→ Tách riêng prompt giúp dễ kiểm thử, tái sử dụng ở nhiều nơi.


## 🧩 3. Kiểm thử riêng (`test_prompt.py`)

```python
query = "Thông tin tuyển sinh FPT Đà Nẵng"
context, scores, best_docs = retrieve_context(query)

structured = build_structured_context(best_docs, scores)
prompt = build_prompt(query, structured)

print("📚 Ngữ cảnh có cấu trúc:\n", structured)
print("\n🧠 Prompt đầy đủ:\n", prompt)
```
→ Cho phép kiểm tra định dạng ngữ cảnh và prompt mà không cần chạy cả pipeline.

## 🧩 4. Gói pipeline thành class (`bot.py`)

```python
class FPTAdmissionsBot:
    def __init__(self, top_k=3):
        self.top_k = top_k

    def answer(self, query):
        context, scores, best_docs = retrieve_context(query)
        structured = build_structured_context(best_docs, scores, max_docs=self.top_k)
        prompt = build_prompt(query, structured)
        return ask_bot(query, context=structured)
```
→ Giúp tái sử dụng dễ dàng ở Gradio, API, CLI.

## 🧩 5. Giao diện Gradio mới (`chatbot_gradio.py`)

```python
bot = FPTAdmissionsBot(top_k=3)

def chat(query):
    answer = bot.answer(query)
    return answer
```
→ Gọi class bot trực tiếp, giúp giao diện gọn gàng, dễ bảo trì.

---

## 📈 Lợi ích sau cập nhật

| Cải tiến kỹ thuật             | Lợi ích cụ thể                                                  |
|------------------------------|------------------------------------------------------------------|
| Đổi mô hình embedding        | Tăng độ khớp ngữ nghĩa, hỗ trợ đa ngôn ngữ tốt hơn              |
| Đổi mô hình rerank           | Tối ưu tốc độ xử lý, giảm tài nguyên, vẫn giữ độ chính xác cao  |
| Gộp ngữ cảnh có cấu trúc     | Giảm nhiễu, tăng độ rõ ràng, giúp mô hình hiểu đúng từng đoạn   |
| Tách hàm định dạng prompt    | Dễ kiểm thử, dễ tái sử dụng ở nhiều nơi                         |
| Đóng gói pipeline thành class| Dễ mở rộng sang API, giao diện khác, tăng tính module hóa       |
| Viết script test riêng       | Kiểm thử nhanh từng phần, không cần chạy toàn bộ hệ thống       |

---

## 📊 So sánh tổng thể giữa hai giai đoạn

| Tiêu chí                    | Giai đoạn 1                          | Giai đoạn 2                              |
|----------------------------|--------------------------------------|------------------------------------------|
| Mô hình embedding          | `BAAI/bge-m3`                        | `intfloat/multilingual-e5-base`          |
| Mô hình rerank             | `bge-reranker-large`                | `bge-reranker-base`                      |
| Truy vấn ngữ cảnh          | Chỉ dùng `top_doc`                  | Dùng `top_k` có cấu trúc rõ ràng         |
| Prompt                     | Viết trực tiếp trong `ask_bot()`    | Tách riêng hàm `build_prompt()`          |
| Tổ chức mã nguồn           | Gộp chung, ít module hóa            | Module hóa rõ ràng, dễ bảo trì           |
| Giao diện Gradio           | Gọi hàm trực tiếp                   | Gọi class `FPTAdmissionsBot`             |
| Kiểm thử                   | Không có kiểm thử riêng             | Có file `test_prompt.py` kiểm thử độc lập|
| Khả năng mở rộng           | Khó triển khai API/UI               | Dễ tích hợp đa nền tảng                  |

