# Báo cáo Cá nhân — TV2 RAG & Retrieval

## 1. Đóng góp kỹ thuật
- Module phụ trách: `agent/main_agent.py`, `engine/retrieval_eval.py`
- Công việc chính: thêm local RAG retriever, trả về `retrieved_ids`, tính Hit Rate và MRR thật từ từng case.
- Kết quả: benchmark đạt Hit Rate 0.818 và MRR 0.764 trên 55 cases.
- Thử thách lớn nhất: xử lý câu hỏi adversarial/out-of-context mà vẫn không hallucinate.

## 2. Kiến thức đã học
- **MRR:** quan trọng vì retrieval đúng nhưng nằm quá thấp vẫn làm generation dễ sai.
- **Agreement Rate:** giúp kiểm tra judge có ổn định khi đánh giá output của agent hay không.
- **Position Bias:** cần đảo thứ tự câu trả lời khi làm pairwise judge để phát hiện thiên vị.
- **Trade-off chi phí vs chất lượng:** local retrieval rẻ và nhanh, nhưng kém semantic retrieval ở hard cases.

## 3. Vấn đề gặp phải và cách giải quyết
| Vấn đề | Cách giải quyết |
|--------|-----------------|
| Query lexical miss ở câu hard | Thêm safety fallback và đề xuất query expansion |
| `evaluate_batch()` ban đầu hardcode | Thay bằng tính toán từ `expected_retrieval_ids` và `retrieved_ids` |

## 4. Đề xuất cải tiến
- Dùng embedding vector DB và reranker để tăng Hit Rate cho câu hỏi diễn đạt gián tiếp.
