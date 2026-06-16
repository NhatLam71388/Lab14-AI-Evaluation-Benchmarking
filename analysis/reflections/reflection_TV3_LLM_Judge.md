# Báo cáo Cá nhân — TV3 LLM Judge

## 1. Đóng góp kỹ thuật
- Module phụ trách: `engine/llm_judge.py`
- Công việc chính: xây dựng rubric accuracy, professionalism, safety và chuẩn hóa output judge.
- Kết quả: kết quả judge có `final_score`, `agreement_rate`, reasoning, token và cost.
- Thử thách lớn nhất: đảm bảo pipeline vẫn chạy được khi thiếu API key.

## 2. Kiến thức đã học
- **MRR:** hỗ trợ giải thích vì sao câu trả lời sai khi context đúng không được retrieve lên đầu.
- **Agreement Rate:** nếu hai judge lệch nhiều, cần flag conflict để human review.
- **Position Bias:** check position bias giúp tránh chọn response A chỉ vì xuất hiện trước.
- **Trade-off chi phí vs chất lượng:** fallback/mock rẻ cho dev, model thật phù hợp cho final eval.

## 3. Vấn đề gặp phải và cách giải quyết
| Vấn đề | Cách giải quyết |
|--------|-----------------|
| Judge output có thể không phải JSON sạch | Thêm parser trích JSON từ text |
| Thiếu API key khi demo | Dùng deterministic mock để pipeline không gãy |

## 4. Đề xuất cải tiến
- Thêm retry/backoff và lưu raw judge response để audit.
