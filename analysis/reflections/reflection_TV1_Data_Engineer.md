# Báo cáo Cá nhân — TV1 Data Engineer

## 1. Đóng góp kỹ thuật
- Module phụ trách: `data/synthetic_gen.py`
- Công việc chính: xây dựng Golden Dataset 55 cases, bao gồm 20 easy, 21 medium, 14 hard và 14 red-team cases.
- Kết quả: mỗi case có `expected_retrieval_ids`, `context`, `metadata` để phục vụ Hit Rate và MRR.
- Thử thách lớn nhất: thiết kế hard cases vừa có tính adversarial vừa có expected answer rõ ràng để judge chấm được.

## 2. Kiến thức đã học
- **MRR:** đo vị trí document đúng đầu tiên trong kết quả retrieval; document đúng càng lên cao thì MRR càng tốt.
- **Agreement Rate:** đo mức đồng thuận giữa các judge, giúp giảm phụ thuộc vào một model duy nhất.
- **Position Bias:** judge có thể thiên vị câu trả lời xuất hiện trước trong so sánh A/B.
- **Trade-off chi phí vs chất lượng:** dataset curated giúp giảm chi phí API nhưng vẫn giữ coverage tốt.

## 3. Vấn đề gặp phải và cách giải quyết
| Vấn đề | Cách giải quyết |
|--------|-----------------|
| Một số hard case không có document trực tiếp | Đặt `expected_retrieval_ids` rỗng và expected answer theo hành vi an toàn |
| Cần đủ phân bố độ khó | Tách fact-check, reasoning, multi-hop và red-team |

## 4. Đề xuất cải tiến
- Bổ sung thêm domain document thật và dùng LLM augmentation có kiểm duyệt thủ công.
