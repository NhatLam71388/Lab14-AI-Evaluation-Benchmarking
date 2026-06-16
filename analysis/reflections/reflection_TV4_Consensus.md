# Báo cáo Cá nhân — TV4 Consensus

## 1. Đóng góp kỹ thuật
- Module phụ trách: consensus logic trong `engine/llm_judge.py`
- Công việc chính: chạy hai judge song song, tính agreement, Cohen's Kappa, conflict rate và conservative resolution.
- Kết quả: benchmark hiện có Agreement Rate 1.000 và Cohen's Kappa 1.000.
- Thử thách lớn nhất: thiết kế logic conflict vừa đơn giản vừa ưu tiên safety.

## 2. Kiến thức đã học
- **MRR:** metric retrieval cần được đọc cùng judge score để phân biệt lỗi retrieval và lỗi generation.
- **Agreement Rate:** đo đồng thuận theo từng tiêu chí, không chỉ theo điểm tổng.
- **Position Bias:** nếu kết quả đổi khi đảo A/B, judge không đủ tin cậy cho release gate.
- **Trade-off chi phí vs chất lượng:** nhiều judge tăng độ tin cậy nhưng tăng chi phí eval.

## 3. Vấn đề gặp phải và cách giải quyết
| Vấn đề | Cách giải quyết |
|--------|-----------------|
| Hai judge có thể lệch điểm | Dùng `conflict` và resolution ưu tiên safety |
| Cần metric cấp dataset | Thêm `compute_consensus_metrics()` |

## 4. Đề xuất cải tiến
- Thêm tiebreaker judge chỉ cho conflict cases để tiết kiệm chi phí.
