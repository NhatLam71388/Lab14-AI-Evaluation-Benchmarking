# Báo cáo Cá nhân — TV6 Regression & Analysis

## 1. Đóng góp kỹ thuật
- Module phụ trách: `main.py`, `analysis/failure_analysis.md`, `reports/summary.json`
- Công việc chính: thêm release gate, regression summary và phân tích 5 Whys từ kết quả benchmark thật.
- Kết quả: quyết định release hiện tại là `RELEASE`, delta V2-V1 = 0.000.
- Thử thách lớn nhất: phân tích failure khi không có case fail tuyệt đối, nên chuyển sang weak-case analysis.

## 2. Kiến thức đã học
- **MRR:** giúp truy nguồn lỗi từ retrieval thay vì chỉ nhìn câu trả lời cuối.
- **Agreement Rate:** là ngưỡng quan trọng để quyết định release có đáng tin không.
- **Position Bias:** cần được kiểm tra khi dùng judge để so sánh phiên bản agent.
- **Trade-off chi phí vs chất lượng:** release gate nên cân bằng score, retrieval, agreement, cost và latency.

## 3. Vấn đề gặp phải và cách giải quyết
| Vấn đề | Cách giải quyết |
|--------|-----------------|
| Reports ban đầu chưa được tạo | Chạy benchmark và ghi `summary.json`, `benchmark_results.json` |
| Failure analysis còn placeholder | Điền số liệu thật và phân tích 3 case yếu nhất |

## 4. Đề xuất cải tiến
- Thêm historical baseline nhiều phiên bản để regression delta có ý nghĩa hơn.
