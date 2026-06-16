# Báo cáo Cá nhân — TV5 Runner & Cost

## 1. Đóng góp kỹ thuật
- Module phụ trách: `engine/runner.py`
- Công việc chính: thêm `asyncio.Semaphore`, chạy benchmark song song, đo latency, token và cost từng case.
- Kết quả: 55 cases chạy trong khoảng 0.045s ở chế độ local, cost ước tính 0.000710 USD.
- Thử thách lớn nhất: gom đủ output cho cả report, release gate và failure analysis.

## 2. Kiến thức đã học
- **MRR:** cần lưu per-case để phân tích case nào retrieval yếu.
- **Agreement Rate:** runner phải giữ output judge đầy đủ để tính metric tổng.
- **Position Bias:** runner có thể mở rộng để chạy pairwise bias check theo batch.
- **Trade-off chi phí vs chất lượng:** concurrency giúp nhanh hơn, nhưng với API thật cần giới hạn rate limit.

## 3. Vấn đề gặp phải và cách giải quyết
| Vấn đề | Cách giải quyết |
|--------|-----------------|
| Thiếu cost/token trong result | Tổng hợp từ metadata agent và judge |
| Cần tránh rate limit | Dùng semaphore giới hạn concurrent requests |

## 4. Đề xuất cải tiến
- Lưu thêm histogram latency và retry count cho từng provider.
