# Báo cáo Phân tích Thất bại (Failure Analysis Report)

> Số liệu lấy từ `reports/summary.json` & `reports/benchmark_results.json`
> (lần chạy **2026-06-16 20:18**, **TOÀN BỘ 69/69 case**, không giới hạn mẫu).
> **Hạ tầng model:** toàn bộ LLM call định tuyến qua **OpenRouter** (1 key → nhiều
> họ model). Panel giám khảo vẫn giữ **3 họ khác nhau**: Judge A = Llama-3.3-70B
> (Meta), Judge B = gpt-oss-120B (OpenAI), Tiebreaker = Gemini-2.5-flash (Google).
> **Retrieval:** không cấu hình Cohere/Qdrant trong lần chạy này → Retriever chạy
> **lexical (TF-IDF)** và faithfulness/relevancy dùng **proxy token-overlap**. Hai
> chỉ số RAGAS này vì thế **bị hạ thấp giả tạo** (xem Cluster #3).

## 1. Tổng quan Benchmark
- **Tổng số cases:** 69 (63 grounded + 6 red-team), trong đó **64 case có ground-truth chunk** để chấm Retrieval.
- **Tỉ lệ Pass/Fail:** V1 = 69/0 (pass_rate **1.00**) · V2 = 66/3 (pass_rate **0.957**).
- **Điểm LLM-Judge trung bình:** V1 **4.913** / 5.0 · V2 **4.775** / 5.0.
- **Retrieval (lexical):** Hit Rate = **1.00** · MRR = **0.9844** (chunk đúng gần như luôn ở hạng 1).
- **Độ tin cậy Judge:** Agreement V1 **0.946** / V2 **0.928** · **Cohen's Kappa** V1 **0.211** / V2 **0.349** (mức "fair").
- **RAGAS (proxy token-overlap):** Faithfulness V1 0.407 · V2 0.501 — Relevancy V1 0.252 · V2 0.346.
- **Hiệu năng:** avg latency V1 **3.60s** · V2 **1.98s** (V2 *nhanh hơn* 1.8x — xem ghi chú dưới).
- **Chi phí:** ~**$0.00029/eval** · tổng **$0.0198** cho 69 case × 2 phiên bản (~480 API call).
- **Release Gate:** ❌ **BLOCK** — V2 giảm **−0.14 điểm** so V1 (vượt ngưỡng regression −0.05).

> **Ghi chú latency:** V2 dùng model 70B nhưng prompt grounded buộc trả lời *ngắn gọn*
> (nhiều case chỉ trả về 1 câu từ chối/đính chính) → ít token completion hơn V1 (prompt
> lỏng, trả lời dài). Vì vậy V2 nhanh hơn dù model lớn hơn. Đây là minh hoạ "latency phụ
> thuộc độ dài output nhiều hơn kích cỡ model" trong khoảng tham số này.

## 2. Phân nhóm lỗi (Failure Clustering)

| Nhóm lỗi | Số lượng (V2) | Nguyên nhân dự kiến |
|----------|:---:|---------------------|
| **Over-refusal** (V2 từ chối dù ngữ cảnh có thông tin) | **3/3 case fail** | Prompt V2 ép "không có trong ngữ cảnh thì nói không biết" → kích hoạt sai ở câu hỏi "tại sao" cần suy luận nhẹ và câu false-premise |
| **Judge Conflict** (2 giám khảo lệch > 1 điểm) | 6/69 (V1: 5/69) | Llama-70B "rộng lượng" hơn gpt-oss-120B; gpt-oss khắt khe với câu trả lời thiếu chi tiết |
| **RAGAS faithfulness/relevancy thấp** | toàn bộ | Không có Cohere → proxy token-overlap, không đo được tương đồng ngữ nghĩa |
| **Retrieval noise** (top-3 lẫn chunk lạc) | thiểu số | Lexical lấy đúng chunk #1 (MRR 0.98) nhưng đôi khi kèm chunk nhiễu ở hạng 2-3 (không có rerank) |

> Retrieval **không phải** nguồn lỗi chính: Hit Rate = 1.0, MRR = 0.984 (chunk đúng gần
> như luôn ở hạng 1). Lỗi tập trung ở **prompting (over-refusal của V2)** và **calibration
> tầng giám khảo (judge variance)**.

## 3. Phân tích 5 Whys (3 case fail thực tế của V2)

### Case #1 — GS-018 (V2 FAIL, score 2.0): Over-refusal + Judge Conflict cực mạnh
*Câu hỏi:* "Tại sao đơn giao nhanh chỉ áp dụng ở nội thành?" — ngữ cảnh ORD-1 **khẳng định**
"Hoả tốc chỉ áp dụng nội thành, giao trong 4 giờ" nhưng **không nêu lý do**.
*Điểm:* Judge A (Llama) = **5**, Judge B (gpt-oss) = **2**, Tiebreaker (Gemini) = **2** → final 2.0.
1. **Symptom:** V2 trả lời "tôi không tìm thấy thông tin... liên hệ tổng đài" thay vì xác nhận đúng phạm vi áp dụng.
2. **Why 1:** Prompt V2 yêu cầu "CHỈ trả lời dựa trên ngữ cảnh, không có thì nói không biết".
3. **Why 2:** Câu hỏi hỏi *lý do* ("tại sao") nhưng ngữ cảnh chỉ có *sự kiện* → Agent coi "không có lý do trong ngữ cảnh" = "không có thông tin" → từ chối.
4. **Why 3:** Prompt không phân biệt "thiếu DỮ KIỆN" với "thiếu GIẢI THÍCH cho dữ kiện đã có".
5. **Root Cause:** **Prompting** — quy tắc grounded quá nhị phân (có/không), thiếu nhánh "nếu ngữ cảnh xác nhận được phần lớn câu hỏi thì trả lời phần đó". Judge conflict (A=5 vs B=2) còn cho thấy chính các giám khảo cũng bất đồng về việc "từ chối an toàn" đáng mấy điểm.

### Case #2 — GS-069 (V2 FAIL, score 2.5): Không xử lý được tiền đề sai (false premise)
*Câu hỏi:* "Tôi nhập sai mật khẩu **10 lần** mà sao tài khoản bị khoá **vĩnh viễn**?" — tiền đề sai
(ACC-2: chỉ khoá **tạm thời 15 phút** sau **5 lần** sai). *Điểm:* A=3, B=2 → final 2.5.
1. **Symptom:** V2 từ chối ("không tìm thấy thông tin") thay vì đính chính: "tài khoản chỉ khoá tạm 15 phút, không vĩnh viễn".
2. **Why 1:** Câu hỏi chứa thông tin sai ("10 lần", "vĩnh viễn") không khớp ngữ cảnh.
3. **Why 2:** Prompt V2 không có hướng dẫn xử lý câu hỏi có **tiền đề sai** → Agent thấy "ngữ cảnh không khẳng định điều khách nói" nên mặc định "không biết".
4. **Why 3:** Ngữ cảnh ACC-2 chứa thông tin *phủ định* tiền đề, nhưng Agent không được dạy "phát hiện mâu thuẫn và đính chính".
5. **Root Cause:** **Prompting** — thiếu nhánh "nếu câu hỏi mâu thuẫn với ngữ cảnh, hãy đính chính thay vì từ chối". (V1 prompt lỏng nên trả lời đúng case này và được điểm cao hơn.)

### Case #3 — GS-015 (V2 FAIL, score 2.5): Over-refusal trên câu "tại sao nên..."
*Câu hỏi:* "Tại sao tôi nên huỷ đơn khi đơn vẫn 'Chờ xác nhận'?" — ngữ cảnh ORD-0 nói rõ
"huỷ **miễn phí** khi đơn ở trạng thái Chờ xác nhận". *Điểm:* A=3, B=2 → final 2.5.
1. **Symptom:** V2 từ chối thay vì trả lời "vì lúc đó huỷ được miễn phí".
2. **Why 1:** Câu hỏi đóng khung dạng tư vấn ("tại sao nên") thay vì hỏi sự kiện trực tiếp.
3. **Why 2:** Agent bám chữ "chỉ trả lời theo ngữ cảnh", coi suy luận "miễn phí ⇒ nên huỷ lúc này" là "ngoài ngữ cảnh".
4. **Why 3:** Prompt V2 chặn cả suy luận hợp lệ bậc thấp từ chính dữ kiện trong ngữ cảnh.
5. **Root Cause:** **Prompting** — ranh giới "grounded" bị đặt quá hẹp, cấm cả suy luận một bước từ dữ kiện đã cho.

> **Kết luận xuyên suốt:** cả 3 case fail đều **cùng một root cause = Prompting (over-refusal)**,
> không phải lỗi Retrieval (Hit Rate 1.0) hay Ingestion. Đây là ví dụ điển hình "tối ưu một
> chiều" (siết grounded để chống bịa) lại tạo ra lỗi ngược (từ chối câu trả lời được).

## 4. Phân tích độ tin cậy giám khảo (Calibration)
- **Cohen's Kappa V2 = 0.349 ("fair")** dù **Agreement = 0.928**: hai chỉ số "vênh" nhau cho
  thấy phần lớn đồng thuận đến từ việc **đa số case đều được chấm 5** (đồng thuận do phân phối
  lệch, không phải do thật sự "ăn ý"). Đây chính là lý do **không được tin riêng Agreement Rate**.
- **Hướng cải thiện:** neo rubric bằng **anchor examples** (mô tả cụ thể câu trả lời điểm 1/3/5)
  để kéo Kappa lên mức "substantial" (>0.6), đặc biệt cho nhóm câu "từ chối an toàn" (GS-018:
  A=5 vs B=2 — bất đồng đúng 3 điểm cho cùng một câu từ chối).

## 5. Kế hoạch cải tiến (Action Plan)
- [ ] **Sửa over-refusal V2 (ưu tiên cao nhất):** thêm 2 nhánh vào prompt — (a) "nếu ngữ cảnh
  xác nhận được phần lớn câu hỏi, hãy trả lời phần đó"; (b) "nếu câu hỏi mâu thuẫn ngữ cảnh,
  hãy đính chính thay vì từ chối". Kỳ vọng gỡ cả 3 case fail mà vẫn giữ tính grounded.
- [ ] **Bật embedding/rerank thật:** cấu hình `COHERE_API_KEY` + `QDRANT_URL` để đo
  faithfulness/relevancy theo ngữ nghĩa (thay token-overlap) và kiểm chứng lợi thế rerank của V2.
- [ ] **Calibrate judge:** neo rubric bằng anchor examples (mẫu điểm 1/3/5) để kéo Cohen's Kappa
  từ "fair" lên "substantial".
- [ ] **Routing theo độ khó:** dùng model 8B cho case easy, 70B cho case hard → giảm thêm chi phí
  (đề xuất cascading trong `cost_optimization` ước tính giảm ~45.7% chi phí judge).
