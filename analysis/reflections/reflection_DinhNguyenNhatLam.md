# Reflection cá nhân — Đinh Nguyễn Nhật Lâm (2A202600851)
**Mission phụ trách:** Toàn bộ pipeline — Data Engineering, AI-Backend, DevOps/Analyst (bài làm cá nhân)

---

## 1. Đóng góp kỹ thuật (Engineering Contribution)

Tôi tự xây dựng và vận hành toàn bộ Evaluation Factory từ đầu đến cuối. Các module chính:

### Tầng Data & Retrieval
- **`data/corpus.py`:** Thiết kế knowledge base 6 chủ đề (ACC, ORD, REF, PAY, SEC, TEC) với 22 chunk, mỗi chunk có ID ổn định làm Ground Truth cho Hit Rate/MRR.
- **`data/synthetic_gen.py`:** Triển khai SDG pipeline — gọi LLM song song theo batch (5 chunk/lần) để sinh 3 cặp QA/chunk, có **fallback template** đảm bảo luôn đạt tối thiểu 1 case/chunk kể cả khi LLM lỗi. Tổng 69 case (63 grounded + 6 red-team).
- **`agent/retriever.py`:** Xây dựng tầng retrieval hai chế độ: Cohere embedding → Qdrant vector search → (tuỳ chọn) Cohere rerank; **fallback lexical TF-IDF** khi provider mất kết nối. Circuit breaker tự tắt Cohere ngay sau lỗi đầu tiên, ngăn retry lãng phí.

### Tầng Evaluation Engine
- **`engine/retrieval_eval.py`:** Triển khai `calculate_hit_rate` và `calculate_mrr` theo đúng định nghĩa IR; `RagEvaluator.score` tích hợp cả retrieval metrics và faithfulness/relevancy qua cosine embedding (fallback token-overlap).
- **`engine/llm_judge.py`:** `MultiModelJudge` gọi **2 judge khác họ song song** (`asyncio.gather`) rồi kiểm tra xung đột; chỉ "leo thang" gọi tiebreaker Gemini khi `|A − B| > 1`. Triển khai `cohen_kappa` từ công thức `(Po − Pe)/(1 − Pe)` và `check_position_bias` bằng cách đảo cặp (A,B)/(B,A).
- **`engine/providers.py`:** `CostTracker` theo dõi token + chi phí theo nhãn; `_Slot` rate-limiter bất đồng bộ (semaphore concurrency + interval giãn cách); retry backoff mũ cho lỗi tạm thời.

### Tầng Runner & Regression
- **`engine/runner.py`:** `BenchmarkRunner.run_all` xử lý song song theo batch, cô lập lỗi từng case bằng try/except để không làm sập benchmark.
- **`main.py`:** Orchestrate V1 vs V2, tính đầy đủ chỉ số tổng hợp, `release_gate` tự động APPROVE/BLOCK theo ngưỡng quality/cost/latency, đề xuất giảm ~30% chi phí eval.

**Kết quả benchmark (BENCH_LIMIT=20, chạy 2026-06-16):**
- V1 avg\_score: 3.775 | V2 avg\_score: 3.475
- Hit Rate = 1.00 | MRR = 1.00 | Cohen's Kappa V2 = 0.28
- Release Gate: **BLOCK** (V2 giảm 0.3 điểm so V1 — do prompt grounded quá cứng kích hoạt over-refusal)

---

## 2. Technical Depth

### 2.1. MRR (Mean Reciprocal Rank)

MRR là thước đo **chất lượng xếp hạng** của Retriever, bổ sung cho Hit Rate nhị phân.
Công thức: `MRR = (1/n) * Σ (1/rank_i)`, trong đó `rank_i` là vị trí (1-indexed) của tài liệu đúng đầu tiên trong danh sách kết quả của truy vấn thứ `i`.

- Nếu tài liệu đúng ở hạng 1 → đóng góp 1.0; hạng 2 → 0.5; hạng 3 → 0.33; không tìm thấy → 0.
- **Sự khác biệt so với Hit Rate@k:** Hit Rate chỉ hỏi "có trúng trong top-k không?" (0/1), còn MRR **thưởng thêm cho việc xếp tài liệu đúng lên cao hơn** → phản ánh trải nghiệm người dùng thực tế (người dùng thường chỉ đọc kết quả đầu).
- Trong lab: `engine/retrieval_eval.py::calculate_mrr`. MRR = 1.0 nghĩa là chunk đúng **luôn ở hạng 1** — dù chạy qua lexical fallback, query rõ nghĩa đủ để tìm đúng chunk ngay.

### 2.2. Cohen's Kappa

Cohen's Kappa đo mức đồng thuận giữa 2 rater **sau khi loại trừ đồng thuận do may rủi**:

```
κ = (Po − Pe) / (1 − Pe)
```

- `Po` = tỉ lệ case 2 judge chấm cùng điểm (observed agreement)
- `Pe` = tỉ lệ trùng kỳ vọng nếu cả hai chấm ngẫu nhiên theo phân phối của họ
- Thang: `<0.2` slight, `0.2–0.4` fair, `0.4–0.6` moderate, `0.6–0.8` substantial, `>0.8` near-perfect

**Tại sao dùng Kappa thay vì chỉ nhìn Agreement Rate?** Hai judge có thể đồng thuận 70% đơn giản vì cả hai hay chấm điểm 3 (kỳ vọng ngẫu nhiên cao). Kappa điều chỉnh điều này: κ = 0.28 trong lab ("fair") cho thấy mức đồng thuận *thực sự* giữa Llama-70B và gpt-oss-120B thấp hơn con số 78.8% agreement thoạt nhìn — cần calibrate rubric bằng anchor examples.

### 2.3. Position Bias

LLM khi được yêu cầu so sánh hai câu trả lời thường có xu hướng chọn câu trả lời ở **vị trí nhất định** (thường là "first") bất kể nội dung — đây là **position bias**.

**Cách phát hiện trong lab:** Gửi judge cặp `(A, B)`, ghi nhận winner → gửi cặp `(B, A)` (đảo vị trí), ghi nhận winner. Nếu judge chọn "first" cả hai lần dù nội dung đã đổi chỗ → có position bias.

Kết quả lab: `positional_bias = False`, `consistent = True`, cả hai lần đều là "tie" — judge không thiên vị vị trí, nhất quán giữa hai lượt.

**Khắc phục (thiết kế của lab):** Dùng rubric chấm điểm tuyệt đối (1–5 per tiêu chí) thay vì so sánh tương đối "A hay B tốt hơn?" → loại bỏ nguyên nhân gốc của position bias.

### 2.4. Trade-off Chi phí ↔ Chất lượng

| Phương án | Chi phí | Chất lượng | Latency |
|-----------|---------|------------|---------|
| V1: 8B, no-rerank, prompt lỏng | $0.000373/eval | avg 3.775 | 3.4s |
| V2: 70B, rerank, prompt grounded | $0.000349/eval | avg 3.475 | 7.5s |
| Cascading judge (đề xuất) | −30% vs V2 | ≈ V2 | ≈ V2 |

**Quan sát thú vị:** V2 thực ra *rẻ hơn* V1 ($0.000349 < $0.000373/eval) vì dù dùng model 70B, prompt V2 ngắn gọn hơn (ít token completion) và không có token bịa thêm. Nhưng V2 *chậm hơn* 2.2x (7.5s vs 3.4s) do model lớn hơn.

**Đề xuất giảm 30%:** 60% case có agreement ≥ 0.75 (2 judge đồng thuận cao) — có thể chỉ chạy Judge A (Llama-70B) và bỏ qua Judge B cho những case này. Chỉ "leo thang" khi judge A cho điểm borderline (2–4) hoặc tự tin thấp. Kết hợp cache embedding cho query trùng. Ước lượng tiết kiệm 30% chi phí judge mà không giảm độ chính xác đáng kể.

---

## 3. Problem Solving (vấn đề thật đã gặp & cách giải)

### 3.1. Cohere trial bị rate-limit giữa buổi
**Triệu chứng:** Mọi embedding call bị `TooManyRequests` → toàn bộ vector search lỗi → benchmark sập giữa chừng.
**Giải pháp:** Hai lớp phòng thủ:
1. **Circuit breaker** (`_disabled_providers`): lỗi 1 lần → đánh dấu "cohere disabled" cả phiên → các call sau fallback ngay, không retry vào provider đã chết.
2. **Fallback lexical (TF-IDF)**: retriever tự chuyển sang cosine TF-IDF trong bộ nhớ, pipeline chạy đến cuối. Đây là thiết kế "graceful degradation" — chất lượng giảm nhẹ nhưng benchmark hoàn tất.

### 3.2. Tiebreaker OpenRouter gây treo
**Triệu chứng:** Ban đầu dùng OpenRouter free làm tiebreaker; mỗi request mất ~164s + sau đó 429 → benchmark không thể kết thúc trong thời gian cho phép.
**Giải pháp:** Chuyển tiebreaker sang Gemini API (Google AI Studio, free 10 RPM) với rate-limiter riêng (concurrency=1, interval=4s). Cascading chỉ gọi tiebreaker khi xung đột (8/20 case = 40%) → tổng lần gọi Gemini ít, 10 RPM đủ xử lý.

### 3.3. Release Gate BLOCK khi V2 lẽ ra tốt hơn
**Triệu chứng:** V2 (model mạnh hơn, prompt grounded) bị BLOCK vì avg_score thấp hơn V1 0.3 điểm — kết quả phản trực giác.
**Phân tích root cause:**
- Prompt V2 có quy tắc "nếu không có thông tin trong ngữ cảnh, nói không biết".
- Một số case false-premise: câu hỏi chứa tiền đề sai (vd: "hàng final-sale *có thể* đổi trả vì sao?") — ngữ cảnh REF-1 có thông tin *phủ định* tiền đề nhưng không có thông tin *khẳng định*.
- Agent V2 diễn giải "không có thông tin khẳng định" = từ chối → over-refusal, điểm thấp.
- Agent V1 prompt lỏng nên đoán bừa đúng hơn trong trường hợp này.
**Bài học:** Threshold release gate cần được điều chỉnh theo bối cảnh; khi V2 thay đổi *hành vi* (không chỉ *chất lượng*), cần kiểm tra riêng từng category lỗi thay vì chỉ nhìn avg_score tổng.

---

## 4. Bài học rút ra

- **Fallback/circuit breaker không phải "nice to have" mà là first-class requirement:** Pipeline eval phụ thuộc nhiều API bên ngoài (Cohere, Groq, Gemini). Khi một provider chết, hệ thống không được sập — phải degradation gracefully. Thiết kế phòng thủ ngay từ đầu tiết kiệm nhiều giờ debug.

- **Avg_score một mình không đủ để đưa ra quyết định:** Trong lab này, V2 bị BLOCK không phải vì thật sự tệ hơn V1, mà vì hành vi khác (over-refusal). Phải đọc kết quả theo *category* (red-team vs grounded, false-premise vs grounded) mới hiểu đúng nguyên nhân. Đây chính xác là lý do cần Failure Clustering + 5 Whys.

- **Cohen's Kappa phơi bày giới hạn của agreement rate:** 78.8% agreement nghe có vẻ tốt, nhưng κ = 0.28 ("fair") cho thấy hai judge thực ra đang đánh giá theo thước đo khác nhau — rubric cần anchor examples cụ thể (điểm 1/3/5 trông như thế nào?) để kéo κ lên mức "substantial" (>0.6).

- **Async + batching là bắt buộc ở free tier:** Chạy tuần tự 20 case × 2 version × 2 judge = 80 API call tuần tự → ước tính >30 phút. Với `asyncio.gather` theo batch, thực tế ~319s (5.3 phút) cho cả V1+V2. Đây là sự khác biệt giữa "benchmark dùng được" và "benchmark không ai dùng".
