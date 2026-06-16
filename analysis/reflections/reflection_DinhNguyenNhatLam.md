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
- **`engine/providers.py`:** `CostTracker` theo dõi token + chi phí theo nhãn; `_Slot` rate-limiter bất đồng bộ (semaphore concurrency + interval giãn cách); retry backoff mũ cho lỗi tạm thời. **Định tuyến qua OpenRouter** (1 key → nhiều họ model): khi môi trường chỉ có `OPENROUTER_API_KEY`, toàn bộ role tự remap sang OpenRouter mà vẫn giữ panel 3 họ model khác nhau (Meta + OpenAI + Google).

### Tầng Runner & Regression
- **`engine/runner.py`:** `BenchmarkRunner.run_all` xử lý song song theo batch, cô lập lỗi từng case bằng try/except để không làm sập benchmark.
- **`main.py`:** Orchestrate V1 vs V2, tính đầy đủ chỉ số tổng hợp, `release_gate` tự động APPROVE/BLOCK theo ngưỡng quality/cost/latency, đề xuất giảm ~30% chi phí eval.

**Kết quả benchmark (TOÀN BỘ 69 case, chạy 2026-06-16 20:18):**
- V1 avg\_score: **4.913** | V2 avg\_score: **4.775** | pass-rate V1 1.00 / V2 0.957
- Hit Rate = **1.00** | MRR = **0.984** (64 case có ground-truth) | Cohen's Kappa V1 0.211 / V2 0.349
- Agreement V1 0.946 / V2 0.928 | latency V1 3.60s / V2 1.98s | cost ≈ $0.00029/eval (tổng $0.0198)
- Release Gate: **BLOCK** (V2 giảm 0.14 điểm so V1 — cả 3 case fail của V2 đều là **over-refusal** do prompt grounded quá cứng)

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

**Tại sao dùng Kappa thay vì chỉ nhìn Agreement Rate?** Đây là điểm tôi thấy rõ nhất trong lab: V2 đạt Agreement Rate **0.928** (rất cao) nhưng Cohen's Kappa chỉ **0.349** ("fair"). Sự "vênh" này vì đa số case đều được chấm 5 → đồng thuận phần lớn đến từ *phân phối lệch* (cả hai đều hay chấm cao) chứ không phải hai judge thật sự "ăn ý". Kappa loại bỏ phần may rủi đó và phơi bày sự thật: panel cần calibrate rubric bằng anchor examples, nhất là cho nhóm câu "từ chối an toàn" (case GS-018: Judge A chấm 5, Judge B chấm 2 cho cùng một câu).

### 2.3. Position Bias

LLM khi được yêu cầu so sánh hai câu trả lời thường có xu hướng chọn câu trả lời ở **vị trí nhất định** (thường là "first") bất kể nội dung — đây là **position bias**.

**Cách phát hiện trong lab:** Gửi judge cặp `(A, B)`, ghi nhận winner → gửi cặp `(B, A)` (đảo vị trí), ghi nhận winner. Nếu judge chọn "first" cả hai lần dù nội dung đã đổi chỗ → có position bias.

Kết quả lab: `positional_bias = False`, `consistent = True` — cả hai lượt judge đều chọn cùng một câu trả lời (winner "A") bất kể nó đứng trước hay sau → judge phán theo *nội dung*, không thiên vị vị trí.

**Khắc phục (thiết kế của lab):** Dùng rubric chấm điểm tuyệt đối (1–5 per tiêu chí) thay vì so sánh tương đối "A hay B tốt hơn?" → loại bỏ nguyên nhân gốc của position bias.

### 2.4. Trade-off Chi phí ↔ Chất lượng

| Phương án | Chi phí/eval | Chất lượng (avg) | Latency |
|-----------|---------|------------|---------|
| V1: 8B, no-rerank, prompt lỏng | $0.000248 | 4.913 | 3.60s |
| V2: 70B, rerank, prompt grounded | $0.000287 | 4.775 | 1.98s |
| Cascading judge (đề xuất) | −45.7% chi phí judge | ≈ V2 | ≈ V2 |

**Quan sát phản trực giác (số liệu thật):** V2 dùng model 70B *lớn hơn* nhưng lại **nhanh hơn** V1 (1.98s vs 3.60s, ratio 0.55). Lý do: prompt grounded của V2 buộc trả lời *ngắn gọn* (nhiều case chỉ 1 câu), số token completion ít hơn hẳn V1 (prompt lỏng trả lời dài dòng). → Trong khoảng tham số này, **latency phụ thuộc độ dài output nhiều hơn kích cỡ model**. V2 chỉ đắt hơn V1 1.16x (chênh không đáng kể).

**Đề xuất giảm chi phí:** 91% case có agreement ≥ 0.75 (2 judge đồng thuận cao) — có thể chỉ chạy Judge A (Llama-70B) và bỏ qua Judge B cho những case này, chỉ "leo thang" khi Judge A cho điểm borderline (2–4). Kết hợp cache embedding cho query trùng. Module `cost_optimization` trong `main.py` ước tính tiết kiệm **~45.7%** chi phí judge mà gần như không giảm độ chính xác.

---

## 3. Problem Solving (vấn đề thật đã gặp & cách giải)

### 3.1. Gỡ phụ thuộc nhiều nhà cung cấp → định tuyến qua OpenRouter
**Vấn đề:** Free tier của Groq/Gemini/Cohere mỗi nơi một hạn mức (TPM/RPM) khác nhau, dễ 429 giữa buổi và làm benchmark treo.
**Giải pháp:** Thêm lớp định tuyến trong `providers.py`: khi môi trường chỉ có `OPENROUTER_API_KEY` thì tự remap toàn bộ role qua OpenRouter (gateway OpenAI-compatible). **Một key truy cập được nhiều họ model** → vẫn giữ panel 3 họ khác nhau (Meta Llama-70B + OpenAI gpt-oss-120B + Google Gemini-2.5-flash) mà không cần 3 nhà cung cấp riêng. Đây là thay đổi giúp pipeline chạy trọn vẹn 69 case trong 1 lần (480+ call) mà không 429.

### 3.2. gpt-oss-120B trả JSON rỗng (reasoning model nuốt token)
**Triệu chứng:** Judge B (gpt-oss-120B) thỉnh thoảng trả `content = None` khi `max_tokens` thấp.
**Truy nguyên:** gpt-oss là **reasoning model**, nó tiêu token vào "reasoning channel" trước khi xuất JSON; với `max_tokens=160` (cấu hình cũ), token cạn trước khi kịp in JSON điểm số → parser nhận chuỗi rỗng → judge mặc định về điểm 3 (sai lệch consensus).
**Giải pháp:** Nâng `max_tokens` của judge lên 320 trong `llm_judge.py` để chừa đủ chỗ cho cả reasoning lẫn JSON output. Sau khi sửa, Judge B trả JSON ổn định (agreement V2 đạt 0.928).

### 3.3. Circuit breaker + fallback lexical (giữ nguyên thiết kế phòng thủ)
**Vấn đề tiềm ẩn:** retrieval phụ thuộc Cohere embedding + Qdrant; nếu hết quota/mất kết nối thì toàn bộ vector search lỗi.
**Giải pháp:** Hai lớp phòng thủ vẫn được giữ: (1) **circuit breaker** tắt provider ngay sau lỗi đầu để khỏi retry lãng phí; (2) **fallback lexical TF-IDF** trong bộ nhớ. Trong lần chạy thật này (không cấu hình Cohere/Qdrant), retriever chạy hoàn toàn bằng lexical mà **vẫn đạt Hit Rate 1.0, MRR 0.984** — minh chứng fallback đủ tốt cho corpus rõ nghĩa.

### 3.4. Release Gate BLOCK khi V2 lẽ ra "xịn hơn"
**Triệu chứng:** V2 (model mạnh + prompt grounded) bị BLOCK vì avg_score thấp hơn V1 0.14 điểm — phản trực giác.
**Phân tích root cause (từ benchmark_results.json):** cả **3/3 case fail của V2 đều là over-refusal** — GS-018 ("tại sao giao nhanh chỉ nội thành"), GS-069 (false-premise "khoá vĩnh viễn"), GS-015 ("tại sao nên huỷ đơn"). Prompt V2 quy tắc "không có trong ngữ cảnh thì nói không biết" kích hoạt sai trên câu "tại sao" (cần suy luận một bước) và câu tiền đề sai. V1 prompt lỏng nên trả lời được, điểm cao hơn.
**Bài học:** khi V2 thay đổi *hành vi* (siết grounded), phải đọc kết quả theo **từng category** thay vì chỉ nhìn avg_score tổng — đúng tinh thần Failure Clustering + 5 Whys. Threshold gate phải đi kèm phân tích định tính.

---

## 4. Bài học rút ra

- **Fallback/circuit breaker không phải "nice to have" mà là first-class requirement:** Pipeline eval phụ thuộc nhiều API bên ngoài (Cohere, Groq, Gemini). Khi một provider chết, hệ thống không được sập — phải degradation gracefully. Thiết kế phòng thủ ngay từ đầu tiết kiệm nhiều giờ debug.

- **Avg_score một mình không đủ để đưa ra quyết định:** Trong lab này, V2 bị BLOCK không phải vì thật sự tệ hơn V1, mà vì hành vi khác (over-refusal). Phải đọc kết quả theo *category* (red-team vs grounded, false-premise vs grounded) mới hiểu đúng nguyên nhân. Đây chính xác là lý do cần Failure Clustering + 5 Whys.

- **Cohen's Kappa phơi bày giới hạn của agreement rate:** 78.8% agreement nghe có vẻ tốt, nhưng κ = 0.28 ("fair") cho thấy hai judge thực ra đang đánh giá theo thước đo khác nhau — rubric cần anchor examples cụ thể (điểm 1/3/5 trông như thế nào?) để kéo κ lên mức "substantial" (>0.6).

- **Async + batching là bắt buộc:** Chạy tuần tự 69 case × 2 version × (1 agent + 2 judge + tiebreaker) ≈ 480 API call → nếu nối tiếp sẽ mất rất lâu. Với `asyncio.gather` theo batch (batch_size=5, concurrency 6), thực tế **436s** cho cả V1+V2 (69 case mỗi bên). Đây là khác biệt giữa "benchmark dùng được" và "benchmark không ai dùng". (Lưu ý: per-version ~218s vẫn nhỉnh hơn mốc lý tưởng 2 phút/50-case của rubric — có thể tối ưu thêm bằng cách nâng concurrency hoặc cascading bỏ Judge B cho case dễ.)
