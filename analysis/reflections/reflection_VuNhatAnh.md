# Báo Cáo Reflection & Lessons Learned
**Họ và tên:** Vũ Nhật Anh
**Khóa/Lớp:** 2A202600894
**Dự án:** AI Evaluation Factory (Day 14)

---

## 1. Tổng quan Kiến Trúc Hệ Thống (Architecture)
Hệ thống Evaluation Factory được thiết kế thành các module độc lập giúp đánh giá khách quan và tự động các phiên bản của Agent:
- **Runner (`engine/runner.py`):** Điều phối việc chạy song song (Async Batching) để tối ưu hoá thời gian xử lý và quản lý Rate Limit.
- **Expert Evaluator / RAGAS (`engine/retrieval_eval.py`):** Đánh giá mức độ thành công của Retrieval pipeline thông qua hai chỉ số quan trọng là **Hit Rate** và **MRR (Mean Reciprocal Rank)**, đồng thời đánh giá Faithfulness và Relevancy thông qua đối sánh Token Overlap.
- **Multi-Model Judge (`engine/llm_judge.py`):** Triển khai chiến lược chấm điểm đồng thuận sử dụng 2 mô hình (OpenAI và Gemini) và có cơ chế Fallback xuống các Heuristic mạnh mẽ (Lexical & Numeric Overlap) khi không có API Key, đảm bảo pipeline chạy không bao giờ crash.
- **Regression Gate (`main.py`):** Cổng kiểm duyệt tự động dựa trên mức chênh lệch (Delta) giữa phiên bản cũ (V1) và phiên bản mới (V2). Nếu hiệu năng giảm hoặc dưới 3.0, quá trình Release bị từ chối.

## 2. Các Thách Thức và Cách Giải Quyết

### 2.1. Thách thức: Missing API Keys và Crash pipeline
**Vấn đề:** Khi clone repo về máy local hoặc chạy trên server không thiết lập sẵn `OPENAI_API_KEY` hoặc `GEMINI_API_KEY`, các mô hình (Judge và Generator) sẽ throw Exception hoặc `ValueError`, làm gián đoạn toàn bộ bài test.
**Giải pháp:** 
- Đã thiết kế lại `MultiModelJudge` theo mô hình **Fall-back Heuristic**. Nếu khởi tạo LLM thất bại (do thiếu key hoặc mạng lỗi), hệ thống tự động chuyển sang sử dụng `_heuristic_lexical_judge` và `_heuristic_numeric_judge`. Điều này giúp đảm bảo Benchmark luôn chạy đến cùng và vẫn cung cấp được chỉ số có ý nghĩa.

### 2.2. Thách thức: Xung đột kết quả giữa 2 Giám Khảo (LLM Judge)
**Vấn đề:** 2 Judge có thể cho ra điểm số chênh lệch lớn (ví dụ: Judge 1 tập trung vào câu từ chấm 5, Judge 2 tập trung vào số liệu chấm 1).
**Giải pháp:** 
- Triển khai cơ chế *Conflict Resolution*. Khi mức độ sai lệch `abs(score_a - score_b) >= 2.0`, hệ thống áp dụng *Safety Penalty* (chọn min + 0.5) và ghi log nguyên nhân rõ ràng vào `reasoning`.

### 2.3. Thách thức: Xử lý Unicode trên Windows
**Vấn đề:** Hệ thống Windows console mặc định sử dụng cp1252, gây ra `UnicodeEncodeError` khi in các đoạn text tiếng Việt hoặc Emoji trong báo cáo.
**Giải pháp:** 
- Chèn `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` ở đầu `main.py` và `check_lab.py` để tương thích hoàn toàn.
- Buộc mọi block `open()` phải có `encoding="utf-8"`.

## 3. Bài Học Rút Ra (Lessons Learned)
1. **Automation & Safety First:** Một hệ thống benchmark tự động cần phải cực kỳ bền bỉ (robust). Bất kỳ lỗi mạng, lỗi key hay lỗi encoding nào cũng không được làm sập cả batch.
2. **Evaluation Metrics:** Để đánh giá RAG thì chỉ đọc câu trả lời là không đủ. Việc tách bạch ra *Hit Rate / MRR* (cho Retriever) và *Faithfulness / Relevancy* (cho Generator) giúp khoanh vùng chính xác lỗi nằm ở đâu (Search kém hay Sinh text kém).
3. **Data is King:** Quá trình phân tích thất bại trên dataset `golden_set.jsonl` chứng minh rằng độ khó của dataset quyết định khả năng bộc lộ nhược điểm của Model. Cần có dữ liệu adversarial (câu hỏi bẫy) để thử thách Agent.
