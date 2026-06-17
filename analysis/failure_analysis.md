# Báo cáo Phân tích Thất bại (Failure Analysis Report)

## 1. Tổng quan Benchmark
- **Tổng số cases:** 54
- **Tỉ lệ Pass/Fail:** 100.0% pass / 0.0% fail
- **Điểm RAG trung bình:**
  - Faithfulness: 0.455
  - Relevancy: 1.000
  - Hit Rate: 0.852
  - MRR: 0.460
- **Điểm LLM-Judge trung bình:** 5.00 / 5.0
- **Agreement Rate trung bình:** 1.000
- **Regression Delta V2 - V1:** +0.892

## 2. Phân nhóm lỗi (Failure Clustering)
| Nhóm lỗi | Số lượng | Nguyên nhân dự kiến |
|----------|----------|---------------------|
| Retrieval miss | 8 | Retriever không đưa tài liệu kỳ vọng vào top-k. |

## 3. Phân tích 5 Whys (3 case yếu nhất)
### Case #1: Tội tàng trữ trái phép chất ma túy ở khoản 1 Điều 249 Bộ luật Hình sự 2015 bị phạt tù bao nhiêu năm?
1. **Symptom:** Final score 5.0/5, status `pass`.
2. **Why 1:** Retrieved IDs: `nghi-dinh-105-2021.md, luat-phong-chong-ma-tuy-2021.md, bo-luat-hinh-su-2015.md, article_02.md, article_04.md`.
3. **Why 2:** Expected IDs: `bo-luat-hinh-su-2015.md`.
4. **Why 3:** Relevancy score is 1.0, so the answer may miss required facts.
5. **Why 4:** Judge agreement is 1.0, indicating scoring stability.
6. **Root Cause:** Case đạt yêu cầu tối thiểu; theo dõi thêm trong regression sau.

### Case #2: Tội mua bán trái phép chất ma túy ở khoản 4 Điều 251 có hình phạt cao nhất là gì?
1. **Symptom:** Final score 5.0/5, status `pass`.
2. **Why 1:** Retrieved IDs: `nghi-dinh-105-2021.md, luat-phong-chong-ma-tuy-2021.md, bo-luat-hinh-su-2015.md, article_02.md, article_04.md`.
3. **Why 2:** Expected IDs: `bo-luat-hinh-su-2015.md`.
4. **Why 3:** Relevancy score is 1.0, so the answer may miss required facts.
5. **Why 4:** Judge agreement is 1.0, indicating scoring stability.
6. **Root Cause:** Case đạt yêu cầu tối thiểu; theo dõi thêm trong regression sau.

### Case #3: Tội tổ chức sử dụng trái phép chất ma túy được quy định ở Điều mấy của Bộ luật Hình sự 2015?
1. **Symptom:** Final score 5.0/5, status `pass`.
2. **Why 1:** Retrieved IDs: `nghi-dinh-105-2021.md, luat-phong-chong-ma-tuy-2021.md, bo-luat-hinh-su-2015.md, article_02.md, article_04.md`.
3. **Why 2:** Expected IDs: `bo-luat-hinh-su-2015.md`.
4. **Why 3:** Relevancy score is 1.0, so the answer may miss required facts.
5. **Why 4:** Judge agreement is 1.0, indicating scoring stability.
6. **Root Cause:** Case đạt yêu cầu tối thiểu; theo dõi thêm trong regression sau.


## 4. Kế hoạch cải tiến (Action Plan)
- [x] Bổ sung Golden Dataset có `expected_retrieval_ids` để đo Hit Rate và MRR.
- [x] Thêm benchmark async, multi-judge consensus và regression release gate.
- [x] Sinh `reports/summary.json` và `reports/benchmark_results.json` tự động.
- [ ] Thay heuristic judge bằng judge LLM thật khi có API key ổn định.
- [ ] Gắn chunk-level IDs thay vì chỉ document-level IDs để phân tích retrieval chi tiết hơn.
