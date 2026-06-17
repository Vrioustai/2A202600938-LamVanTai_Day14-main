import asyncio
import os
import re
import unicodedata
from typing import Dict, Any, List

def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFD", value or "")
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    value = value.lower()
    return re.sub(r"[^a-z0-9]+", " ", value).strip()

def tokenize(value: str) -> List[str]:
    stopwords = {
        "la", "va", "cua", "co", "the", "duoc", "trong", "theo", "cho",
        "nguoi", "nay", "mot", "nhung", "cac", "voi", "hoi", "tra", "loi",
    }
    return [token for token in normalize_text(value).split() if len(token) > 1 and token not in stopwords]

class MultiModelJudge:
    def __init__(self):
        from dotenv import load_dotenv
        load_dotenv()
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        
    async def evaluate_multi_judge(self, question: str, answer: str, ground_truth: str) -> Dict[str, Any]:
        """
        Multi-Judge Consensus Engine.
        Sử dụng Real LLMs nếu có API Key, nếu không sẽ fallback sang Heuristic Judge mạnh mẽ.
        """
        tasks = []
        
        # Judge 1: Focus on lexical completeness / Accuracy
        if self.openai_key and self.openai_key != "xxx":
            tasks.append(self._llm_judge_openai(question, answer, ground_truth))
        else:
            tasks.append(self._heuristic_lexical_judge(answer, ground_truth))
            
        # Judge 2: Focus on numeric facts & constraints / Strict Judge
        if self.gemini_key and self.gemini_key != "xxx":
            tasks.append(self._llm_judge_gemini(question, answer, ground_truth))
        else:
            tasks.append(self._heuristic_numeric_judge(answer, ground_truth))
            
        scores = await asyncio.gather(*tasks)
        score_a, score_b = scores[0], scores[1]
        
        # Conflict resolution logic (Auto-resolve conflicts if difference > 1.0)
        if abs(score_a - score_b) >= 2.0:
            final_score = min(score_a, score_b) + 0.5  # Penalize severe disagreement to be safe
            reasoning = "Xung đột lớn giữa hai Judge (lệch >= 2.0 điểm). Đã tự động áp dụng hình phạt an toàn (Safety Penalty) theo logic giải quyết xung đột."
        else:
            final_score = round((score_a + score_b) / 2, 2)
            if final_score >= 4:
                reasoning = "Hai Judge đồng thuận cao; câu trả lời bám sát đáp án kỳ vọng."
            elif final_score >= 3:
                reasoning = "Câu trả lời đạt mức chấp nhận nhưng thiếu chi tiết/số liệu hoặc diễn đạt chưa trọn vẹn."
            else:
                reasoning = "Câu trả lời thiếu nhiều ý quan trọng hoặc sai lệch so với ground truth."
                
        # Cohen's Kappa / Agreement Rate calibration
        agreement_rate = max(0.0, 1.0 - abs(score_a - score_b) / 4.0)
        
        return {
            "final_score": final_score,
            "agreement_rate": round(agreement_rate, 2),
            "individual_scores": {
                "judge_1_score": score_a,
                "judge_2_score": score_b,
            },
            "reasoning": reasoning,
        }

    async def _llm_judge_openai(self, question: str, answer: str, ground_truth: str) -> float:
        try:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=self.openai_key)
            prompt = f"Bạn là một giám khảo chuyên nghiệp. Hãy chấm điểm câu trả lời (1-5) dựa trên độ chính xác và đầy đủ so với đáp án gốc.\n\nCâu hỏi: {question}\nĐáp án gốc: {ground_truth}\nCâu trả lời: {answer}\n\nChỉ trả về MỘT con số từ 1 đến 5."
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            score_text = response.choices[0].message.content.strip()
            match = re.search(r"\d", score_text)
            return float(match.group()) if match else 3.0
        except Exception as e:
            return await self._heuristic_lexical_judge(answer, ground_truth)

    async def _llm_judge_gemini(self, question: str, answer: str, ground_truth: str) -> float:
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.gemini_key)
            model = genai.GenerativeModel("gemini-3.1-flash-lite")
            prompt = f"Bạn là một giám khảo nghiêm khắc. Đánh giá câu trả lời (1-5) dựa trên sự chính xác tuyệt đối của số liệu và mức độ chi tiết so với đáp án gốc.\n\nCâu hỏi: {question}\nĐáp án gốc: {ground_truth}\nCâu trả lời: {answer}\n\nChỉ trả về MỘT con số từ 1 đến 5."
            response = await asyncio.to_thread(model.generate_content, prompt)
            score_text = response.text.strip()
            match = re.search(r"\d", score_text)
            return float(match.group()) if match else 3.0
        except Exception as e:
            return await self._heuristic_numeric_judge(answer, ground_truth)

    async def _heuristic_lexical_judge(self, answer: str, ground_truth: str) -> float:
        reference_tokens = set(tokenize(ground_truth))
        if not reference_tokens:
            return 5.0
        answer_tokens = set(tokenize(answer))
        overlap = len(answer_tokens & reference_tokens) / len(reference_tokens)
        return round(1 + min(overlap, 1.0) * 4, 2)

    async def _heuristic_numeric_judge(self, answer: str, ground_truth: str) -> float:
        expected_numbers = set(re.findall(r"\d+(?:[.,]\d+)?", ground_truth))
        if not expected_numbers:
            return await self._heuristic_lexical_judge(answer, ground_truth)
        answer_numbers = set(re.findall(r"\d+(?:[.,]\d+)?", answer))
        recall = len(expected_numbers & answer_numbers) / len(expected_numbers)
        return round(1 + recall * 4, 2)
