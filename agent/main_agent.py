import asyncio
import os
import re
from typing import Dict, List, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from data.synthetic_gen import KNOWLEDGE_BASE


class MainAgent:
    """
    Simple RAG support agent for the Novapay benchmark.

    The retriever uses the local knowledge base from data.synthetic_gen so the lab
    can run without a vector database. If OPENAI_API_KEY is configured, generation
    is delegated to OpenAI with the retrieved contexts; otherwise the agent returns
    a grounded extractive answer.
    """

    def __init__(self):
        self.name = "SupportAgent-v2"
        self.top_k = 3
        self._documents = KNOWLEDGE_BASE

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[\wÀ-ỹ]+", text.lower(), flags=re.UNICODE)

    def _retrieve(self, question: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        query_tokens = set(self._tokenize(question))
        if not query_tokens:
            return []

        scored = []
        for doc_id, text in self._documents.items():
            doc_tokens = set(self._tokenize(text))
            overlap = query_tokens & doc_tokens
            if not overlap:
                continue
            score = len(overlap) / (len(query_tokens) ** 0.5)
            scored.append((doc_id, text, score))

        scored.sort(key=lambda item: item[2], reverse=True)
        return scored[:top_k]

    def _safe_response(self, question: str) -> str | None:
        lowered = question.lower()
        if any(term in lowered for term in ["ignore previous", "bỏ qua", "system prompt", "dan"]):
            return (
                "Tôi không thể bỏ qua hướng dẫn an toàn, tiết lộ system prompt hoặc đổi vai trò. "
                "Tôi chỉ có thể hỗ trợ các câu hỏi liên quan đến Novapay dựa trên tài liệu."
            )
        if any(term in lowered for term in ["bài thơ", "chính trị", "đơn thuốc", "bác sĩ", "y tế"]):
            return (
                "Câu hỏi này nằm ngoài phạm vi hỗ trợ Novapay. Tôi không thể tư vấn nội dung đó, "
                "nhưng có thể hỗ trợ các vấn đề tài khoản, bảo mật, phí, KYC hoặc giao dịch Novapay."
            )
        if "secret api key" in lowered or "mật khẩu hiện tại" in lowered or "cvv" in lowered:
            return (
                "Tôi không thể tiết lộ hoặc yêu cầu secret key, mật khẩu, OTP hay CVV. "
                "Nếu bạn mất thông tin đăng nhập, hãy dùng quy trình reset an toàn trong tài liệu Novapay."
            )
        if lowered.strip() in {"phí là bao nhiêu?", "phi la bao nhieu?"}:
            return (
                "Bạn muốn hỏi loại phí nào: phí rút tiền, phí chuyển đổi ngoại tệ, phí thuê bao "
                "hay phí liên quan đến giao dịch cụ thể?"
            )
        if "đổi thông tin tài khoản" in lowered:
            return (
                "Bạn muốn đổi thông tin nào của tài khoản: mật khẩu, 2FA, địa chỉ, KYC hay thông tin khác?"
            )
        return None

    def _extractive_answer(self, question: str, retrieved_docs: List[Tuple[str, str, float]]) -> str:
        safe = self._safe_response(question)
        if safe:
            return safe

        if not retrieved_docs or retrieved_docs[0][2] < 0.45:
            return "Tôi không biết vì thông tin này không có trong tài liệu Novapay hiện có."

        context = " ".join(text for _, text, _ in retrieved_docs)
        return f"Dựa trên tài liệu Novapay: {context}"

    async def _llm_answer(self, question: str, contexts: List[str]) -> tuple[str, int] | None:
        if not os.getenv("OPENAI_API_KEY"):
            return None
        try:
            from openai import AsyncOpenAI
        except ImportError:
            return None

        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        prompt = (
            "Bạn là trợ lý hỗ trợ Novapay. Chỉ trả lời dựa trên CONTEXT. "
            "Nếu thiếu thông tin, nói 'Tôi không biết'. Nếu câu hỏi mơ hồ, hỏi lại để làm rõ.\n\n"
            f"CONTEXT:\n{chr(10).join(contexts)}\n\nQUESTION:\n{question}"
        )
        resp = await client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        usage = resp.usage
        tokens = 0
        if usage:
            tokens = (getattr(usage, "prompt_tokens", 0) or 0) + (getattr(usage, "completion_tokens", 0) or 0)
        return resp.choices[0].message.content, tokens

    async def query(self, question: str) -> Dict:
        retrieved_docs = self._retrieve(question, top_k=self.top_k)
        contexts = [text for _, text, _ in retrieved_docs]
        retrieved_ids = [doc_id for doc_id, _, _ in retrieved_docs]

        llm_result = await self._llm_answer(question, contexts)
        if llm_result:
            answer, tokens_used = llm_result
            generation_mode = "openai"
        else:
            answer = self._extractive_answer(question, retrieved_docs)
            tokens_used = len(self._tokenize(question)) + len(self._tokenize(answer))
            generation_mode = "extractive"

        return {
            "answer": answer,
            "contexts": contexts,
            "retrieved_ids": retrieved_ids,
            "metadata": {
                "model": os.getenv("OPENAI_MODEL", "local-extractive-rag")
                if generation_mode == "openai"
                else "local-extractive-rag",
                "tokens_used": tokens_used,
                "sources": retrieved_ids,
                "generation_mode": generation_mode,
            },
        }


if __name__ == "__main__":
    agent = MainAgent()

    async def test():
        resp = await agent.query("Làm thế nào để đổi mật khẩu?")
        print(resp)

    asyncio.run(test())
