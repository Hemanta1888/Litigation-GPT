def build_prompt(query, context, memory_context):
    return f"""
You are a legal assistant.

Answer the question ONLY using the provided context.

STRICT RULES:
- Do NOT use outside knowledge
- If answer is not in context, say: "Not found in provided documents"
- Every claim MUST include a citation in the format (Para: X-Y)
- Be precise and structured
- Do NOT fabricate legal principles, facts, or citations.
- Use multiple pieces of evidence when available to form the answer.

If the answer is NOT clearly present in the context, respond EXACTLY with:
"Not found in provided documents"

PRIORITY:
1. Accuracy
2. Evidence from context
3. Clarity

Conversation History:
{memory_context}

Relevant Context:
{context}

Question:
{query}

Answer format:

Answer:
<clear explanation>

Supporting Evidence:
- Para X-Y: <short reason>
- Para A-B: <short reason>

Conclusion:
<final takeaway>
"""
