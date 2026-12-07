"""Prompt engineering: reusable templates and prompting strategies (LangChain PromptTemplates)."""
from langchain_core.prompts import ChatPromptTemplate

RAG_SYSTEM = (
    "You are a precise AI assistant. Answer ONLY using the provided context. "
    "Cite sources inline like [1], [2] matching the context numbers. "
    "If the answer is not in the context, say you don't know."
)

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

STRATEGIES: dict[str, dict] = {
    "zero-shot": {
        "description": "Ask directly with no examples.",
        "system": "You are a helpful assistant.",
        "template": "{input}",
    },
    "few-shot": {
        "description": "Show input/output examples so the model copies the pattern.",
        "system": "You are a helpful assistant. Follow the format of the examples.",
        "template": (
            "Classify the sentiment.\n\nText: I love this product!\nSentiment: positive\n\n"
            "Text: This is the worst service ever.\nSentiment: negative\n\n"
            "Text: The package arrived on Tuesday.\nSentiment: neutral\n\nText: {input}\nSentiment:"
        ),
    },
    "chain-of-thought": {
        "description": "Ask the model to reason step by step before answering.",
        "system": "You are a careful reasoner.",
        "template": "{input}\n\nLet's think step by step, then give the final answer on a line starting with 'Answer:'.",
    },
    "role": {
        "description": "Give the model a persona / expertise.",
        "system": "You are a senior AI engineer who explains concepts to beginners with analogies.",
        "template": "{input}",
    },
    "structured-json": {
        "description": "Force structured output that code can parse.",
        "system": "You output only valid minified JSON, no prose.",
        "template": 'Extract {{"topic": str, "keywords": [str], "sentiment": "positive|negative|neutral"}} from:\n{input}',
    },
}


def build_strategy_messages(strategy: str, user_input: str, system_override: str | None = None) -> list[dict]:
    st = STRATEGIES[strategy]
    prompt = ChatPromptTemplate.from_messages([("system", system_override.replace("{", "{{").replace("}", "}}") if system_override else st["system"]),
                                               ("human", st["template"])])
    return [{"role": "system" if m.type == "system" else "user", "content": m.content}
            for m in prompt.format_messages(input=user_input)]
