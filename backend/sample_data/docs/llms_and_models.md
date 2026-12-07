# Large Language Models, Pre-trained Models and Providers

A large language model (LLM) is a neural network, almost always based on the transformer architecture, trained on huge amounts of text to predict the next token. The self-attention mechanism lets every token look at every other token in the context window, which is what allows transformers to model long-range relationships in language.

## Pre-training, fine-tuning and alignment

- **Pre-training**: the model learns general language patterns from trillions of tokens. This is extremely expensive and done by labs like OpenAI, Meta, Google, Mistral, and Alibaba (Qwen).
- **Fine-tuning**: a pre-trained model is further trained on a smaller task-specific dataset. Parameter-efficient methods such as LoRA and QLoRA update only a small number of weights.
- **Instruction tuning and RLHF**: models are aligned to follow instructions and be helpful and harmless using human feedback.
- **Transfer learning with frozen embeddings**: a cheaper alternative is to keep a pre-trained encoder frozen and train a small classifier (for example logistic regression) on top of its embeddings.

## Closed vs open-source models

| Type | Examples | Pros | Cons |
|------|----------|------|------|
| Closed API | OpenAI GPT-4o, GPT-4o-mini, Anthropic Claude, Google Gemini | Highest quality, no infrastructure | Cost per token, data leaves your servers |
| Open weights | Llama 3, Mistral, Qwen 2.5, Phi-3, Gemma | Free to run, private, customizable | Needs GPU/CPU hosting, usually lower quality at small sizes |

Open-source models can be served through OpenAI-compatible APIs using tools like Ollama, vLLM, LM Studio, or hosted providers like Groq and Together AI. This makes it easy to swap providers by only changing the base URL.

## Hugging Face

Hugging Face is the main hub for open-source models and datasets. The `transformers` library provides pipelines for text generation, classification, speech recognition and text-to-speech, while `sentence-transformers` provides embedding models.

## Cost considerations

API models are billed per token, with output tokens usually costing 3-5x more than input tokens. For example GPT-4o-mini costs about $0.15 per million input tokens and $0.60 per million output tokens, while GPT-4o costs about $2.50 and $10.00. Strategies to reduce cost include using smaller models for simple tasks (model routing), caching responses, shortening prompts, limiting max tokens, and running open-source models locally.

## AGI

Artificial General Intelligence (AGI) refers to a hypothetical system that can perform any intellectual task a human can. Current LLMs are narrow but increasingly general; reasoning models, tool use and agents are steps researchers discuss on the road to AGI, along with safety and alignment challenges.
