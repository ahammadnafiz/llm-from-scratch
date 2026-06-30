# LLM From Scratch

Building a Large Language Model from scratch — following two resources in parallel:

- **[Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)** — Sebastian Raschka, Manning (2024)
- **[Stanford CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/spring2026/)** — Spring 2026

## Goal

Understand LLMs at the implementation level — not just how to use them, but how they work internally. Every component is built from the ground up: tokenization, attention mechanisms, transformer architecture, pretraining, and fine-tuning.

## Topics Covered

- Tokenization (BPE, character-level)
- Data loading and preprocessing
- Embedding layers (token + positional)
- Attention mechanisms (scaled dot-product, multi-head)
- GPT-style transformer blocks
- Pretraining on a general corpus
- Fine-tuning for downstream tasks (classification, instruction following)
- RLHF basics

## Structure

```
llm-from-scratch/
├── ch01/          # Understanding LLMs
├── ch02/          # Working with text data
├── ch03/          # Attention mechanisms
├── ch04/          # GPT architecture
├── ch05/          # Pretraining
├── ch06/          # Fine-tuning for classification
├── ch07/          # Fine-tuning with instructions
└── cs336/         # Stanford CS336 assignments and notes
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy matplotlib tiktoken
```

## References

- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning.
- Stanford CS336 Spring 2026 course materials
- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Radford et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
