# Dory2 Loop Switch

The goal is to choose one to four recurrent passes per request for NVIDIA Nemotron Labs Dory2.0-4B while keeping one model loaded in `llama-server`. For example, draft a response with one pass and check it with four.

The planned controls are a loop selector in the llama.cpp WebUI and a `recurrent_depth` field in the chat completions API. Loop count and the reasoning token budget are separate settings.

## Status

This branch currently contains the project overview only. The patch, build instructions and tests are pending.

## Upstream references

- [Dory 2.0 support in llama.cpp, PR #32766](https://github.com/ggml-org/llama.cpp/pull/32766)
- [Dory development branch](https://github.com/shan18/llama.cpp/tree/nemotron-academia)
- [NVIDIA model card and launch instructions](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF)
