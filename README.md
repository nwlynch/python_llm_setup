# Python Code Generation LLM with OWASP Security

## Hardware Specifications
- GPU: 12GB VRAM
- RAM: 32GB  
- CPU: Ryzen 9
- Platform: Windows (WSL2 recommended)

## Quick Summary
- Model: CodeLlama-7B-Instruct or StarCoder2-3B (quantized for your hardware)
- Training Method: QLoRA (4-bit quantization with low-rank adaptation)
- Dataset: Python + OWASP secure coding examples
- Serving: Ollama-compatible API wrapper

## Setup Steps
1. Install prerequisites
2. Clone dataset repositories
3. Prepare training data with security guidelines
3. Fine-tune using QLoRA
4. Create test suite and CI/CD pipeline
5. Serve via Ollama API proxy

## Files Structure
```
python_llm_setup/
├── README.md                    <- This file
├── requirements.txt             <- Python dependencies
├── dataset_config.py            <- OWASP security training samples
├── training_pipeline.py         <- QLoRA fine-tuning logic  
├── test_security_compliance.py  <- OWASP compliance tests
├── python_training_data.json    <- Pre-built secure code examples
└── ollama_wrapper.py            <- API bridge to Ollama
```

**Note:** The CI/CD pipeline is fully configured in `.github_workflow.yml` - no separate `ci_cdpipeline.yml` needed.

## Hardware Notes
- With 12GB VRAM, use `load_in_4bit=True` and reduce `per_device_train_batch_size` to 2-4
- Consider WSL2 with Ubuntu 22.04 for better CUDA toolchain support on Windows
