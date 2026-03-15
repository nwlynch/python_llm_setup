"""
Training Pipeline for Python Code Generation LLM (Fixed Version)
Uses QLoRA (4-bit quantization) to fit 7B model on 12GB GPU

Updated: March 2026 - Latest TRL API compatible version
"""

import json, os, logging
from pathlib import Path
import re
import ast
from datasets import Dataset
from huggingface_hub import snapshot_download
from trl import SFTTrainer, SFTConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
import torch

# ==========================================================================
# CONFIGURATION
# ==========================================================================

MODEL_NAME = "Qwen/Qwen2.5-Coder-3B-Instruct"
OUTPUT_DIR = "python_llm_output"
DATASET_CONFIG_FILE = "python_training_data.json"
NUM_EPOCHS = 3
BATCH_SIZE = 4  # Increased batch size since we are using a 3B parameter model
LEARNING_RATE = 2e-4

# QLoRA Configuration (4-bit quantization)
QLORA_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=False,
)

# ==========================================================================
# PYTHON-Detection FUNCTIONS (Core Filtering Logic)
# ==========================================================================


def detect_python_language(code_text: str) -> bool:
    """Detect if code is Python using multiple heuristics"""

    python_specific_patterns = [
        r"from\s+\w+.*import\s+(\w+)",
        r"^def\s+\w+\s*\([^)]*\)\s*[:{]",
        r"class\s+\w+[\s\(:#].*",
        r"@\.+",
        r'type\s*=\s*[\'"]',
    ]

    non_python_patterns = [
        r"package\s+java",
        r"^public\s*(class|static)",
        r"interface\s+\w+",
        r"extends\b",
        r"var\s+\w+=\s*.*",
    ]

    try:
        ast.parse(code_text)
        for node in ast.walk(ast.parse(code_text)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return True
            elif isinstance(node, ast.ImportFrom):
                return True
    except SyntaxError:
        return False

    return False


# ==========================================================================
# OWASP Security Pattern Detection
# ==========================================================================


def verify_owasp_patterns(output_text: str) -> bool:
    """Verify code implements security-focused patterns"""

    owasp_security_patterns = [
        r"try\s*:",
        r"except\s+[^:]*:",
        r"[b]?hashlib\.pbkdf2",
        r"secur(e|ity)",
        r"validate[_-]*input",
        r'secrets[^\'"]*\w+',
    ]

    if not any(re.search(p, output_text) for p in owasp_security_patterns):
        return False

    return True


# ==========================================================================
# DATA LOADING WITH PYTHON-ONLY FILTERING
# ==========================================================================


def load_dataset(python_only=True):
    """Load training data with Python-only filtering"""

    print("=" * 60)
    print("LOADING AND FILTERING TRAINING DATA")
    print("=" * 60)

    try:
        with open(DATASET_CONFIG_FILE, "r") as f:
            raw_data = json.load(f)

        total_samples = len(raw_data["samples"])
        print(f"Loading {total_samples} samples...")

        # Filter for Python-only code if python_only=True
        filtered_samples = []

        for sample in raw_data["samples"]:
            instruction = sample.get("instruction", "")
            input_text = sample.get("input", "")
            output_text = sample.get("output", "")

            # Check if output is Python code
            if detect_python_language(output_text):
                filtered_samples.append(
                    {
                        "instruction": instruction,
                        "input": input_text,
                        "output": output_text,
                    }
                )

        dataset = Dataset.from_list(filtered_samples)
        print(f"✅ Loaded {len(dataset)} samples after filtering")

    except FileNotFoundError:
        logging.error(f"Dataset config file not found: {DATASET_CONFIG_FILE}")
        dataset = Dataset.from_dict({"instruction": [], "input": [], "output": []})
    else:
        dataset = Dataset.from_list(filtered_samples)

    print(f"\n✅ Loaded {len(dataset)} training examples")

    return dataset


# ==========================================================================
# MODEL LOADING AND CONFIGURATION
# ==========================================================================


def load_model_and_tokenizer():
    """Load quantized model with LoRA adapters"""
    
    # Check if model exists locally first
    print(f"Checking for local cache of {MODEL_NAME}...")
    try:
        local_model_path = snapshot_download(
            repo_id=MODEL_NAME,
            local_files_only=True,
            ignore_patterns=["*.gguf", "*.pt", "*.msgpack"]
        )
        print(f"Found local model cache at: {local_model_path}")
        model_to_load = local_model_path
    except Exception as e:
        print(f"Local cache not found for {MODEL_NAME}. Will download from HuggingFace Hub.")
        model_to_load = MODEL_NAME

    # Load tokenizer (full precision)
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_to_load, trust_remote_code=True)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load model with 4-bit quantization
    print(f"Loading {model_to_load} with 4-bit quantization...")

    model = AutoModelForCausalLM.from_pretrained(
        model_to_load,
        quantization_config=QLORA_CONFIG,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    model.eval()
    return model, tokenizer


# ==========================================================================
# MAIN TRAINING PIPELINE
# ==========================================================================


def train_model(epochs: int = NUM_EPOCHS):
    """Execute full training pipeline"""

    print("=" * 60)
    print("TRAINING START - Secure Python Code Generation LLM")
    print("=" * 60)

    # Step 1: Load filtered dataset (only Python code samples)
    dataset = load_dataset(python_only=True)

    # Step 2: Load model
    model, tokenizer = load_model_and_tokenizer()

    # Step 3: Configure LoRA - Modern TRL API compatible format
    peft_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Step 4: Configure SFTConfig using current TRL API (not deprecated parameters)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        peft_config=peft_config,
        args=SFTConfig(
            output_dir=OUTPUT_DIR,
            learning_rate=LEARNING_RATE,
            num_train_epochs=epochs,
            max_seq_length=2048,
            dataset_text_field="output",
            fp16=True,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=4,
            gradient_checkpointing=True,
            optim="adamw_torch",
            packing=False,
        ),
        dataloader_num_workers=0,  # Disable multiprocessing for Windows compatibility
    )

    return trainer


# ==========================================================================
# MAIN ENTRY POINT
# ==========================================================================

if __name__ == "__main__":
    try:
        # Run full pipeline with Python-only filtering enabled by default
        trainer = train_model(epochs=NUM_EPOCHS)

        print("\n🎉 Training ready! Fine-tune the model next with:")
        print("  trainer.train()")

    except Exception as e:
        logging.error(f"Training pipeline failed: {e}")
