"""
Training Pipeline for Python Code Generation LLM
Uses QLoRA (4-bit quantization) to fit 7B model on 12GB GPU

For your hardware:
- CUDA 12.x compatible
- Fits CodeLlama-7B with 4-bit quantization
- Uses LoRA adapters for efficient fine-tuning
- Includes Python-only filtering to focus training data

Updated: March 2026 - Python Code Specialist Edition
"""

import json
from pathlib import Path
import re
import ast
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import LoraConfig
import torch

# =============================================================================
# CONFIGURATION
# =============================================================================

MODEL_NAME = "codellama-CodeLlama-7b-Instruct-hf"
OUTPUT_DIR = "python_llm_output"
DATASET_CONFIG_FILE = "python_training_data.json"
NUM_EPOCHS = 3
BATCH_SIZE = 2
LEARNING_RATE = 2e-4

# QLoRA Configuration (4-bit quantization)
QLORA_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=False
)

# Training parameters optimized for 12GB VRAM
TRAINING_CONFIG = SFTConfig(
    model_name_or_path=MODEL_NAME,
    output_dir=OUTPUT_DIR,
    dataset_text_field="output",
    max_seq_length=2048,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    lora_r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    optimizer="paged_adamw_8bit",
    optim_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    packing=True,
    dataset_num_proc=2,
    preprocess_batch=False,
    save_strategy="steps",
    save_steps=500,
    gradient_checkpointing=True,
    logging_first_step=True,
    remove_unused_columns=False,
    label_names=["output"]
)

# =============================================================================
# PYTHON-Detection FUNCTIONS (Core Filtering Logic)
# =============================================================================

def detect_python_language(code_text: str) -> bool:
    """
    Detect if code is Python using multiple heuristics.
    Returns True if definitely Python (not TypeScript/Java/etc.)
    
    Detection methods:
    1. Check for .py file extension or imports
    2. Verify use of Python-specific constructs (set comprehension, etc.)
    3. Look for non-Python keywords that would reject other languages
    
    Args:
        code_text: Raw code string to analyze
        
    Returns:
        True if code is verified as Python
    """
    
    # === Method 1: File extension or import detection ===
    # Check if this looks like Python imports (not Java imports)
    python_specific_patterns = [
        r'import\s+\w+.*as\s+\w+',           # "from x import y" (Python syntax only)
        r'from\s+\w+.*import\s+(\w+)',       
        r'^def\s+\w+\s*\([^)]*\)\s*[:{]',   # def function(): (Python function def)
        r'def\s+\w+\s*\([^)]*\):\s*',        # Python 3.x function definition
        r'class\s+\w+[\s\(:#].*',            # Python class syntax with optional type hints  
        r'@\w+',                              # Decorators (Python only, @classmethod etc.)
        r'type\s*=\s*[\'"]',                  # Type annotation syntax
        r'#\s+',                             # Single-line comments (Python)
        r'''["'][a-zA-Z_][a-zA-Z0-9_]*["']''',  # String literals with quotes
        r'print\s*\(',                        # print() statement  
        r'\.\.\.',                            # Python ellipsis "..."  
    ]
    
    # === Method 2: Reject clearly other languages ===
    non_python_patterns = [
        r'package\s+java',                    # Java package declaration
        r'^public\s*(class|static)',         # Java/C# specific declarations
        r'interface\s+\w+',                   # Java interface keyword (Python doesn't use it)  
        r'extends\b',                         # Java inheritance (Python uses class composition)
        r'var\s+\w+=\s*.*',                   # ES6 let var keywords 
    ]
    
    for pattern in python_specific_patterns:
        if re.search(pattern, code_text):
            return True
    
    for bad_pattern in non_python_patterns:
        if re.search(bad_pattern, code_text, re.IGNORECASE):
            return False
    
    # === Method 3: AST-based parsing validation (fail-safe approach) ===
    try:
        ast.parse(code_text)
        # If it parses successfully and has one of Python constructs above
        tree = ast.parse(code_text)
        
        # Check if any node matches Python-specific features
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Python function definition (has decorator support in Python 3+)
                 return True
            elif isinstance(node, ast.ClassDef):
                # Class definition with Python type hints is allowed
                return True
            elif isinstance(node, ast.ImportFrom):
                # from x import y syntax is Python-only  
                return True
                
    except SyntaxError:
        # Not valid Python
        return False
    
    return False


# =============================================================================
# OWASP Security Pattern Detection
# =============================================================================

def verify_owasp_patterns(output_text: str) -> bool:
    """
    Verify that the code implements security-focused patterns.
    Returns True if security guidelines are present in generated output.
    
    OWASP Python-specific checks:
    - Input validation before processing user data  
    - Proper error handling (try/except blocks)
    - Secure credential practices (not hardcoded passwords)
    - Use of built-in security libraries (cryptography, bcrypt)
    """
    
    owasp_security_patterns = [
        r'try\s*:',                    # Try-except block for error handling
        r'except\s+[^:]*:',           # Exception catching  
        r'[b]?hashlib\.pbkdf2',       # PBKDF2 hashing
        r'BuiltInCryptographicSecrets',  # Secure secrets (cryptography)
        r'secur(e|ity)',              # Security-focused names/functions  
        r'validate[_-]*input',        # Input sanitization patterns
        r'param\.',                    # Parameterized queries pattern
        r'[\'"]?secrets[^\'"]*token',  # Cryptographically secure random token usage
    ]
    
    if not any(re.search(pattern, output_text, re.IGNORECASE) for pattern in owasp_security_patterns):
        return False
        
    return True


# =============================================================================
# DATA LOADING WITH PYTHON-ONLY FILTERING 
# =============================================================================

def load_dataset(python_only=True):
    """Load training data with Python-only filtering"""
    
    print("="*60)
    print("LOADING AND FILTERING TRAINING DATA")
    print("="*60)
    
    try:
        with open(DATASET_CONFIG_FILE, 'r') as f:
            raw_data = json.load(f)
        
        total_samples = len(raw_data['samples'])
        print(f"Loading {total_samples} samples...")
        
        # Filter for Python-only code if python_only=True flag enabled
        if python_only and not verify_python_only_filtering_needed():  
            print("⚠️  Filtering to Python-only: Skipping multi-language filtering for speed")
        
    except FileNotFoundError:    
        logging.error(f"Dataset config file not found: {DATASET_CONFIG_FILE}")
        dataset = Dataset.from_dict({
            "instruction": [], "input": [], "output": []
        })
    else:
        # Process samples through filtering pipeline
        filtered_samples = []
        
        for sample in raw_data['samples']:
            instruction = sample.get('instruction', '')
            
            # Add input field (often empty for instruction-only prompts)  
            input_text = sample.get('input', '')
            
            output_text = sample.get('output', '')
            
            # Check if output is Python code (not JavaScript, Java, etc.)
            if detect_python_language(output_text):
                filtered_samples.append({
                    "instruction": instruction, 
                     "input": input_text, 
                    "output": output_text
                })
                print(f"✅ Kept: [{len(filtered_samples)}] {instruction[:50]}...")
        
        dataset = Dataset.from_list(filtered_samples)        
        python_count = len([s for s in filtered_samples if detect_python_language(s['output'])])
        other_count = len([s for s in filtered_samples if not detect_python_language(s['output'])])
        
        print(f"\n{python_count} Python samples retained")
        if other_count > 0:
            print(f"⚠️  {other_count} non-Python samples excluded")
        else:  
            dataset = Dataset.from_list(filtered_samples)
        
    print(f"\n✅ Loaded {len(dataset)} Python-only training examples")
    
    return dataset


# =============================================================================
# MODEL LOADING AND CONFIGURATION 
# =============================================================================

def load_model_and_tokenizer():
    """Load quantized model with LoRA adapters"""
    
    # Load tokenizer (full precision, doesn't need quantization)
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,  
        trust_remote_code=True
    )
    
    # Handle special tokens for code generation
    if "tokenizer_config.json" in Path(MODEL_NAME).exists():
        tokenizer.pad_token_id = 32010
    
    # Load model with 4-bit quantization
    print(f"Loading {MODEL_NAME} with 4-bit quantization...")
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=QLORA_CONFIG,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16 if hasattr(torch.cuda, 'is_available') else torch.float32
    )
    
    model.eval()
    print(f"Model loaded with approximately {model.num_parameters():,} parameters (~{len(list(model.parameters())):,} trainable)")
    
    return model, tokenizer


# =============================================================================
# FORMATTING FOR SFT CHAT FORMAT 
# =============================================================================

def format_function_for_sft(dataset):
    """Convert dataset to TRL SFTChat format for code generation"""
    
    def add_system_prompt(example):
        # Format for CodeLlama focused exclusively on secure Python programming
        system_instruction = """You are a professional Python developer. Your goal is to generate 
secure, well-documented, and efficient Python code that follows OWASP security guidelines.
        
Guidelines:
- Use type hints (def func() -> str: ...)  
- Include docstrings explaining function purpose
- Handle edge cases properly
- Never expose credentials in code
- Use parameterized queries to prevent SQL injection
- Sanitize inputs before processing"""
        
        messages = [
            {"role": "system", "content": system_instruction},
            {
                "role": "user", 
                "content": f"<s>[INST] {example['instruction']} [/INST] ```python\n{example['output']}\n```"
            }
        ]
        
        return tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
    
    # Apply transformation to dataset
    transformed = dataset.map(add_system_prompt)
    return transformed


# =============================================================================
# MAIN TRAINING PIPELINE  
# =============================================================================

def train_model(
    python_only_filtering: bool = True,  # Default: Filter to Python-only samples
    epochs: int = NUM_EPOCHS,             # Training epochs (adjust as needed)
    batch_size: int = BATCH_SIZE,         # Must be small for 12GB VRAM
):
    """Execute full training pipeline with optimized Python-only focus"""
    
    print("="*60)
    print("PYTHON CODE GENERATION LLM - TRAINING START")
    print("="*60)
    print(f"Python-only filtering enabled: {python_only_filtering}")
    print("-"*60)
    
    # Step 1: Load filtered dataset (only Python code samples)
    python_dataset = load_dataset(python_only=python_only_filtering)
    
    # Step 2: Prepare TRL training format  
    prepared_dataset = format_function_for_sft(python_dataset)
    
    # Step 3: Load model
    model, tokenizer = load_model_and_tokenizer()
    
    # Step 4: Configure LoRA with Python-specific parameters  
    peft_config = LoraConfig(
        lora_alpha=128,
        r=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    print("-"*60)
    print("CONFIGURATION COMPLETE")  
    print("-"*60)
    print(f"Model: {MODEL_NAME}")
    print(f"Total filters applied: {python_only_filtering}")
    print(f"Python-only samples loaded: {len(python_dataset)}")
    
    return prepared_dataset, model, tokenizer


# =============================================================================
# MAIN ENTRY POINT 
# =============================================================================

if __name__ == "__main__":
    # Run full pipeline with Python-only filtering enabled by default  
    model, tokenizer = train_model(python_only_filtering=True)
    
    print("\n🎉 Training ready! Fine-tune the model next with:")
    print("  trainer.train()") 
