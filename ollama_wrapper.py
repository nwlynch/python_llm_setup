"""
Ollama Wrapper Bridge
Connects to your fine-tuned secure Python code generation model
and serves via Ollama-compatible API endpoint (port 11434)

Usage:
    python ollama_wrapper.py

This creates an API proxy that mimics native Ollama format,
allowing any Ollama client to communicate with your custom model.
"""

from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
import torch
import uvicorn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from typing import Optional, List
import json
import logging
from pathlib import Path
import time

# =============================================================================
# CONFIGURATION 
# =============================================================================

MODEL_PATH = r"D:\src\myLLM\python_llm_output\code_llama-7b-instruct-hf"
LORA_MODEL_NAME_OR_PATH: str = ""  # Add LoRA adapter path here if you created one
DEVICE_MAP = "auto"
PORT = 11434
MAX_TOKENS = 2048
TEMPERATURE = 0.7

logging.basicConfig(level=logging.INFO)

# =============================================================================
# REQUEST/RESPONSE SCHEMA 
# =============================================================================

class GenerationRequest(BaseModel):
    """Ollama-compatible request format"""
    model: str
    prompt: str
    stream: bool = True
    system: Optional[str] = None
    context: Optional[List[int]] = None  # Prompt caching
    format: Optional[str] = None
    
class GenerationResponse(BaseModel):  
    """Ollama-compatible response format"""
    model: str
    created_at: str
    response: str
    done: bool
    
# =============================================================================
# MODEL LOADING & CONFIGURATION 
# =============================================================================

def load_model_and_tokenizer() -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load quantized model with LoRA adapters if configured"""
    
    try:
        # Load base tokenizer  
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, 
            trust_remote_code=True,
            use_fast=False  # Important for code models (subword tokenization)
        )
        
        # Set pad token properly
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
    
    except Exception as e:
        logging.error(f"Tokenizer error: {e}")
        
    def load_peft_model_if_needed(model):
        """Apply LoRA adapters if path exists"""
        try:
            if LORA_MODEL_NAME_OR_PATH and Path(LORA_MODEL_NAME_OR_PATH).exists():
                print("Applying LoRA adapter...")
                model = PeftModel.from_pretrained(model, LORA_MODEL_NAME_OR_PATH)
                return model
            return model
        except Exception as e:
            logging.warning(f"LoRA loading error (non-fatal): {e}")
    
    # Configure quantization for 12GB GPU
    try:
        from bitsandbytes import BitsAndBytesConfig
        
        if torch.cuda.memory.get_info():  # If CUDA available
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=False
            )
            
            print("Loading quantized model (4-bit)...")
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH,
                device_map=DEVICE_MAP,
                load_in_8bit=False,  # Or True if extreme memory constraints 
                use_cache=False,     # Disabled during training/early inference
                torch_dtype=torch.float16
            )
            
        else:
            print("Using CPU for model loading...")  
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH,
                device_map="cpu",
                trust_remote_code=True
            )
        
        # Apply LoRA if configured
        model = load_peft_model_if_needed(model)
            
    except Exception as e:
        print(f"Model loading failed: {e}")
        logging.error("Failed to apply quantization")
    
    return model, tokenizer


class OllamaService:
    """Encapsulates model inference logic"""
    
    def __init__(self, model_path: str):
        self.model, self.tokenizer = load_model_and_tokenizer() 
        self.system_prompt: str = "You are a Python code expert. Generate valid, documented Python code following OWASP security guidelines. Use type hints and error handling."
        
    def _format_messages(self, prompt: str) -> List[dict]:
        """Format prompt into chat messages"""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt}
        ]
    
    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Stream or non-streaming code generation"""
        
        messages = self._format_messages(request.prompt)
        
        # Build completion context from chat template
        try: 
            input_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False, 
                add_generation_prompt=True
            ) 
            
        except Exception as e:    
            raise HTTPException(status_code=500, detail=f"Prompt formatting error: {e}")
        
        # Prepare model inputs (batch size = 1)
        input_ids = self.tokenizer.encode(
            input_text, 
            return_tensors="pt",  
            truncation=True,
            max_length=MAX_TOKENS
        )
        
        if self.model.device.type == "cuda":  
            # Move input to GPU if CUDA available
            input_ids = torch.tensor(input_ids).to(self.model.device)
        
        # Generate code with temperature control  
        generated_tokens = self(model.generate(
            input_ids=input_ids,
            max_new_tokens=1024,
            min_new_tokens=50,
            do_sample=False if request.system == "code-only" else True,
            use_cache=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        
        # Decode outputs
        output = self.tokenizer.decode(
            generated_tokens[0], 
            skip_special_tokens=True
        )
        
        # Clean up response (remove prompt repetition in code generation)
        if request.system != "code-only":
            # Remove system prompt prefix from output
            response_text = output.replace(input_text, "").strip()
            
        else:
            response_text = output.strip()
        
        return GenerationResponse(
            model="secure-python-llm",
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            response=response_text,
            done=True
        )


# =============================================================================
# FASTAPI APPLICATION SETUP 
# =============================================================================

app = FastAPI(title="Ollama Secure Python Code Generator", version="1.0.0")

ollama_service = OllamaService(MODEL_PATH)


@app.get("/")
async def root():  # Health check endpoint
    return {
        "status": "OK",      
        "service": "Secure Python Code Generation LLM",  
        "model": MODEL_PATH,  
        "hardware": f"GPU: {torch.cuda.device_count()} device(s)",
    }


@app.post("/api/generate")  # Main inference endpoint
async def generate_code(request: GenerationRequest):
    """
    Ollama-compatible code generation endpoint.
    Generates secure Python code based on prompt input.
    """
    try:
        result = ollama_service.generate(request)
        
        return result.dict()
        return {"response": result, "status": "success"}
    
    except HTTPException:  
        raise  # Re-raise HTTP exceptions
        
    except Exception as e:  
        logging.error(f"Generation failed: {e}")
        return {
            "error": str(e),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "done": True
        }


@app.post("/api/generate-stream")  # Streaming endpoint
async def generate_stream(request: GenerationRequest):
    """Stream code generation line by line (SSE format)"""
    
    output_buffer = ""
    system_prompt = ollama_service.system_prompt
    
    messages = ollama_service._format_messages(request.prompt)
    
    try:
        input_text= ollama_service.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        input_ids = ollama_service.tokenizer.encode(
            input_text, 
            return_tensors="pt",
            truncation=True, 
            max_length=MAX_TOKENS
        )
            
        if ollama_service.model.device.type == "cuda":  
            input_ids = torch.tensor(input_ids).to(ollama_service.model.device)
        
        stream_generator = ollama_service.model.generate.stream(
            prompt=input_ids, 
            max_new_tokens=1024,
            do_sample=True,
            pad_token_id=ollama_service.tokenizer.eos_token_id
        )
        
        for generated_token in stream_generator:  
            output_buffer += ollama_service.tokenizer.decode(generated_token[0], skip_special_tokens=True)
            
            yield f"data: {json.dumps({'response': output_buffer, 'token_generated': True})}\n\n"  # SSE format
    
    exception Exception as e:  
        logging.error(f"Stream error: {e}")  
        yield f"data: {{error: {str(e)}}}}\n\n"


# =============================================================================
# SECURITY ENDPOINTS 
# =============================================================================

@app.get("/api/version")
async def version():
    """Return API service version"""
    return {"version": "1.0.0", "architecture": "ollama-compliant"}


@app.post("/api/complete")  
async def complete_generation(request: GenerationRequest):  
    """Alternative non-streaming completion endpoint"""
    result = ollama_service.complete_generation(request)
    return result.dict()

# =============================================================================
# MAIN ENTRY POINT 
# =============================================================================

def main():
    """Launch FastAPI application with uvicorn"""
    app_host = "0.0.0.0"
    app_port = PORT
    access_log = True
    
    logging.info("="*60)
    logging.info("Secure Python Code Generation LLM - Ollama API Ready")  
    logging.info(f"Serving at: http://localhost:{app_port}")  
    logging.info(f"Model: {MODEL_PATH}")  
    logging.info("="*60)
    
    # Run application with configurable uvicorn parameters  
    if torch.cuda.is_available():
        logging.info("CUDA device detected - optimized inference active")
        
    else:  
        logging.warning("No CUDA detected - running on CPU (slower)")
        
    logging.info("")
    print("Starting model service...")
    
    # Start API server with Uvicorn for production-ready async serving
    uvicorn.run(app, host=app_host, port=app_port, reload=False)


if __name__ == "__main__":
    main()
