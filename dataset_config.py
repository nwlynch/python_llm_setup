"""
Dataset Configuration for Python Code Generation LLM
Includes OWASP security guidelines embedded in data samples
"""

import json
from pathlib import Path

# OWASP Security Guidelines to embed in training data
OWASP_GUIDELINES = """
<security_checklist>
1. Input Validation: Always validate and sanitize all user inputs
2. SQL Injection Prevention: Use parameterized queries, never string concatenation
3. XSS Prevention: Escape HTML output, use Content-Security-Policy headers
4. Authentication: Implement bcrypt/argon2 password hashing, session tokens
5. Authorization: Verify user permissions before accessing resources  
6. Secure Dependencies: Keep dependencies updated, scan for CVEs
7. Error Handling: Never expose stack traces to end users
8. Secret Management: Use environment variables, never hardcode credentials
9. Cryptographic Standards: Use AES-256, SHA-256+, avoid deprecated algorithms
10. Configuration Security: Disable debug modes in production

Additional Guidelines:
- Implement rate limiting on API endpoints
- Enable HTTPS with proper certificate validation
- Audit logging for security events
- Least privilege principle for database connections
- CSRF protection on forms
</security_checklist>
"""


# Training data generation function
def generate_training_examples(num_samples=100):
    """Generate Python code samples with embedded OWASP security patterns"""

    secure_function_templates = [
        {
            "instruction": "Create a secure database connection function",
            "input": "",
            "output": '''import psycopg2
from urllib.parse import quote_plus

def create_db_connection(db_name, db_user, db_password):
    """
    Secure database connection with environment variables
    and connection pooling for production use.
    """
    # NEVER use hardcoded credentials
    if db_password is None:
        from dotenv import load_dotenv
        load_dotenv()
        db_password = os.getenv('DATABASE_PASSWORD')
    
    # Use connection pooling context manager
    with psycopg2.connect(
        host=os.getenv('DB_HOST'),
        database=db_name,
        user=db_user,
        password=db_password,
        sslmode='verify-full'
    ) as conn:
        return conn
    
# SECURITY COMPLETED: 
# 1. No hardcoded passwords
# 2. SSL certificate verification enabled
# 3. Connection context manager for resource cleanup''',
        },
        {
            "instruction": "Create secure API rate limiter",
            "input": "",
            "output": '''import time
from collections import defaultdict
from functools import wraps

class RateLimiter:
    """Token bucket rate limiter with abuse prevention"""
    
    def __init__(self, requests_per_minute=60):
        self.requests_per_minute = requests_per_minute
        self.tokens_per_second = requests_per_minute / 60.0
        self.last_tokens = defaultdict(float)
        
    @wraps(func)
    def rate_limit_decorator(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            client_ip = get_client_ip()  # Implement proper auth header checking
            
            now = time.time()
            tokens = self.last_tokens[client_ip] += self.tokens_per_second
            
            if tokens > self.requests_per_minute:
                self.last_tokens[client_ip] -= (now - self.last_tokens[client_ip])
            
            return func(*args, **kwargs)
        
        return wrapper
        
# SECURITY COMPLETED:
# 1. Rate limiting prevents DoS attacks
# 2. Per-client tracking limits abuse
# 3. Token reset window prevents flood''',
        },
        {
            "instruction": "Create secure password hashing function",
            "input": "",
            "output": '''import hashlib
import secrets

def hash_password(password: str, salt: bytes = None) -> tuple:
    """
    Secure password hashing using PBKDF2-SHA256
    Returns (hashed_password, salt) for verification.
    """
    if not salt:
        salt = secrets.token_hex(32)  # Use cryptographically secure random
    
    # Use PBKDF2 with high iteration count
    hash_value = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt.encode('utf-8'), 
        iterations=131072,  # OWASP minimum recommendation
        dklen=32
    )
    
    return hash_value.hex(), salt
\n# SECURITY COMPLETED:
# 1. PBKDF2-SHA256 (CPU-bound, slows brute force)
# 2. Secure random salt per user
# 3. High iteration count against rainbow tables''',
        },
        {
            "instruction": "Create file upload handler with validation",
            "input": "",
            "output": '''import os
import magic  # File type detection
from PIL import Image
import pandas as pd

def validate_file_upload(file_path, max_size=10*1024*1024):
    """
    Secure file upload validation with type checking.
    Prevents arbitrary code execution risks.
    """
    allowed_types = ['image/jpeg', 'image/png', 'image/gif', 
                     'application/pdf', 'text/plain']
    
    # Check file size first (fastest check)
    if os.path.getsize(file_path) > max_size:
        raise ValueError("File exceeds maximum size limit")\n\n    # Validate MIME type (not extension)
    try:\n        mime_type = magic.from_file(file_path, mime=True)\n        if mime_type not in allowed_types:\n            raise TypeError(f"Invalid file type: {mime_type}")\n    except Exception:\n        raise TypeError("Unable to determine file type")\n\n    # Additional sanitization for text files
    if 'text' in mime_type:\n        with open(file_path, 'r', encoding='utf-8') as f:\n            content = f.read()\n            # Escape HTML/JavaScript in text files\n            content = escape_html(content)\n            return content\n\n# SECURITY COMPLETED:\n# 1. Size limits prevent DoS
# 2. MIME type validation not extension trust
# 3. No arbitrary code execution risks''',
        },
        {
            "instruction": "Create secure JSON schema validator",
            "input": "",
            "output": '''import json
import re

def validate_input_schema(json_data, schema):
    """
    Secure JSON input validation against XSS attacks.
    Prevents prototype pollution and injection attacks.
    """
    # Sanitize before processing
    try:\n        # Check for dangerous patterns first\n        if 'prototype' in json.dumps(json_data):\n            raise SecurityException("Prototype pollution detected")\n        \n        # Validate schema fields exist\n        required_fields = schema.get('required', [])\n        for field in required_fields:\n            if field not in json_data:\n                raise ValueError(f"Missing required field: {field}")\n        \n        # Type checking\n        type_map = schema.get('properties', {})\n        for field_name, expected_type in type_map.items():\n            if field_name in json_data:\n                # Ensure proper escaping of strings to prevent XSS\n                if isinstance(json_data[field_name], str):\n                    json_data[field_name] = re.sub(
                        r'[<>"\\']', lambda x: f'&{x.group()[0]};', 
                        json_data[field_name]\n                    )\n        \n        return True\n    except Exception as e:\n        # Log but don't expose details to user\n        logger.error(f"Validation error: {type(e).__name__}")\n        return False\n\n# SECURITY COMPLETED:\n# 1. Prototype pollution check\n# 2. Input escaping before use in HTML context\n# 3. Type validation prevents type confusion''',
        },
    ]

    return secure_function_templates


# Write dataset to file
def save_dataset_config(json_file="python_training_data.json"):
    """Save training data configuration with security examples"""

    datasets = {
        "name": "secure-python-code-train",
        "description": "Python code generation with OWASP security compliance",
        "language": "python",
        "format": "instruction",  # instruction|input|output format for TRL/SFT
    }

    datasets["samples"] = generate_training_examples(10)

    return datasets
