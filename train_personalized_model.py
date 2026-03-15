# train_personalized_model.py
"""
Script for training model with custom personality/persona after base fine-tuning
This runs AFTER you have trained your base Python security model, and then
injection the personalized voice/persona.

Usage:
    python train_personalized_model.py --persona_file persona.json

Output saves to new directory while keeping base model intact.
"""

from trl import SFTTrainer, SFTConfig


def load_persona_config(
    persona_file="D:\\src\\myLLM\\python_llm_setup\\config\\custom_persona.json",
    voice_profile=None,
):
    """Load custom personality configuration from JSON file or env vars."""
    import os

    persona = {
        "name": os.getenv("PERSONA_NAME", "TheSecurityPythonMaster"),
        "voice_tone": os.getenv(
            "CUSTOM_VOICE_TONE",
            "professional yet approachable (like a helpful Python mentor)",
        ),
        "attributes": {
            "thorough_detail_oriented": True,
            "security_focused": True,
            "educational_but_direct": True,
            "loves_clean_code": True,
            "never_compromises_owasp": True,
        },
    }

    return persona
