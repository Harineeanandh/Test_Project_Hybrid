# tests/test_llm_integration.py
import os
import pytest
from dotenv import load_dotenv
from app.llm import produce_summary  
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Load environment variables from tests/.env
dotenv_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path)

@pytest.mark.integration
def test_llm_produce_summary():
    """
    Integration test for produce_summary() function.
    Requires a valid LLM_API_KEY in tests/.env.
    """
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        pytest.skip("LLM_API_KEY not set in environment or .env file")

    text = "OpenAI develops cutting-edge AI models for various applications."
    title = "AI Models by OpenAI"

    summary = produce_summary(text, title)
    
    # Basic checks
    assert summary is not None
    assert isinstance(summary, str)
    assert len(summary) > 0
    assert "OpenAI" in summary
