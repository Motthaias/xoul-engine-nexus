import pytest
from unittest.mock import MagicMock, patch
from xoul_engine.engine import Engine
from xoul_engine.providers.openrouter import OpenRouterProvider

@pytest.fixture
def mock_config():
    return {
        "engine_name": "Test Engine",
        "provider": "Openrouter",
        "api_key": "test_key",
        "model_name": "test-model",
        "system_prompt": "Test system prompt",
        "max_context_length": 100,
        "sampling_parameters": {"temperature": 0.7}
    }

def test_engine_initialization(mock_config):
    engine = Engine(mock_config)
    assert isinstance(engine.provider, OpenRouterProvider)
    assert engine.provider.model == "test-model"
    assert engine.provider.system_prompt == "Test system prompt"
    assert engine.provider.sampling_parameters == {"temperature": 0.7}

@patch('xoul_engine.providers.openrouter.OpenAI')
def test_engine_run(mock_openai, mock_config):
    # Mock the OpenAI client and response
    mock_client = MagicMock()
    mock_openai.return_value = mock_client

    mock_response = MagicMock()
    mock_response.choices[0].message.content = "Test response"
    mock_client.chat.completions.create.return_value = mock_response

    engine = Engine(mock_config)
    response = engine.run("Hello")

    assert response == "Test response"

    # Verify the call arguments
    mock_client.chat.completions.create.assert_called_once()
    call_args = mock_client.chat.completions.create.call_args[1]
    assert call_args['model'] == "test-model"
    assert call_args['messages'][0]['content'] == "Test system prompt"
    assert call_args['messages'][1]['content'] == "Hello"
    assert call_args['temperature'] == 0.7
