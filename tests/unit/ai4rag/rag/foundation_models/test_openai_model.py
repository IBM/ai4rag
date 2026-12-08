# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------

from unittest.mock import MagicMock

import httpx
import pytest
from openai import APITimeoutError
from pydantic import ValidationError

from ai4rag.rag.foundation_models.openai_model import (
    OpenAIFoundationModel,
    OpenAIModelParameters,
)
from ai4rag.utils.constants import ChatGenerationConstants


class TestModelParameters:
    """Test suite for OpenAIModelParameters class."""

    def test_default_values(self):
        """Test OpenAIModelParameters with default values."""
        params = OpenAIModelParameters()
        assert params.max_completion_tokens == ChatGenerationConstants.MAX_COMPLETION_TOKENS
        assert params.temperature == ChatGenerationConstants.TEMPERATURE

    def test_custom_values(self):
        """Test OpenAIModelParameters with custom valid values."""
        params = OpenAIModelParameters(max_completion_tokens=1024, temperature=0.5)
        assert params.max_completion_tokens == 1024
        assert params.temperature == 0.5

    def test_max_completion_tokens_positive(self):
        """Test that max_completion_tokens must be positive."""
        params = OpenAIModelParameters(max_completion_tokens=1)
        assert params.max_completion_tokens == 1

    def test_max_completion_tokens_zero_invalid(self):
        """Test that max_completion_tokens cannot be zero."""
        with pytest.raises(ValidationError) as exc_info:
            OpenAIModelParameters(max_completion_tokens=0)
        assert "greater than 0" in str(exc_info.value).lower()

    def test_max_completion_tokens_negative_invalid(self):
        """Test that max_completion_tokens cannot be negative."""
        with pytest.raises(ValidationError) as exc_info:
            OpenAIModelParameters(max_completion_tokens=-100)
        assert "greater than 0" in str(exc_info.value).lower()

    def test_temperature_minimum_boundary(self):
        """Test temperature at minimum boundary (0)."""
        params = OpenAIModelParameters(temperature=0.0)
        assert params.temperature == 0.0

    def test_temperature_maximum_boundary(self):
        """Test temperature at maximum boundary (1)."""
        params = OpenAIModelParameters(temperature=1.0)
        assert params.temperature == 1.0

    def test_temperature_below_minimum_invalid(self):
        """Test that temperature below 0 is invalid."""
        with pytest.raises(ValidationError) as exc_info:
            OpenAIModelParameters(temperature=-0.1)
        assert "greater than or equal to 0" in str(exc_info.value).lower()

    def test_temperature_above_maximum_invalid(self):
        """Test that temperature above 1 is invalid."""
        with pytest.raises(ValidationError) as exc_info:
            OpenAIModelParameters(temperature=1.1)
        assert "less than or equal to 1" in str(exc_info.value).lower()

    def test_max_completion_tokens_float_invalid(self):
        """Test that max_completion_tokens must be an integer."""
        with pytest.raises(ValidationError) as exc_info:
            OpenAIModelParameters(max_completion_tokens=100.5)
        assert "int" in str(exc_info.value).lower()

    def test_temperature_int_coerced_to_float(self):
        """Test that integer temperature values are accepted and coerced to float."""
        params = OpenAIModelParameters(temperature=0)
        assert params.temperature == 0.0
        assert isinstance(params.temperature, float)


class TestChatTimeoutFallback:
    @staticmethod
    def _timeout_error() -> APITimeoutError:
        return APITimeoutError(request=httpx.Request("POST", "http://localhost"))

    def test_fallback_can_be_disabled_for_callers_that_own_their_retries(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = self._timeout_error()
        model = OpenAIFoundationModel(client=client, model_id="test-model")

        with pytest.raises(APITimeoutError):
            model.chat([{"role": "user", "content": "Extract entities."}], fallback_on_timeout=False)

        client.chat.completions.create.assert_called_once()
        client.with_options.assert_not_called()

    @pytest.mark.parametrize(
        "max_tokens, temp",
        [
            (1, 0.0),
            (2048, 1.0),
            (512, 0.5),
            (4096, 0.2),
            (100, 0.8),
        ],
    )
    def test_valid_parameter_combinations(self, max_tokens, temp):
        """Parameterized test for valid parameter combinations."""
        params = OpenAIModelParameters(max_completion_tokens=max_tokens, temperature=temp)
        assert params.max_completion_tokens == max_tokens
        assert params.temperature == temp


class TestOpenAIFoundationModel:
    """Test suite for OpenAIFoundationModel class."""

    @pytest.fixture
    def mock_openai_client(self, mocker):
        """Create a mock OpenAI client."""
        mock_client = mocker.MagicMock()
        mock_response = mocker.MagicMock()
        mock_response.choices = [mocker.MagicMock()]
        mock_response.choices[0].message.content = "Test response from model"
        mock_client.chat.completions.create.return_value = mock_response
        return mock_client

    @pytest.fixture
    def valid_user_message_template(self):
        """Return a valid user message template."""
        return "Question: {question}\nReferences: {reference_documents}"

    @pytest.fixture
    def valid_context_template(self):
        """Return a valid context template."""
        return "Document: {document}"

    @pytest.fixture
    def valid_system_message(self):
        """Return a valid system message."""
        return "You are a helpful assistant."

    @pytest.fixture
    def model_with_dict_params(
        self, mock_openai_client, valid_user_message_template, valid_context_template, valid_system_message
    ):
        """Create a OpenAIFoundationModel with dict parameters."""
        return OpenAIFoundationModel(
            model_id="test-model-id",
            params={"max_completion_tokens": 1024, "temperature": 0.3},
            client=mock_openai_client,
            user_message_text=valid_user_message_template,
            context_template_text=valid_context_template,
            system_message_text=valid_system_message,
        )

    @pytest.fixture
    def model_with_model_params(
        self, mock_openai_client, valid_user_message_template, valid_context_template, valid_system_message
    ):
        """Create a OpenAIFoundationModel with OpenAIModelParameters."""
        params = OpenAIModelParameters(max_completion_tokens=512, temperature=0.7)
        return OpenAIFoundationModel(
            model_id="test-model-id",
            params=params,
            client=mock_openai_client,
            user_message_text=valid_user_message_template,
            context_template_text=valid_context_template,
            system_message_text=valid_system_message,
        )

    @pytest.fixture
    def model_with_none_params(
        self, mock_openai_client, valid_user_message_template, valid_context_template, valid_system_message
    ):
        """Create a OpenAIFoundationModel with None parameters."""
        return OpenAIFoundationModel(
            model_id="test-model-id",
            params=None,
            client=mock_openai_client,
            user_message_text=valid_user_message_template,
            context_template_text=valid_context_template,
            system_message_text=valid_system_message,
        )

    def test_init_with_dict_params(self, model_with_dict_params, mock_openai_client):
        """Test initialization with dict parameters."""
        assert model_with_dict_params.model_id == "test-model-id"
        assert isinstance(model_with_dict_params.params, OpenAIModelParameters)
        assert model_with_dict_params.params.max_completion_tokens == 1024
        assert model_with_dict_params.params.temperature == 0.3
        assert model_with_dict_params.client == mock_openai_client
        assert "question" in model_with_dict_params.user_message_text
        assert "document" in model_with_dict_params.context_template_text

    def test_init_with_model_parameters(self, model_with_model_params, mock_openai_client):
        """Test initialization with OpenAIModelParameters object."""
        assert model_with_model_params.model_id == "test-model-id"
        assert isinstance(model_with_model_params.params, OpenAIModelParameters)
        assert model_with_model_params.params.max_completion_tokens == 512
        assert model_with_model_params.params.temperature == 0.7
        assert model_with_model_params.client == mock_openai_client

    def test_init_with_none_params(self, model_with_none_params, mock_openai_client):
        """Test initialization with None parameters uses defaults."""
        assert model_with_none_params.model_id == "test-model-id"
        assert isinstance(model_with_none_params.params, OpenAIModelParameters)
        assert model_with_none_params.params.max_completion_tokens == ChatGenerationConstants.MAX_COMPLETION_TOKENS
        assert model_with_none_params.params.temperature == ChatGenerationConstants.TEMPERATURE
        assert model_with_none_params.client == mock_openai_client

    def test_user_message_text_custom(self, mock_openai_client, valid_context_template, valid_system_message):
        """Test that custom user_message_text is used when provided."""
        custom_template = "Custom question: {question} and refs: {reference_documents}"
        model = OpenAIFoundationModel(
            model_id="test-model",
            params=None,
            client=mock_openai_client,
            user_message_text=custom_template,
            context_template_text=valid_context_template,
            system_message_text=valid_system_message,
        )
        assert model.user_message_text == custom_template

    def test_user_message_text_default_when_none(
        self, mock_openai_client, valid_context_template, valid_system_message, mocker
    ):
        """Test that default user_message_text is used when None is provided."""
        mock_get_user_message = mocker.patch(
            "ai4rag.rag.foundation_models.base_model.get_user_message_text",
            return_value="Default user message: {question} {reference_documents}",
        )
        model = OpenAIFoundationModel(
            model_id="llama-3-70b",
            params=None,
            client=mock_openai_client,
            user_message_text=None,
            context_template_text=valid_context_template,
            system_message_text=valid_system_message,
        )
        mock_get_user_message.assert_called_once_with(model_name="llama-3-70b", language="auto")
        assert "Default user message" in model.user_message_text

    def test_context_template_text_custom(self, mock_openai_client, valid_user_message_template, valid_system_message):
        """Test that custom context_template_text is used when provided."""
        custom_template = "Custom: {document}"
        model = OpenAIFoundationModel(
            model_id="test-model",
            params=None,
            client=mock_openai_client,
            user_message_text=valid_user_message_template,
            context_template_text=custom_template,
            system_message_text=valid_system_message,
        )
        assert model.context_template_text == custom_template

    def test_context_template_text_default_when_none(
        self, mock_openai_client, valid_user_message_template, valid_system_message, mocker
    ):
        """Test that default context_template_text is used when None is provided."""
        mock_get_context_template = mocker.patch(
            "ai4rag.rag.foundation_models.base_model.get_context_template_text",
            return_value="Default: {document}",
        )
        model = OpenAIFoundationModel(
            model_id="granite-13b",
            params=None,
            client=mock_openai_client,
            user_message_text=valid_user_message_template,
            context_template_text=None,
            system_message_text=valid_system_message,
        )
        mock_get_context_template.assert_called_once_with()
        assert "Default" in model.context_template_text

    def test_system_message_text_assignment(
        self, mock_openai_client, valid_user_message_template, valid_context_template
    ):
        """Test that system_message_text is properly assigned."""
        system_msg = "Custom system message"
        model = OpenAIFoundationModel(
            model_id="test-model",
            params=None,
            client=mock_openai_client,
            user_message_text=valid_user_message_template,
            context_template_text=valid_context_template,
            system_message_text=system_msg,
        )
        assert model.system_message_text == system_msg

    def test_chat_method(self, model_with_dict_params, mock_openai_client):
        """Test that chat method calls client correctly and returns response."""
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "What is AI?"},
        ]

        response = model_with_dict_params.chat(messages)

        # Verify the client was called
        mock_openai_client.chat.completions.create.assert_called_once()
        call_args = mock_openai_client.chat.completions.create.call_args

        # Verify model_id was passed
        assert call_args.kwargs["model"] == "test-model-id"

        # Verify messages were passed correctly
        passed_messages = call_args.kwargs["messages"]
        assert len(passed_messages) == 2
        assert passed_messages[0]["role"] == "system"
        assert passed_messages[0]["content"] == "You are helpful"
        assert passed_messages[1]["role"] == "user"
        assert passed_messages[1]["content"] == "What is AI?"

        # Verify response - should return choices list
        assert len(response) == 1
        assert response[0].message.content == "Test response from model"

    def test_chat_method_extracts_content(self, model_with_dict_params, mock_openai_client):
        """Test that chat method correctly returns choices from response."""
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "user"},
        ]
        response = model_with_dict_params.chat(messages)
        assert len(response) == 1
        assert response[0].message.content == "Test response from model"

    def test_chat_with_different_messages(self, model_with_dict_params, mock_openai_client):
        """Test chat with different message combinations."""
        test_cases = [
            [{"role": "system", "content": "System prompt 1"}, {"role": "user", "content": "User query 1"}],
            [{"role": "system", "content": ""}, {"role": "user", "content": "User query 2"}],
            [{"role": "system", "content": "System prompt 3"}, {"role": "user", "content": ""}],
            [{"role": "system", "content": "Multi\nline\nsystem"}, {"role": "user", "content": "Multi\nline\nuser"}],
        ]

        for test_messages in test_cases:
            model_with_dict_params.chat(test_messages)
            call_args = mock_openai_client.chat.completions.create.call_args
            passed_messages = call_args.kwargs["messages"]
            assert passed_messages[0]["content"] == test_messages[0]["content"]
            assert passed_messages[1]["content"] == test_messages[1]["content"]

    def test_invalid_user_message_template_missing_placeholder(
        self, mock_openai_client, valid_context_template, valid_system_message
    ):
        """Test that invalid user_message_text raises validation error."""
        invalid_template = "Only question: {question}"  # Missing reference_documents
        with pytest.raises(ValueError) as exc_info:
            OpenAIFoundationModel(
                model_id="test-model",
                params=None,
                client=mock_openai_client,
                user_message_text=invalid_template,
                context_template_text=valid_context_template,
                system_message_text=valid_system_message,
            )
        assert "Incorrect number of placeholders" in str(exc_info.value)

    def test_invalid_user_message_template_wrong_placeholder(
        self, mock_openai_client, valid_context_template, valid_system_message
    ):
        """Test that invalid placeholder in user_message_text raises validation error."""
        invalid_template = "Question: {question} Context: {document}"
        with pytest.raises(ValueError) as exc_info:
            OpenAIFoundationModel(
                model_id="test-model",
                params=None,
                client=mock_openai_client,
                user_message_text=invalid_template,
                context_template_text=valid_context_template,
                system_message_text=valid_system_message,
            )
        assert "unexpected placeholder" in str(exc_info.value)

    def test_invalid_context_template_missing_placeholder(
        self, mock_openai_client, valid_user_message_template, valid_system_message
    ):
        """Test that invalid context_template_text raises validation error."""
        invalid_template = "No placeholder here"
        with pytest.raises(ValueError) as exc_info:
            OpenAIFoundationModel(
                model_id="test-model",
                params=None,
                client=mock_openai_client,
                user_message_text=valid_user_message_template,
                context_template_text=invalid_template,
                system_message_text=valid_system_message,
            )
        assert "Incorrect number of placeholders" in str(exc_info.value)

    def test_invalid_context_template_wrong_placeholder(
        self, mock_openai_client, valid_user_message_template, valid_system_message
    ):
        """Test that wrong placeholder in context_template_text raises validation error."""
        invalid_template = "Context: {question}"  # Wrong placeholder for context_template
        with pytest.raises(ValueError) as exc_info:
            OpenAIFoundationModel(
                model_id="test-model",
                params=None,
                client=mock_openai_client,
                user_message_text=valid_user_message_template,
                context_template_text=invalid_template,
                system_message_text=valid_system_message,
            )
        assert "unexpected placeholder" in str(exc_info.value)

    def test_model_inherits_from_foundation_model(self, model_with_dict_params):
        """Test that OpenAIFoundationModel inherits BaseFoundationModel methods."""
        # Test __repr__
        assert repr(model_with_dict_params) == "test-model-id"

        # Test __str__
        assert str(model_with_dict_params) == "test-model-id"

        # Test __hash__
        assert hash(model_with_dict_params) == hash("test-model-id")

    def test_model_equality(
        self, mock_openai_client, valid_user_message_template, valid_context_template, valid_system_message
    ):
        """Test that models with same model_id are equal."""
        model1 = OpenAIFoundationModel(
            model_id="same-id",
            params=None,
            client=mock_openai_client,
            user_message_text=valid_user_message_template,
            context_template_text=valid_context_template,
            system_message_text=valid_system_message,
        )
        model2 = OpenAIFoundationModel(
            model_id="same-id",
            params={"different": "params"},
            client=mock_openai_client,
            user_message_text=valid_user_message_template,
            context_template_text=valid_context_template,
            system_message_text=valid_system_message,
        )
        assert model1 == model2

    @pytest.mark.parametrize(
        "model_id",
        [
            "llama-3-70b",
            "granite-13b-instruct-v2",
            "mistral-7b",
            "gpt-4",
        ],
    )
    def test_various_model_ids(
        self, mock_openai_client, valid_user_message_template, valid_context_template, valid_system_message, model_id
    ):
        """Test initialization with various model IDs."""
        model = OpenAIFoundationModel(
            model_id=model_id,
            params=None,
            client=mock_openai_client,
            user_message_text=valid_user_message_template,
            context_template_text=valid_context_template,
            system_message_text=valid_system_message,
        )
        assert model.model_id == model_id
