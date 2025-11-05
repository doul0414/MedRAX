"""Custom LangChain LLM wrapper for gpt-oss-20b with Harmony encoding."""

import json
from typing import Any, Dict, Iterator, List, Optional

import torch
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import Field
from transformers import AutoModelForCausalLM, AutoTokenizer

# Harmony imports
from openai_harmony import (
    Author,
    Conversation,
    DeveloperContent,
    HarmonyEncodingName,
    Message,
    ReasoningEffort,
    Role,
    StreamableParser,
    SystemContent,
    ToolDescription,
    load_harmony_encoding,
)


class GPTOss20BLLM(BaseChatModel):
    """
    Custom LangChain LLM wrapper for local gpt-oss-20b model with Harmony encoding.

    This wrapper bridges LangChain and Harmony:
    - Accepts LangChain messages and tools
    - Uses Harmony encoding for model communication
    - Supports gpt-oss-20b's reasoning capabilities
    - Returns LangChain-compatible messages with tool calls
    """

    model_name: str = Field(default="openai/gpt-oss-20b")
    max_new_tokens: int = Field(default=1500)
    temperature: float = Field(default=0.6)
    top_p: float = Field(default=0.6)
    reasoning_effort: str = Field(default="medium")
    device: str = Field(default="cuda")

    # Bound tools
    bound_tools: List[BaseTool] = Field(default_factory=list)

    # Internal attributes (not Pydantic fields)
    _model: Optional[Any] = None
    _tokenizer: Optional[Any] = None
    _encoding: Optional[Any] = None

    class Config:
        """Pydantic config."""
        arbitrary_types_allowed = True

    def __init__(self, **kwargs):
        """Initialize the gpt-oss-20b model with Harmony encoding."""
        super().__init__(**kwargs)
        self._load_model_and_encoding()

    def _load_model_and_encoding(self) -> None:
        """Load the gpt-oss-20b model and Harmony encoding."""
        if self._model is None:
            print(f"\n[GPT-OSS-20B] Loading model: {self.model_name}")

            # Load Harmony encoding
            self._encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
            print("[GPT-OSS-20B] Harmony encoding loaded")

            # Load tokenizer and model
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            self._model.eval()
            print("[GPT-OSS-20B] Model loaded successfully\n")

    @property
    def _llm_type(self) -> str:
        """Return identifier for this LLM."""
        return "gpt-oss-20b-harmony"

    def _convert_tools_to_harmony(
        self, tools: List[BaseTool]
    ) -> List[ToolDescription]:
        """Convert LangChain tools to Harmony ToolDescriptions."""
        harmony_tools = []

        for tool in tools:
            # Extract parameters from Pydantic schema
            schema = tool.args_schema.schema() if tool.args_schema else {}
            properties = schema.get("properties", {})
            required = schema.get("required", [])

            # Build parameters dict
            parameters = {
                "type": "object",
                "properties": properties,
                "required": required,
            }

            # Create Harmony tool description
            harmony_tool = ToolDescription.new(
                tool.name, tool.description, parameters=parameters
            )
            harmony_tools.append(harmony_tool)

        return harmony_tools

    def _convert_messages_to_harmony(
        self,
        messages: List[BaseMessage],
        tools: Optional[List[BaseTool]] = None,
    ) -> List[Message]:
        """Convert LangChain messages to Harmony messages."""
        harmony_messages = []

        # Add system message with reasoning effort
        system_messages = [m for m in messages if isinstance(m, SystemMessage)]
        if system_messages:
            system_content = (
                SystemContent.new()
                .with_reasoning_effort(
                    ReasoningEffort[self.reasoning_effort.upper()]
                )
                .with_conversation_start_date("2025-11-05")
            )
            harmony_messages.append(
                Message.from_role_and_content(Role.SYSTEM, system_content)
            )

        # Add developer message with tools (if any)
        if tools:
            harmony_tools = self._convert_tools_to_harmony(tools)
            developer_instructions = system_messages[0].content if system_messages else ""

            developer_content = (
                DeveloperContent.new()
                .with_instructions(developer_instructions)
                .with_function_tools(harmony_tools)
            )
            harmony_messages.append(
                Message.from_role_and_content(Role.DEVELOPER, developer_content)
            )

        # Convert other messages
        for msg in messages:
            if isinstance(msg, SystemMessage):
                # Already handled above
                continue
            elif isinstance(msg, HumanMessage):
                harmony_messages.append(
                    Message.from_role_and_content(Role.USER, msg.content)
                )
            elif isinstance(msg, AIMessage):
                harmony_messages.append(
                    Message.from_role_and_content(Role.ASSISTANT, msg.content)
                )
            elif isinstance(msg, ToolMessage):
                # Tool response
                author = Author.new(Role.TOOL, f"functions.{msg.name}")
                tool_msg = (
                    Message.from_author_and_content(author, msg.content)
                    .with_channel("commentary")
                )
                harmony_messages.append(tool_msg)

        return harmony_messages

    def _generate_with_harmony(
        self, harmony_messages: List[Message]
    ) -> List[int]:
        """Generate tokens using Harmony encoding."""
        # Create conversation
        conversation = Conversation.from_messages(harmony_messages)

        # Render to tokens
        input_ids = self._encoding.render_conversation_for_completion(
            conversation, Role.ASSISTANT
        )

        # Generate
        input_tensor = torch.tensor([input_ids], device=self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                input_tensor,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        # Extract new tokens
        new_tokens = outputs[0][len(input_ids):].tolist()

        # Remove EOS token if present
        if new_tokens and new_tokens[-1] == self._tokenizer.eos_token_id:
            new_tokens = new_tokens[:-1]

        return new_tokens

    def _parse_harmony_output(self, tokens: List[int]) -> Dict[str, Any]:
        """Parse Harmony-encoded output tokens."""
        parser = StreamableParser(self._encoding, role=Role.ASSISTANT)

        messages = []
        current_message = {
            "role": None,
            "channel": None,
            "content": "",
            "recipient": None,
            "content_type": None,
        }

        for token in tokens:
            parser.process(token)

            # Detect message boundary
            if (
                parser.current_role != current_message["role"]
                or parser.current_channel != current_message["channel"]
            ) and current_message["content"]:
                messages.append(current_message.copy())
                current_message = {
                    "role": parser.current_role,
                    "channel": parser.current_channel,
                    "content": parser.last_content_delta or "",
                    "recipient": parser.current_recipient,
                    "content_type": parser.current_content_type,
                }
            else:
                current_message["role"] = parser.current_role
                current_message["channel"] = parser.current_channel
                if parser.last_content_delta:
                    current_message["content"] += parser.last_content_delta
                current_message["recipient"] = parser.current_recipient
                current_message["content_type"] = parser.current_content_type

        # Add last message
        if current_message["content"]:
            messages.append(current_message)

        return {
            "messages": messages,
            "full_content": "".join(m["content"] for m in messages),
        }

    def _extract_tool_calls(self, parsed_output: Dict) -> List[ToolCall]:
        """Extract tool calls from parsed Harmony output."""
        tool_calls = []

        for msg in parsed_output["messages"]:
            # Tool calls have recipient starting with "functions."
            if (
                msg["channel"] in ["commentary", "analysis"]
                and msg["recipient"]
                and msg["recipient"].startswith("functions.")
            ):
                tool_name = msg["recipient"].replace("functions.", "")
                content = msg["content"].strip()

                try:
                    # Parse JSON arguments
                    arguments = json.loads(content)

                    tool_calls.append(
                        ToolCall(
                            name=tool_name,
                            args=arguments,
                            id=f"call_{hash(content) & 0xFFFFFFFF:08x}",
                        )
                    )
                except json.JSONDecodeError:
                    print(f"[GPT-OSS-20B] Failed to parse tool call: {content}")

        return tool_calls

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Generate response using gpt-oss-20b with Harmony encoding."""
        # Use bound tools
        tools = self.bound_tools if self.bound_tools else []

        # Convert to Harmony format
        harmony_messages = self._convert_messages_to_harmony(messages, tools)

        # Generate tokens
        new_tokens = self._generate_with_harmony(harmony_messages)

        # Parse output
        parsed_output = self._parse_harmony_output(new_tokens)

        # Extract tool calls
        tool_calls = self._extract_tool_calls(parsed_output)

        # Create AIMessage
        ai_message = AIMessage(
            content=parsed_output["full_content"],
            tool_calls=tool_calls if tool_calls else None,
        )

        # Return ChatResult
        generation = ChatGeneration(message=ai_message)
        return ChatResult(generations=[generation])

    def bind_tools(self, tools: List[BaseTool]) -> "GPTOss20BLLM":
        """
        Bind tools to this LLM.

        This creates a new instance with tools stored for use during generation.
        """
        # Create a copy with tools using Pydantic's copy
        return self.copy(update={"bound_tools": tools})

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGeneration]:
        """Stream not implemented for this model."""
        # For now, use non-streaming generation
        result = self._generate(messages, stop, run_manager, **kwargs)
        yield result.generations[0]
