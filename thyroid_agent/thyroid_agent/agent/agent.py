"""Thyroid ultrasound analysis agent using LangGraph StateGraph."""

import json
import operator
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, StateGraph


class AgentState(TypedDict):
    """
    State of the thyroid analysis agent.

    The messages list accumulates over time using operator.add,
    creating a conversation history.
    """

    messages: Annotated[List[AnyMessage], operator.add]


class ToolCallLog(TypedDict):
    """Structure for logging tool calls."""

    tool_call_id: str
    name: str
    args: Dict[str, Any]
    content: str
    timestamp: str


class ThyroidAgent:
    """
    Thyroid ultrasound analysis agent using LangGraph workflow.

    This agent orchestrates multiple medical image analysis tools to:
    1. Segment and classify thyroid nodules
    2. Analyze blood flow patterns (CDFI)
    3. Calculate pixel spacing for size measurements
    4. Extract radiomics features
    5. Assess TI-RADS diagnostic features
    6. Generate professional ultrasound reports

    The agent uses a StateGraph workflow:
        Entry → "process" → has_tool_calls? → "execute" → loop back
                                          └→ END (if no tool calls)
    """

    def __init__(
        self,
        model: BaseLanguageModel,
        tools: List[BaseTool],
        checkpointer: Any = None,
        system_prompt: str = "",
        log_tools: bool = True,
        log_dir: Optional[str] = "logs",
    ):
        """
        Initialize the thyroid analysis agent.

        Args:
            model: Language model for reasoning and tool calling
            tools: List of medical analysis tools
            checkpointer: State persistence (e.g., MemorySaver)
            system_prompt: System instructions for the agent
            log_tools: Whether to log tool calls to JSON
            log_dir: Directory for tool call logs
        """
        self.system_prompt = system_prompt
        self.log_tools = log_tools

        if log_tools:
            self.log_path = Path(log_dir)
            self.log_path.mkdir(parents=True, exist_ok=True)

        # Build workflow graph
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("process", self.process_request)
        workflow.add_node("execute", self.execute_tools)

        # Add edges
        workflow.add_conditional_edges(
            "process",
            self.has_tool_calls,
            {True: "execute", False: END},
        )
        workflow.add_edge("execute", "process")

        # Set entry point
        workflow.set_entry_point("process")

        # Compile workflow
        self.workflow = workflow.compile(checkpointer=checkpointer)

        # Store tools
        self.tools = {t.name: t for t in tools}

        # Bind tools to model
        self.model = model.bind_tools(tools)

        print(f"[ThyroidAgent] Initialized with {len(tools)} tools")

    def process_request(self, state: AgentState) -> Dict[str, List[AnyMessage]]:
        """
        Process the current state and invoke the language model.

        This is the "thinking" node where the model decides:
        - Whether to call tools
        - Which tools to call with what parameters
        - Or to generate the final report

        Args:
            state: Current agent state with message history

        Returns:
            Dictionary with new messages to add to state
        """
        messages = state["messages"]

        # Prepend system prompt if configured
        if self.system_prompt:
            messages = [SystemMessage(content=self.system_prompt)] + messages

        # Invoke model (it may decide to call tools)
        response = self.model.invoke(messages)

        return {"messages": [response]}

    def has_tool_calls(self, state: AgentState) -> bool:
        """
        Check if the last message contains tool calls.

        This is a conditional edge function that determines
        whether to execute tools or end the workflow.

        Args:
            state: Current agent state

        Returns:
            True if there are tool calls to execute, False otherwise
        """
        last_message = state["messages"][-1]
        return hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0

    def execute_tools(self, state: AgentState) -> Dict[str, List[ToolMessage]]:
        """
        Execute tool calls from the last message.

        Extracts tool calls from the model's response, executes them,
        and returns the results as ToolMessage objects.

        Args:
            state: Current agent state

        Returns:
            Dictionary with tool result messages to add to state
        """
        tool_calls = state["messages"][-1].tool_calls
        results = []

        print(f"\n[ThyroidAgent] Executing {len(tool_calls)} tool call(s)...")

        for call in tool_calls:
            tool_name = call["name"]
            print(f"  • Tool: {tool_name}")
            print(f"    Args: {json.dumps(call['args'], ensure_ascii=False)}")

            # Check if tool exists
            if tool_name not in self.tools:
                result = f"Error: Tool '{tool_name}' not found. Available tools: {list(self.tools.keys())}"
                print(f"    Result: {result}")
            else:
                try:
                    # Execute tool
                    tool_result = self.tools[tool_name].invoke(call["args"])

                    # Tool returns Tuple[Dict, Dict] - (output, metadata)
                    if isinstance(tool_result, tuple) and len(tool_result) == 2:
                        output, metadata = tool_result
                        result = str(output)
                    else:
                        result = str(tool_result)

                    print(f"    Result: Success")

                except Exception as e:
                    result = f"Error executing tool: {str(e)}"
                    print(f"    Result: {result}")

            # Create tool message
            results.append(
                ToolMessage(
                    tool_call_id=call["id"],
                    name=tool_name,
                    args=call["args"],
                    content=result,
                )
            )

        # Log tool calls if enabled
        if self.log_tools:
            self._save_tool_calls(results)

        return {"messages": results}

    def _save_tool_calls(self, tool_calls: List[ToolMessage]) -> None:
        """
        Save tool calls to JSON file for debugging and analysis.

        Args:
            tool_calls: List of tool messages to log
        """
        if not self.log_tools:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.log_path / f"tool_calls_{timestamp}.json"

        logs: List[ToolCallLog] = []
        for call in tool_calls:
            log_entry: ToolCallLog = {
                "tool_call_id": call.tool_call_id,
                "name": call.name,
                "args": call.args,
                "content": call.content,
                "timestamp": datetime.now().isoformat(),
            }
            logs.append(log_entry)

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=4, ensure_ascii=False)

        print(f"[ThyroidAgent] Tool calls logged to {filename}")

    def run(
        self,
        user_message: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Run the agent on a user message and return the final response.

        Args:
            user_message: User's input message
            config: Configuration dict (e.g., {"configurable": {"thread_id": "1"}})

        Returns:
            Final text response from the agent
        """
        # Initialize conversation
        messages = [{"role": "user", "content": user_message}]

        # Run workflow
        final_state = self.workflow.invoke(
            {"messages": messages},
            config=config or {},
        )

        # Extract final response
        return self._extract_final_response(final_state["messages"])

    def stream(
        self,
        user_message: str,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Stream agent execution with real-time updates.

        Args:
            user_message: User's input message
            config: Configuration dict

        Yields:
            Workflow events as they occur
        """
        messages = [{"role": "user", "content": user_message}]

        for event in self.workflow.stream(
            {"messages": messages},
            config=config or {},
        ):
            yield event

    def _extract_final_response(self, messages: List[AnyMessage]) -> str:
        """
        Extract the final text response from message history.

        Looks for the last assistant message that contains actual content
        (not tool calls). Also extracts content from <final_report> tags if present.

        Args:
            messages: List of all messages in the conversation

        Returns:
            Final response text
        """
        # Find last assistant message with content
        for message in reversed(messages):
            if hasattr(message, "role") and message.role == "assistant":
                if hasattr(message, "content") and message.content:
                    content = message.content

                    # Check for <final_report> tags
                    if "<final_report>" in content and "</final_report>" in content:
                        start = content.index("<final_report>") + len("<final_report>")
                        end = content.index("</final_report>")
                        return content[start:end].strip()

                    # Return content if substantial
                    if len(content) > 50 or any(
                        keyword in content
                        for keyword in ["超声", "结节", "甲状腺", "诊断", "提示", "建议"]
                    ):
                        return content.strip()

        return "No final response generated."
