# Migration Guide: Harmony → LangChain

This guide helps you understand the key differences between your original Harmony-based implementation and the new LangChain-based architecture.

## Table of Contents

- [Architecture Comparison](#architecture-comparison)
- [Code Structure Changes](#code-structure-changes)
- [Tool Definition Migration](#tool-definition-migration)
- [Agent Workflow Changes](#agent-workflow-changes)
- [Configuration Changes](#configuration-changes)
- [Usage Examples](#usage-examples)

---

## Architecture Comparison

### Original (Harmony-based)

```python
# Single monolithic file with custom message parsing
from openai_harmony import (
    HarmonyEncodingName,
    load_harmony_encoding,
    Conversation,
    Message,
    Role,
    StreamableParser,
)

class ThyroidReportAgent:
    def __init__(self, config):
        self.encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
        self.tools = create_harmony_tools()

    def generate_report(self, image_paths):
        # Manual token generation and parsing
        new_tokens = self._generate_tokens(conversation)
        parsed_messages = self._parse_messages_with_streaming(new_tokens)
        tool_call = self._extract_tool_call(parsed_messages)
```

### New (LangChain-based)

```python
# Modular architecture with LangGraph workflow
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

class ThyroidAgent:
    def __init__(self, model, tools):
        # Build StateGraph workflow
        workflow = StateGraph(AgentState)
        workflow.add_node("process", self.process_request)
        workflow.add_node("execute", self.execute_tools)
        workflow.add_conditional_edges("process", self.has_tool_calls, {...})
        self.workflow = workflow.compile()

        # Bind tools to model
        self.model = model.bind_tools(tools)
```

**Key Benefits:**
- ✅ Standard LangChain ecosystem integration
- ✅ Built-in tool calling support
- ✅ State persistence with checkpointing
- ✅ Native streaming support
- ✅ Modular, maintainable code structure

---

## Code Structure Changes

### Original Structure

```
thyroid_agent_harmony_optimized.py  (1 file, ~1500 lines)
├── ToolConfig class
├── create_harmony_tools()
├── ThyroidAnalysisTools class
│   ├── segment_and_classify_nodule()
│   ├── analyze_cdfi_blood_flow()
│   ├── calculate_pixel_spacing()
│   ├── extract_nodule_features()
│   └── diagnose_tirads_features()
├── ThyroidReportAgent class
└── main()
```

### New Structure

```
thyroid_agent/  (Modular package)
├── thyroid_agent/
│   ├── agent/
│   │   └── agent.py                 # ThyroidAgent class
│   ├── tools/
│   │   ├── segmentation.py          # SegmentationClassificationTool
│   │   ├── cdfi.py                  # CDFIAnalysisTool
│   │   ├── spacing.py               # PixelSpacingTool
│   │   ├── radiomics.py             # RadiomicsExtractionTool
│   │   └── tirads.py                # TIRADSFeaturesTool
│   ├── utils/
│   │   └── config.py                # Configuration utilities
│   └── docs/
│       └── system_prompts.txt       # System prompts
├── main.py                          # Entry point with factory
└── config.json                      # JSON configuration
```

**Benefits:**
- ✅ Each tool is a separate, testable module
- ✅ Clear separation of concerns
- ✅ Easy to add/remove tools
- ✅ Better code reusability

---

## Tool Definition Migration

### Original: Harmony ToolDescription

```python
def create_harmony_tools() -> List[ToolDescription]:
    return [
        ToolDescription.new(
            "segment_and_classify_nodule",
            "对甲状腺超声图像进行结节分割和良恶性分类...",
            parameters={
                "type": "object",
                "properties": {
                    "image_index": {
                        "type": "integer",
                        "description": "要分析的图像索引(从0开始)"
                    }
                },
                "required": ["image_index"]
            }
        ),
        # ... more tools
    ]

# Tool implementation in separate class
class ThyroidAnalysisTools:
    def segment_and_classify_nodule(self, image_index: int):
        # Implementation
        return result
```

### New: LangChain BaseTool

```python
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

# Input schema with Pydantic
class SegmentationInput(BaseModel):
    image_index: int = Field(
        ...,
        description="Index of the image to analyze (0-based)"
    )

# Tool class inheriting BaseTool
class SegmentationClassificationTool(BaseTool):
    name: str = "segment_and_classify_nodule"
    description: str = "Performs thyroid nodule segmentation..."
    args_schema: Type[BaseModel] = SegmentationInput

    # Tool-specific attributes
    model: Optional[Any] = None
    device: str = "cuda"

    def __init__(self, model_checkpoint, model_dir, image_paths, **kwargs):
        super().__init__(**kwargs)
        # Initialize tool

    def _run(self, image_index: int, run_manager=None):
        """Execute tool - returns (output_dict, metadata_dict)"""
        # Implementation
        return output, metadata

    async def _arun(self, image_index: int, run_manager=None):
        """Async version"""
        return self._run(image_index)
```

**Key Changes:**
1. **Input Validation**: Pydantic `BaseModel` instead of JSON schema
2. **Tool Interface**: Inherit from `BaseTool` with `_run()` and `_arun()` methods
3. **Return Format**: `Tuple[Dict, Dict]` - (output, metadata)
4. **Lazy Loading**: Models loaded in `_run()` instead of `__init__()`

---

## Agent Workflow Changes

### Original: Manual Token Processing

```python
class ThyroidReportAgent:
    def generate_report(self, image_paths, max_iterations=15):
        messages = [system_msg, developer_msg, user_msg]

        for iteration in range(max_iterations):
            # 1. Generate tokens
            new_tokens = self._generate_tokens(conversation)

            # 2. Parse with StreamableParser
            parsed_messages = self._parse_messages_with_streaming(new_tokens)

            # 3. Extract tool call manually
            tool_call = self._extract_tool_call(parsed_messages)

            if tool_call:
                # 4. Execute tool manually
                tool_name, arguments = tool_call
                result = tool_map[tool_name](**arguments)

                # 5. Create tool response message manually
                tool_response = self._create_tool_response_message(tool_name, result)
                messages.append(tool_response)
            else:
                # 6. Extract final report manually
                final_report = self._extract_final_report(parsed_messages)
                if final_report:
                    return final_report
```

### New: LangGraph StateGraph

```python
class ThyroidAgent:
    def __init__(self, model, tools, ...):
        # Build workflow graph
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("process", self.process_request)
        workflow.add_node("execute", self.execute_tools)

        # Add edges
        workflow.add_conditional_edges(
            "process",
            self.has_tool_calls,
            {True: "execute", False: END}
        )
        workflow.add_edge("execute", "process")

        # Set entry point and compile
        workflow.set_entry_point("process")
        self.workflow = workflow.compile(checkpointer=checkpointer)

        # Bind tools to model (automatic tool calling)
        self.model = model.bind_tools(tools)

    def process_request(self, state: AgentState):
        """LLM decides what to do (automatic)"""
        messages = state["messages"]
        response = self.model.invoke(messages)  # Model handles tool calls
        return {"messages": [response]}

    def execute_tools(self, state: AgentState):
        """Execute tools (automatic)"""
        tool_calls = state["messages"][-1].tool_calls
        results = []
        for call in tool_calls:
            result = self.tools[call["name"]].invoke(call["args"])
            results.append(ToolMessage(...))
        return {"messages": results}

    def run(self, user_message):
        """Simple execution"""
        final_state = self.workflow.invoke({"messages": [user_message]})
        return self._extract_final_response(final_state["messages"])
```

**Workflow Diagram:**

```
Original (Manual):
User Input → Generate Tokens → Parse Tokens → Extract Tool Call → Execute → Repeat

New (Automatic):
User Input → "process" node → has_tool_calls? → "execute" node → Loop → END
                  ↓                                    ↓
              (LLM decides)                      (Auto execute)
```

**Benefits:**
- ✅ Automatic tool calling (no manual parsing)
- ✅ Built-in state management
- ✅ Clear workflow visualization
- ✅ Easier debugging

---

## Configuration Changes

### Original: Python Dataclass

```python
@dataclass
class ToolConfig:
    SEGMENTATION_MODEL_DIR: str = "/path/to/segmentation_model"
    SEGMENTATION_CHECKPOINT: str = "/path/to/checkpoint.pth"
    CDFI_TOOL_DIR: str = "/path/to/cdfi_tool"
    # ... many fields

    @classmethod
    def from_json(cls, filepath: str):
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)

# Usage
config = ToolConfig.from_json('./agent_config2.json')
agent = ThyroidReportAgent(config)
```

### New: JSON + Utility Functions

```json
// config.json
{
  "segmentation_model_checkpoint": "/path/to/checkpoint.pth",
  "segmentation_model_dir": "/path/to/model",
  "cdfi_tool_dir": "/path/to/cdfi_tool",
  "device": "cuda",
  "temperature": 0.7
}
```

```python
from thyroid_agent.utils import load_config, validate_config

# Load and validate
config = load_config("config.json")
validate_config(config)

# Use in initialization
agent, tools = initialize_agent(
    config_path="config.json",
    prompt_file="prompts.txt",
    image_paths=image_paths,
    model="gpt-4o"
)
```

**Benefits:**
- ✅ Standard JSON format
- ✅ Validation utilities
- ✅ Easier to edit
- ✅ Environment variable support

---

## Usage Examples

### Original Usage

```python
# main.py
from thyroid_agent_harmony_optimized import ToolConfig, ThyroidReportAgent

def main():
    config = ToolConfig.from_json('./agent_config2.json')
    agent = ThyroidReportAgent(config)

    image_paths = ["/path/img1.jpg", "/path/img2.jpg"]

    report = agent.generate_report(
        image_paths,
        max_iterations=15,
        verbose=True
    )

    print(report)

if __name__ == "__main__":
    main()
```

### New Usage (Command Line)

```bash
# Simple usage
python main.py --image-dir /data/images --config config.json

# With options
python main.py \
  --images img1.jpg img2.jpg \
  --config config.json \
  --model gpt-4o \
  --tools SegmentationClassificationTool TIRADSFeaturesTool \
  --output ./reports
```

### New Usage (Programmatic)

```python
from thyroid_agent.main import initialize_agent, get_image_paths

# Get images
image_paths = get_image_paths(image_dir="/data/images")

# Initialize agent
agent, tools = initialize_agent(
    config_path="config.json",
    prompt_file="thyroid_agent/docs/system_prompts.txt",
    image_paths=image_paths,
    model="gpt-4o",
    temperature=0.7,
)

# Run analysis
report = agent.run(
    f"请分析这 {len(image_paths)} 张甲状腺超声图像并生成诊断报告。",
    config={"configurable": {"thread_id": "demo_001"}}
)

print(report)
```

### New Usage (Streaming)

```python
# Stream for real-time updates
for event in agent.stream(
    user_message,
    config={"configurable": {"thread_id": "demo_001"}}
):
    if "process" in event:
        # LLM response
        print(f"[Agent]: {event['process']['messages'][-1].content}")

    elif "execute" in event:
        # Tool execution
        for msg in event["execute"]["messages"]:
            print(f"[Tool: {msg.name}] Executed")
```

---

## Migration Checklist

### 1. Install Dependencies

```bash
pip install langchain-core langchain-openai langgraph
pip install pydantic torch torchvision
```

### 2. Update Configuration

- [ ] Convert `ToolConfig` dataclass to `config.json`
- [ ] Move system prompts to `system_prompts.txt`
- [ ] Set `OPENAI_API_KEY` environment variable

### 3. Migrate Tool Implementations

For each tool:
- [ ] Create new file in `thyroid_agent/tools/`
- [ ] Define Pydantic input schema
- [ ] Create `BaseTool` subclass
- [ ] Implement `_run()` method
- [ ] Update return format to `Tuple[Dict, Dict]`

### 4. Update Main Script

- [ ] Use `initialize_agent()` factory
- [ ] Replace `generate_report()` with `agent.run()`
- [ ] Update error handling
- [ ] Test with sample images

### 5. Verify Functionality

- [ ] Test each tool individually
- [ ] Test complete workflow
- [ ] Verify report output format
- [ ] Check tool call logging

---

## Key Advantages of New Implementation

| Feature | Original | New |
|---------|----------|-----|
| **Framework** | Custom Harmony | Standard LangChain |
| **Tool Binding** | Manual | Automatic (`bind_tools`) |
| **State Management** | Manual | Built-in (`AgentState`) |
| **Streaming** | Custom parser | Native support |
| **Checkpointing** | ❌ Not available | ✅ `MemorySaver` |
| **Code Organization** | Monolithic | Modular |
| **Testing** | Difficult | Easy (isolated tools) |
| **Debugging** | Complex | Clear workflow |
| **Community Support** | Limited | Extensive |
| **Future Updates** | Manual | Automatic (LangChain) |

---

## Troubleshooting

### Issue: Tools not being called

**Original behavior**: Manual tool extraction from parsed messages
**New behavior**: Automatic via `model.bind_tools()`

**Solution**: Ensure tool descriptions are clear and model is correctly bound:
```python
self.model = model.bind_tools(tools)  # Must bind tools!
```

### Issue: Different output format

**Original**: Custom message parsing
**New**: Standard `ToolMessage` format

**Solution**: Tools should return `Tuple[Dict, Dict]`:
```python
def _run(self, ...):
    output = {"result": ...}
    metadata = {"status": "completed"}
    return output, metadata  # Not just output!
```

### Issue: State not persisting

**Original**: No state persistence
**New**: Optional checkpointing

**Solution**: Use `MemorySaver` for state persistence:
```python
from langgraph.checkpoint.memory import MemorySaver

agent = ThyroidAgent(
    model=llm,
    tools=tools,
    checkpointer=MemorySaver(),  # Enable state persistence
)
```

---

## Further Resources

- [LangChain Documentation](https://python.langchain.com/)
- [LangGraph Tutorial](https://langchain-ai.github.io/langgraph/)
- [MedRAX Repository](https://github.com/bowang-lab/MedRAX)
- [Tool Calling Guide](https://python.langchain.com/docs/modules/agents/tools/)

---

## Summary

The new LangChain-based implementation provides:

1. **Better Architecture**: Modular, maintainable, testable
2. **Standard Framework**: LangChain ecosystem integration
3. **Automatic Tool Calling**: No manual parsing needed
4. **State Management**: Built-in persistence and checkpointing
5. **Streaming Support**: Real-time updates out of the box
6. **MedRAX Compliance**: Follows established medical AI patterns

The migration involves restructuring code into tools, using LangGraph for workflow, and leveraging LangChain's built-in capabilities instead of custom implementations.
