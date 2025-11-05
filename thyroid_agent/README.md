# Thyroid Ultrasound Analysis Agent

A professional thyroid ultrasound image analysis agent built with **LangChain**, **LangGraph**, and **local gpt-oss-20b model** with **Harmony encoding**, following the MedRAX architecture patterns.

## Overview

This agent orchestrates multiple medical image analysis tools to generate comprehensive ultrasound reports for thyroid nodules. It uses **local gpt-oss-20b model** with **Harmony encoding** for reasoning, combined with **LangGraph StateGraph** workflow to intelligently coordinate:

- Nodule segmentation and classification
- CDFI blood flow analysis
- Pixel spacing calculation
- Radiomics feature extraction
- TI-RADS feature assessment

## Architecture

### LangGraph Workflow

```
Entry Point: "process"
    ↓
"process" node (LLM reasoning)
    ↓
has_tool_calls? (conditional)
    ├─ True  → "execute" node (run tools) → back to "process"
    └─ False → END (generate final report)
```

### Project Structure

```
thyroid_agent/
├── thyroid_agent/
│   ├── agent/
│   │   ├── __init__.py
│   │   └── agent.py              # ThyroidAgent with StateGraph workflow
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── segmentation.py        # Segmentation & classification tool
│   │   ├── cdfi.py                # CDFI blood flow analysis
│   │   ├── spacing.py             # Pixel spacing prediction
│   │   ├── radiomics.py           # Radiomics feature extraction
│   │   └── tirads.py              # TI-RADS feature assessment
│   ├── utils/
│   │   ├── __init__.py
│   │   └── config.py              # Configuration utilities
│   └── docs/
│       └── system_prompts.txt     # System prompts for agent
├── main.py                        # Main entry point
├── config.json                    # Configuration file
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Installation

### 1. Clone the repository

```bash
cd MedRAX
# The thyroid_agent directory is already created
```

### 2. Install dependencies

```bash
pip install -r thyroid_agent/requirements.txt
```

### 3. Install openai-harmony

```bash
pip install openai-harmony
```

### 4. Configure the agent

Edit `thyroid_agent/config.json` with your model paths:

```json
{
  "segmentation_model_checkpoint": "/path/to/segmentation/checkpoint.pth",
  "segmentation_model_dir": "/path/to/segmentation/model/code",
  "cdfi_tool_dir": "/path/to/cdfi/tool",
  "cdfi_prototypes": "/path/to/cdfi/prototypes.json",
  "spacing_tool_dir": "/path/to/spacing/tool",
  "spacing_model_checkpoint": "/path/to/spacing/checkpoint.pth",
  "radiomics_tool_dir": "/path/to/radiomics/tool",
  "tirads_predictor_dir": "/path/to/tirads/predictor",
  "tirads_model_checkpoint": "/path/to/tirads/checkpoint.pth",
  "temp_dir": "./temp_agent_results",
  "log_dir": "./logs",
  "device": "cuda"
}
```

### 5. Verify setup

```bash
python thyroid_agent/test_setup.py
```

**Note**: This agent uses **local gpt-oss-20b model**, so no OpenAI API key is required!

## Usage

### Basic Usage

```bash
# Analyze images from a directory
python thyroid_agent/main.py --image-dir /path/to/images --config thyroid_agent/config.json

# Analyze specific images
python thyroid_agent/main.py --images img1.jpg img2.jpg img3.jpg --config thyroid_agent/config.json
```

### Advanced Usage

```bash
# Use specific tools only
python thyroid_agent/main.py \
  --image-dir /data/thyroid_images \
  --config thyroid_agent/config.json \
  --tools SegmentationClassificationTool TIRADSFeaturesTool CDFIAnalysisTool

# Customize model parameters and reasoning effort
python thyroid_agent/main.py \
  --image-dir /data/images \
  --config thyroid_agent/config.json \
  --reasoning-effort high \
  --temperature 0.5 \
  --max-new-tokens 2000

# Use CPU instead of GPU
python thyroid_agent/main.py \
  --image-dir /data/images \
  --config thyroid_agent/config.json \
  --device cpu

# Stream execution with real-time updates
python thyroid_agent/main.py \
  --image-dir /data/images \
  --config thyroid_agent/config.json \
  --stream

# Save reports to custom directory
python thyroid_agent/main.py \
  --image-dir /data/images \
  --config thyroid_agent/config.json \
  --output ./my_reports
```

## Programmatic Usage

```python
from pathlib import Path
from thyroid_agent.main import initialize_agent, get_image_paths

# Get image paths
image_paths = get_image_paths(image_dir="/data/thyroid_images")

# Initialize agent with gpt-oss-20b
agent, tools = initialize_agent(
    config_path="config.json",
    prompt_file="thyroid_agent/docs/system_prompts.txt",
    image_paths=image_paths,
    model_name="openai/gpt-oss-20b",  # Local model
    reasoning_effort="medium",         # LOW, MEDIUM, HIGH
    temperature=0.6,
    device="cuda",
)

# Run analysis
user_message = f"请分析这 {len(image_paths)} 张甲状腺超声图像并生成专业的超声所见描述。"
report = agent.run(
    user_message,
    config={"configurable": {"thread_id": "analysis_1"}}
)

print(report)
```

### Streaming Execution

```python
# Stream agent execution for real-time updates
for event in agent.stream(
    user_message,
    config={"configurable": {"thread_id": "analysis_1"}}
):
    if "process" in event:
        # LLM generated response
        content = event["process"]["messages"][-1].content
        print(f"[Agent]: {content}")

    elif "execute" in event:
        # Tool execution results
        for message in event["execute"]["messages"]:
            print(f"[Tool: {message.name}] Executed")
```

## Available Tools

| Tool | Description | Required Parameters |
|------|-------------|---------------------|
| `SegmentationClassificationTool` | Segments nodules and classifies as benign/malignant | `image_index` |
| `CDFIAnalysisTool` | Analyzes blood flow signals (CDFI) | `image_index` |
| `PixelSpacingTool` | Predicts pixel spacing for size calculation | `image_index` |
| `RadiomicsExtractionTool` | Extracts shape and texture features | `image_index`, `mask_path` |
| `TIRADSFeaturesTool` | Analyzes TI-RADS diagnostic features | `image_index` |

## Tool Dependencies

```
SegmentationClassificationTool
    ↓ (provides mask_path)
RadiomicsExtractionTool
```

## Configuration Options

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `segmentation_model_checkpoint` | str | Path to segmentation model checkpoint | Required |
| `segmentation_model_dir` | str | Directory containing model code | Required |
| `cdfi_tool_dir` | str | CDFI predictor directory | Required |
| `cdfi_prototypes` | str | CDFI prototypes JSON path | Required |
| `rgb_threshold` | int | RGB threshold for CDFI | 40 |
| `min_flow_ratio` | float | Minimum flow ratio for CDFI | 0.001 |
| `spacing_tool_dir` | str | Spacing predictor directory | Required |
| `spacing_model_checkpoint` | str | Spacing model checkpoint | Required |
| `radiomics_tool_dir` | str | Radiomics extractor directory | Required |
| `tirads_predictor_dir` | str | TI-RADS predictor directory | Required |
| `tirads_model_checkpoint` | str | TI-RADS model checkpoint | Required |
| `tirads_backbone` | str | Model backbone name | "swin_t" |
| `temp_dir` | str | Temporary files directory | "./temp_agent_results" |
| `log_dir` | str | Tool call logs directory | "./logs" |
| `device` | str | Compute device | "cuda" |

## Output Format

The agent generates professional ultrasound reports in the following format:

```
甲状腺大小形态如常，左叶可见一囊性结节，大小约_2DS_，边界清晰，形态规整，
内可见分隔，CDFI示未探及血流信号；余腺体回声均匀，CDFI示腺体内未见异常
血流信号。双侧颈部未见明显肿大淋巴结。
```

Reports include:
- Thyroid size and morphology
- Echogenicity characteristics
- Nodule descriptions (location, size, boundaries, composition)
- CDFI blood flow findings
- Lymph node assessment

## Logging

Tool calls are automatically logged to JSON files in the `logs/` directory:

```json
[
  {
    "tool_call_id": "call_abc123",
    "name": "segment_and_classify_nodule",
    "args": {"image_index": 0},
    "content": "{\"nodule_detected\": true, \"classification\": \"benign\", ...}",
    "timestamp": "2024-01-15T10:30:45.123456"
  }
]
```

## Comparison with Original Implementation

| Aspect | Original (Harmony) | New (LangChain) |
|--------|-------------------|-----------------|
| **Framework** | Custom Harmony encoding | LangChain + LangGraph |
| **Workflow** | Manual token parsing | StateGraph with nodes |
| **Tool Definition** | Custom `ToolDescription` | `BaseTool` + Pydantic |
| **State Management** | Manual message handling | `AgentState` TypedDict |
| **Tool Binding** | Manual encoding | `model.bind_tools()` |
| **Streaming** | `StreamableParser` | Native `workflow.stream()` |
| **Checkpointing** | Not available | `MemorySaver` support |
| **Code Organization** | Single monolithic file | Modular architecture |

## Key Design Patterns (MedRAX Style)

1. **StateGraph Workflow**: Uses LangGraph's StateGraph for agent orchestration
2. **Factory Pattern**: `initialize_agent()` for lazy tool initialization
3. **BaseTool Interface**: All tools inherit from `langchain_core.tools.BaseTool`
4. **Pydantic Validation**: Input schemas use Pydantic `BaseModel`
5. **Tuple Return**: Tools return `Tuple[Dict, Dict]` (output, metadata)
6. **JSON Logging**: Automatic tool call persistence
7. **Checkpointing**: State persistence with `MemorySaver`
8. **Lazy Loading**: Models loaded only when tools are first used

## Requirements

- Python >= 3.10
- PyTorch >= 2.0
- LangChain >= 0.1.0
- LangGraph >= 0.0.10
- OpenAI API access (or compatible endpoint)

## Troubleshooting

### Tool Execution Errors

If a tool fails, check:
1. Model checkpoint paths are correct
2. Required directories exist
3. Python path includes tool directories
4. Dependencies are installed for each tool

### OpenAI API Errors

```bash
# Verify credentials
echo $OPENAI_API_KEY
echo $OPENAI_BASE_URL

# Test connection
python -c "from langchain_openai import ChatOpenAI; ChatOpenAI(model='gpt-4o').invoke('test')"
```

### CUDA/GPU Issues

```bash
# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Use CPU if needed
# In config.json: "device": "cpu"
```

## Development

### Adding a New Tool

1. Create tool file in `thyroid_agent/tools/`:

```python
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

class MyToolInput(BaseModel):
    param: str = Field(..., description="Parameter description")

class MyTool(BaseTool):
    name: str = "my_tool"
    description: str = "Tool description for LLM"
    args_schema: Type[BaseModel] = MyToolInput

    def _run(self, param: str, run_manager=None):
        # Implementation
        output = {"result": "..."}
        metadata = {"status": "completed"}
        return output, metadata

    async def _arun(self, param: str, run_manager=None):
        return self._run(param)
```

2. Register in `main.py`:

```python
all_tools = {
    "MyTool": lambda: MyTool(...),
    ...
}
```

3. Update configuration and documentation

## License

This project follows the same license as MedRAX.

## References

- [MedRAX](https://github.com/bowang-lab/MedRAX) - Medical Radiology AI Agent
- [LangChain](https://python.langchain.com/) - Framework for LLM applications
- [LangGraph](https://langchain-ai.github.io/langgraph/) - Graph-based agent workflows

## Citation

If you use this agent in your research, please cite:

```bibtex
@software{thyroid_agent_2024,
  title={Thyroid Ultrasound Analysis Agent with LangChain},
  author={Your Name},
  year={2024},
  note={Built following MedRAX architecture patterns}
}
```
