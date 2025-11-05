"""
Quickstart example for thyroid ultrasound analysis agent.

This script demonstrates basic usage of the agent.
"""

import os
from pathlib import Path

from thyroid_agent.main import initialize_agent, get_image_paths


def quickstart_example():
    """Run a simple example analysis."""

    print("\n" + "=" * 70)
    print("Thyroid Ultrasound Analysis Agent - Quickstart Example")
    print("=" * 70 + "\n")

    # 1. Set up OpenAI credentials (if not already set)
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set. Please set it:")
        print("  export OPENAI_API_KEY='your-key-here'\n")
        return

    # 2. Get image paths
    # Example: Replace with your actual image directory
    image_dir = "/path/to/your/thyroid/images"

    if not Path(image_dir).exists():
        print(f"Error: Image directory not found: {image_dir}")
        print("\nPlease update the image_dir variable in this script.\n")
        return

    try:
        image_paths = get_image_paths(image_dir=image_dir)
    except ValueError as e:
        print(f"Error: {e}\n")
        return

    # 3. Initialize agent
    print("\nInitializing agent...")

    # Select which tools to use
    selected_tools = [
        "SegmentationClassificationTool",  # Required: basic segmentation
        "TIRADSFeaturesTool",             # TI-RADS feature analysis
        "CDFIAnalysisTool",               # Blood flow analysis (optional)
    ]

    try:
        agent, tools = initialize_agent(
            config_path="thyroid_agent/config.json",
            prompt_file="thyroid_agent/docs/system_prompts.txt",
            image_paths=image_paths,
            tools_to_use=selected_tools,
            model="gpt-4o",
            temperature=0.7,
            top_p=0.95,
            openai_kwargs={
                "api_key": os.getenv("OPENAI_API_KEY"),
                "base_url": os.getenv("OPENAI_BASE_URL"),
            },
        )
    except Exception as e:
        print(f"\nError initializing agent: {e}")
        import traceback
        traceback.print_exc()
        return

    # 4. Run analysis
    print("\n" + "=" * 70)
    print("Starting Analysis")
    print("=" * 70 + "\n")

    user_message = f"请分析这 {len(image_paths)} 张甲状腺超声图像并生成专业的超声所见描述。"

    try:
        report = agent.run(
            user_message,
            config={"configurable": {"thread_id": "quickstart_demo"}},
        )

        # 5. Display results
        print("\n" + "=" * 70)
        print("GENERATED REPORT")
        print("=" * 70)
        print(report)
        print("=" * 70 + "\n")

        # 6. Save report
        output_dir = Path("./reports")
        output_dir.mkdir(parents=True, exist_ok=True)

        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = output_dir / f"quickstart_report_{timestamp}.txt"

        with open(output_file, "w", encoding="utf-8") as f:
            f.write("甲状腺超声诊断报告\n")
            f.write("=" * 70 + "\n")
            f.write(f"生成时间: {timestamp}\n")
            f.write(f"图像数量: {len(image_paths)}\n")
            f.write("=" * 70 + "\n\n")
            f.write(report)

        print(f"Report saved to: {output_file}\n")

    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()


def streaming_example():
    """Example of streaming agent execution."""

    print("\n" + "=" * 70)
    print("Streaming Example - Real-time Updates")
    print("=" * 70 + "\n")

    # Set up (similar to quickstart)
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set.\n")
        return

    image_dir = "/path/to/your/thyroid/images"
    if not Path(image_dir).exists():
        print(f"Error: Image directory not found: {image_dir}\n")
        return

    image_paths = get_image_paths(image_dir=image_dir)

    # Initialize agent
    agent, tools = initialize_agent(
        config_path="thyroid_agent/config.json",
        prompt_file="thyroid_agent/docs/system_prompts.txt",
        image_paths=image_paths,
        model="gpt-4o",
    )

    # Stream execution
    user_message = f"请分析这 {len(image_paths)} 张甲状腺超声图像。"

    print("\nStreaming agent execution...\n")

    for event in agent.stream(
        user_message,
        config={"configurable": {"thread_id": "streaming_demo"}},
    ):
        if "process" in event:
            # LLM generated response
            messages = event["process"]["messages"]
            if messages:
                content = messages[-1].content
                if content:
                    print(f"[Agent Response]: {content[:100]}...")

        elif "execute" in event:
            # Tool execution
            messages = event["execute"]["messages"]
            for msg in messages:
                print(f"[Tool Executed]: {msg.name}")


def custom_workflow_example():
    """Example of customizing the agent workflow."""

    from thyroid_agent.agent import ThyroidAgent, AgentState
    from thyroid_agent.tools import (
        SegmentationClassificationTool,
        TIRADSFeaturesTool,
    )
    from langchain_openai import ChatOpenAI
    from langgraph.checkpoint.memory import MemorySaver

    print("\n" + "=" * 70)
    print("Custom Workflow Example")
    print("=" * 70 + "\n")

    # Custom system prompt
    custom_prompt = """
你是一个甲状腺超声专家。分析图像时要特别关注：
1. 结节的边界和形态
2. 内部回声特征
3. 钙化情况
生成简洁但准确的诊断描述。
"""

    # Initialize tools manually
    image_paths = ["/path/to/image1.jpg", "/path/to/image2.jpg"]

    seg_tool = SegmentationClassificationTool(
        model_checkpoint="/path/to/seg_checkpoint.pth",
        model_dir="/path/to/seg_model_dir",
        image_paths=image_paths,
    )

    tirads_tool = TIRADSFeaturesTool(
        tirads_predictor_dir="/path/to/tirads_dir",
        model_checkpoint="/path/to/tirads_checkpoint.pth",
        image_paths=image_paths,
    )

    # Create agent with custom settings
    llm = ChatOpenAI(model="gpt-4o", temperature=0.5)

    agent = ThyroidAgent(
        model=llm,
        tools=[seg_tool, tirads_tool],
        system_prompt=custom_prompt,
        log_tools=True,
        log_dir="./custom_logs",
        checkpointer=MemorySaver(),
    )

    # Run analysis
    result = agent.run(
        "分析这些甲状腺图像",
        config={"configurable": {"thread_id": "custom_001"}},
    )

    print(f"Custom workflow result:\n{result}\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        example = sys.argv[1]
        if example == "stream":
            streaming_example()
        elif example == "custom":
            custom_workflow_example()
        else:
            print(f"Unknown example: {example}")
            print("Usage: python quickstart.py [stream|custom]")
    else:
        # Default: run basic quickstart
        quickstart_example()
