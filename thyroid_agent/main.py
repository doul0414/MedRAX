"""
Main entry point for thyroid ultrasound analysis agent.

This module provides the agent initialization factory pattern
following MedRAX conventions.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

from langgraph.checkpoint.memory import MemorySaver

from thyroid_agent.agent import ThyroidAgent
from thyroid_agent.llm import GPTOss20BLLM
from thyroid_agent.tools import (
    CDFIAnalysisTool,
    PixelSpacingTool,
    RadiomicsExtractionTool,
    SegmentationClassificationTool,
    TIRADSFeaturesTool,
)
from thyroid_agent.utils import load_config, load_prompts_from_file, validate_config


def get_image_paths(
    image_dir: Optional[str] = None,
    image_files: Optional[List[str]] = None,
) -> List[str]:
    """
    Get list of image paths from directory or file list.

    Args:
        image_dir: Directory containing images
        image_files: List of image file paths

    Returns:
        List of absolute image paths

    Raises:
        ValueError: If no images found or invalid input
    """
    image_paths = []

    if image_files:
        # Use provided file list
        image_paths = [str(Path(f).resolve()) for f in image_files]
    elif image_dir:
        # Scan directory for images
        image_dir_path = Path(image_dir)
        if not image_dir_path.is_dir():
            raise ValueError(f"Invalid image directory: {image_dir}")

        extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]
        for file in sorted(image_dir_path.iterdir()):
            if file.suffix.lower() in extensions:
                image_paths.append(str(file.resolve()))
    else:
        raise ValueError("Must provide either image_dir or image_files")

    if not image_paths:
        raise ValueError("No images found")

    print(f"\nFound {len(image_paths)} image(s):")
    for idx, path in enumerate(image_paths):
        print(f"  [{idx}] {Path(path).name}")

    return image_paths


def initialize_agent(
    config_path: str,
    prompt_file: str,
    image_paths: List[str],
    tools_to_use: Optional[List[str]] = None,
    model_name: str = "openai/gpt-oss-20b",
    max_new_tokens: int = 1500,
    temperature: float = 0.6,
    top_p: float = 0.6,
    reasoning_effort: str = "medium",
    device: str = "cuda",
) -> tuple[ThyroidAgent, Dict]:
    """
    Initialize the thyroid analysis agent with specified configuration.

    Args:
        config_path: Path to configuration JSON file
        prompt_file: Path to system prompts file
        image_paths: List of image file paths to analyze
        tools_to_use: List of tool names to enable (None = all tools)
        model_name: Model name (default: "openai/gpt-oss-20b")
        max_new_tokens: Maximum tokens to generate (default: 1500)
        temperature: Sampling temperature (default: 0.6)
        top_p: Nucleus sampling parameter (default: 0.6)
        reasoning_effort: Reasoning effort level: "low", "medium", "high" (default: "medium")
        device: Device for model inference (default: "cuda")

    Returns:
        Tuple of (agent, tools_dict)

    Example:
        >>> agent, tools = initialize_agent(
        ...     config_path="config.json",
        ...     prompt_file="system_prompts.txt",
        ...     image_paths=["img1.jpg", "img2.jpg"],
        ...     model_name="openai/gpt-oss-20b",
        ...     reasoning_effort="medium",
        ... )
    """
    # Load configuration
    print("\n" + "=" * 70)
    print("Initializing Thyroid Ultrasound Analysis Agent")
    print("=" * 70)

    config = load_config(config_path)
    validate_config(config)

    # Load system prompt
    prompts = load_prompts_from_file(prompt_file)
    system_prompt = prompts.get("THYROID_ULTRASOUND_ASSISTANT", "")

    # Define all available tools with lazy initialization
    all_tools = {
        "SegmentationClassificationTool": lambda: SegmentationClassificationTool(
            model_checkpoint=config["segmentation_model_checkpoint"],
            model_dir=config["segmentation_model_dir"],
            image_paths=image_paths,
            temp_dir=config.get("temp_dir", "./temp_agent_results"),
            device=config.get("device", "cuda"),
        ),
        "CDFIAnalysisTool": lambda: CDFIAnalysisTool(
            cdfi_tool_dir=config["cdfi_tool_dir"],
            prototypes_path=config["cdfi_prototypes"],
            image_paths=image_paths,
            rgb_threshold=config.get("rgb_threshold", 40),
            min_flow_ratio=config.get("min_flow_ratio", 0.001),
        ),
        "PixelSpacingTool": lambda: PixelSpacingTool(
            spacing_tool_dir=config["spacing_tool_dir"],
            model_checkpoint=config["spacing_model_checkpoint"],
            image_paths=image_paths,
        ),
        "RadiomicsExtractionTool": lambda: RadiomicsExtractionTool(
            radiomics_tool_dir=config["radiomics_tool_dir"],
            image_paths=image_paths,
        ),
        "TIRADSFeaturesTool": lambda: TIRADSFeaturesTool(
            tirads_predictor_dir=config["tirads_predictor_dir"],
            model_checkpoint=config["tirads_model_checkpoint"],
            image_paths=image_paths,
            backbone_name=config.get("tirads_backbone", "swin_t"),
        ),
    }

    # Initialize only selected tools
    print("\nInitializing tools...")
    tools_dict = {}
    tools_to_use = tools_to_use or list(all_tools.keys())

    for tool_name in tools_to_use:
        if tool_name in all_tools:
            print(f"  • {tool_name}")
            tools_dict[tool_name] = all_tools[tool_name]()
        else:
            print(f"  ⚠ Warning: Unknown tool '{tool_name}' - skipping")

    print(f"\nTotal tools enabled: {len(tools_dict)}")

    # Create checkpointer for state persistence
    checkpointer = MemorySaver()

    # Initialize gpt-oss-20b model with Harmony encoding
    print(f"\nInitializing language model: {model_name}")
    print(f"  • Reasoning effort: {reasoning_effort}")
    print(f"  • Temperature: {temperature}, Top-p: {top_p}")
    print(f"  • Device: {device}")

    llm = GPTOss20BLLM(
        model_name=model_name,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        reasoning_effort=reasoning_effort,
        device=device,
    )

    # Create agent
    print("\nCreating agent workflow...")
    agent = ThyroidAgent(
        model=llm,
        tools=list(tools_dict.values()),
        log_tools=True,
        log_dir=config.get("log_dir", "logs"),
        system_prompt=system_prompt,
        checkpointer=checkpointer,
    )

    print("\n" + "=" * 70)
    print("Agent initialization complete!")
    print("=" * 70 + "\n")

    return agent, tools_dict


def main():
    """Main entry point for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Thyroid Ultrasound Analysis Agent (LangChain Implementation)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze images from a directory
  python main.py --image-dir /data/thyroid_images --config config.json

  # Analyze specific image files
  python main.py --images img1.jpg img2.jpg --config config.json

  # Use custom model and settings
  python main.py --image-dir /data/images --config config.json \\
                 --model gpt-4o --temperature 0.6

  # Enable only specific tools
  python main.py --image-dir /data/images --config config.json \\
                 --tools SegmentationClassificationTool TIRADSFeaturesTool
        """,
    )

    # Input arguments
    parser.add_argument(
        "--images",
        type=str,
        nargs="+",
        help="List of image file paths to analyze",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        help="Directory containing images to analyze",
    )

    # Configuration arguments
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to configuration JSON file (default: config.json)",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default="thyroid_agent/docs/system_prompts.txt",
        help="Path to system prompts file",
    )

    # Tool selection
    parser.add_argument(
        "--tools",
        type=str,
        nargs="+",
        help="List of tools to enable (default: all tools)",
    )

    # Model arguments
    parser.add_argument(
        "--model-name",
        type=str,
        default="openai/gpt-oss-20b",
        help="Model name (default: openai/gpt-oss-20b)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1500,
        help="Maximum tokens to generate (default: 1500)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature (default: 0.6)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.6,
        help="Nucleus sampling parameter (default: 0.6)",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="medium",
        choices=["low", "medium", "high"],
        help="Reasoning effort level (default: medium)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for model inference (default: cuda)",
    )

    # Output arguments
    parser.add_argument(
        "--output",
        type=str,
        default="./reports",
        help="Output directory for reports (default: ./reports)",
    )

    # Execution arguments
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream agent execution with real-time updates",
    )

    args = parser.parse_args()

    # Get image paths
    try:
        image_paths = get_image_paths(args.image_dir, args.images)
    except ValueError as e:
        print(f"Error: {e}")
        parser.print_help()
        return 1

    # Initialize agent
    try:
        agent, tools_dict = initialize_agent(
            config_path=args.config,
            prompt_file=args.prompts,
            image_paths=image_paths,
            tools_to_use=args.tools,
            model_name=args.model_name,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            reasoning_effort=args.reasoning_effort,
            device=args.device,
        )
    except Exception as e:
        print(f"\nError initializing agent: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Run analysis
    user_message = f"请分析这 {len(image_paths)} 张甲状腺超声图像并生成专业的超声所见描述。"

    print("\n" + "=" * 70)
    print("Starting Analysis")
    print("=" * 70 + "\n")

    try:
        if args.stream:
            # Stream execution
            for event in agent.stream(
                user_message,
                config={"configurable": {"thread_id": "thyroid_analysis"}},
            ):
                print(f"Event: {event}")
        else:
            # Direct execution
            report = agent.run(
                user_message,
                config={"configurable": {"thread_id": "thyroid_analysis"}},
            )

            # Display report
            print("\n" + "=" * 70)
            print("FINAL REPORT")
            print("=" * 70)
            print(report)
            print("=" * 70 + "\n")

            # Save report
            output_dir = Path(args.output)
            output_dir.mkdir(parents=True, exist_ok=True)

            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = output_dir / f"thyroid_report_{timestamp}.txt"

            with open(output_file, "w", encoding="utf-8") as f:
                f.write("甲状腺超声诊断报告\n")
                f.write("=" * 70 + "\n")
                f.write(f"生成时间: {timestamp}\n")
                f.write(f"图像数量: {len(image_paths)}\n")
                f.write(f"模型: {args.model_name}\n")
                f.write(f"推理强度: {args.reasoning_effort}\n")
                f.write("=" * 70 + "\n\n")
                f.write(report)

            print(f"Report saved to: {output_file}\n")

    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
