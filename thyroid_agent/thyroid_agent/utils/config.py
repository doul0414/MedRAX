"""Configuration management utilities."""

import json
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from JSON file.

    Args:
        config_path: Path to configuration JSON file

    Returns:
        Dictionary with configuration parameters

    Raises:
        FileNotFoundError: If config file doesn't exist
        json.JSONDecodeError: If config file is not valid JSON
    """
    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    print(f"Configuration loaded from {config_path}")
    return config


def load_prompts_from_file(file_path: str) -> Dict[str, str]:
    """
    Load multiple prompts from a text file.

    File format:
        [PROMPT_NAME_1]
        Prompt content for name 1...
        Can span multiple lines...

        [PROMPT_NAME_2]
        Prompt content for name 2...

    Args:
        file_path: Path to prompts text file

    Returns:
        Dictionary mapping prompt names to content

    Example:
        prompts = load_prompts_from_file("system_prompts.txt")
        medical_prompt = prompts["MEDICAL_ASSISTANT"]
    """
    prompts = {}
    current_prompt = None
    current_content = []

    file_path_obj = Path(file_path)
    if not file_path_obj.exists():
        raise FileNotFoundError(f"Prompts file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.rstrip()

            # Check for prompt name header: [NAME]
            if line.startswith("[") and line.endswith("]"):
                # Save previous prompt if exists
                if current_prompt:
                    prompts[current_prompt] = "\n".join(current_content).strip()

                # Start new prompt
                current_prompt = line[1:-1]
                current_content = []
            elif current_prompt is not None:
                # Accumulate content lines (including empty lines)
                current_content.append(line)

    # Save last prompt
    if current_prompt:
        prompts[current_prompt] = "\n".join(current_content).strip()

    print(f"Loaded {len(prompts)} prompt(s) from {file_path}")
    return prompts


def validate_config(config: Dict[str, Any]) -> None:
    """
    Validate required configuration fields.

    Args:
        config: Configuration dictionary

    Raises:
        ValueError: If required fields are missing or invalid
    """
    required_fields = [
        "segmentation_model_checkpoint",
        "segmentation_model_dir",
        "cdfi_tool_dir",
        "cdfi_prototypes",
        "spacing_tool_dir",
        "spacing_model_checkpoint",
        "radiomics_tool_dir",
        "tirads_predictor_dir",
        "tirads_model_checkpoint",
    ]

    missing_fields = [field for field in required_fields if field not in config]

    if missing_fields:
        raise ValueError(
            f"Missing required configuration fields: {', '.join(missing_fields)}"
        )

    # Validate paths exist
    path_fields = [
        ("segmentation_model_checkpoint", config.get("segmentation_model_checkpoint")),
        ("cdfi_prototypes", config.get("cdfi_prototypes")),
        ("spacing_model_checkpoint", config.get("spacing_model_checkpoint")),
        ("tirads_model_checkpoint", config.get("tirads_model_checkpoint")),
    ]

    for field_name, path in path_fields:
        if path and not Path(path).exists():
            print(f"Warning: {field_name} path does not exist: {path}")

    # Validate directory fields
    dir_fields = [
        ("segmentation_model_dir", config.get("segmentation_model_dir")),
        ("cdfi_tool_dir", config.get("cdfi_tool_dir")),
        ("spacing_tool_dir", config.get("spacing_tool_dir")),
        ("radiomics_tool_dir", config.get("radiomics_tool_dir")),
        ("tirads_predictor_dir", config.get("tirads_predictor_dir")),
    ]

    for field_name, path in dir_fields:
        if path and not Path(path).is_dir():
            print(f"Warning: {field_name} is not a valid directory: {path}")

    print("Configuration validation complete")
