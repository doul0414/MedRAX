"""
Test script to verify thyroid agent installation and configuration.

Run this script to check if all dependencies and configurations are correct.
"""

import sys
from pathlib import Path


def test_imports():
    """Test if all required packages are installed."""
    print("\n" + "=" * 70)
    print("Testing Package Imports")
    print("=" * 70 + "\n")

    packages = {
        "LangChain Core": "langchain_core",
        "LangChain OpenAI": "langchain_openai",
        "LangGraph": "langgraph",
        "Pydantic": "pydantic",
        "PyTorch": "torch",
        "Torchvision": "torchvision",
        "PIL": "PIL",
        "NumPy": "numpy",
    }

    all_ok = True

    for name, module in packages.items():
        try:
            __import__(module)
            version = ""
            try:
                mod = sys.modules[module]
                if hasattr(mod, "__version__"):
                    version = f" (v{mod.__version__})"
            except:
                pass
            print(f"✓ {name:20s} - OK{version}")
        except ImportError as e:
            print(f"✗ {name:20s} - MISSING")
            all_ok = False

    return all_ok


def test_thyroid_agent_imports():
    """Test if thyroid agent modules can be imported."""
    print("\n" + "=" * 70)
    print("Testing Thyroid Agent Modules")
    print("=" * 70 + "\n")

    modules = [
        ("Agent", "thyroid_agent.agent"),
        ("Tools", "thyroid_agent.tools"),
        ("Utils", "thyroid_agent.utils"),
        ("Main", "thyroid_agent.main"),
    ]

    all_ok = True

    for name, module in modules:
        try:
            __import__(module)
            print(f"✓ {name:20s} - OK")
        except ImportError as e:
            print(f"✗ {name:20s} - FAILED: {e}")
            all_ok = False

    return all_ok


def test_configuration():
    """Test if configuration file exists and is valid."""
    print("\n" + "=" * 70)
    print("Testing Configuration")
    print("=" * 70 + "\n")

    config_path = Path("thyroid_agent/config.json")

    if not config_path.exists():
        print(f"✗ Configuration file not found: {config_path}")
        return False

    print(f"✓ Configuration file found: {config_path}")

    try:
        from thyroid_agent.utils import load_config, validate_config

        config = load_config(str(config_path))
        print("✓ Configuration loaded successfully")

        validate_config(config)
        print("✓ Configuration validated")

        # Check critical paths
        print("\nChecking critical paths:")
        path_checks = [
            ("Segmentation checkpoint", config.get("segmentation_model_checkpoint")),
            ("TI-RADS checkpoint", config.get("tirads_model_checkpoint")),
            ("CDFI prototypes", config.get("cdfi_prototypes")),
        ]

        for name, path in path_checks:
            if path and Path(path).exists():
                print(f"  ✓ {name}: {path}")
            else:
                print(f"  ⚠ {name}: {path} (not found - may need updating)")

        return True

    except Exception as e:
        print(f"✗ Configuration error: {e}")
        return False


def test_prompts():
    """Test if system prompts file exists."""
    print("\n" + "=" * 70)
    print("Testing System Prompts")
    print("=" * 70 + "\n")

    prompts_path = Path("thyroid_agent/docs/system_prompts.txt")

    if not prompts_path.exists():
        print(f"✗ Prompts file not found: {prompts_path}")
        return False

    print(f"✓ Prompts file found: {prompts_path}")

    try:
        from thyroid_agent.utils import load_prompts_from_file

        prompts = load_prompts_from_file(str(prompts_path))
        print(f"✓ Loaded {len(prompts)} prompt(s)")

        for prompt_name in prompts.keys():
            print(f"  • {prompt_name}")

        return True

    except Exception as e:
        print(f"✗ Prompts loading error: {e}")
        return False


def test_openai_credentials():
    """Test if OpenAI credentials are set."""
    print("\n" + "=" * 70)
    print("Testing OpenAI Credentials")
    print("=" * 70 + "\n")

    import os

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")

    all_ok = True

    if api_key:
        masked_key = api_key[:8] + "..." + api_key[-4:] if len(api_key) > 12 else "***"
        print(f"✓ OPENAI_API_KEY is set: {masked_key}")
    else:
        print("⚠ OPENAI_API_KEY is not set")
        print("  Set it with: export OPENAI_API_KEY='your-key-here'")
        all_ok = False

    if base_url:
        print(f"✓ OPENAI_BASE_URL is set: {base_url}")
    else:
        print("ℹ OPENAI_BASE_URL is not set (using default OpenAI endpoint)")

    return all_ok


def test_tool_creation():
    """Test if tools can be created."""
    print("\n" + "=" * 70)
    print("Testing Tool Creation")
    print("=" * 70 + "\n")

    try:
        from thyroid_agent.tools import (
            SegmentationClassificationTool,
            CDFIAnalysisTool,
            PixelSpacingTool,
            RadiomicsExtractionTool,
            TIRADSFeaturesTool,
        )

        # Test tool attributes
        test_images = ["/fake/path/img1.jpg"]

        tools_to_test = [
            ("SegmentationClassificationTool", SegmentationClassificationTool(
                model_checkpoint="/fake/checkpoint.pth",
                model_dir="/fake/dir",
                image_paths=test_images,
            )),
            ("CDFIAnalysisTool", CDFIAnalysisTool(
                cdfi_tool_dir="/fake/dir",
                prototypes_path="/fake/prototypes.json",
                image_paths=test_images,
            )),
            ("PixelSpacingTool", PixelSpacingTool(
                spacing_tool_dir="/fake/dir",
                model_checkpoint="/fake/checkpoint.pth",
                image_paths=test_images,
            )),
            ("RadiomicsExtractionTool", RadiomicsExtractionTool(
                radiomics_tool_dir="/fake/dir",
                image_paths=test_images,
            )),
            ("TIRADSFeaturesTool", TIRADSFeaturesTool(
                tirads_predictor_dir="/fake/dir",
                model_checkpoint="/fake/checkpoint.pth",
                image_paths=test_images,
            )),
        ]

        for tool_name, tool in tools_to_test:
            assert hasattr(tool, "name"), f"{tool_name} missing 'name'"
            assert hasattr(tool, "description"), f"{tool_name} missing 'description'"
            assert hasattr(tool, "args_schema"), f"{tool_name} missing 'args_schema'"
            assert hasattr(tool, "_run"), f"{tool_name} missing '_run' method"
            print(f"✓ {tool_name:30s} - OK (name: {tool.name})")

        return True

    except Exception as e:
        print(f"✗ Tool creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_agent_creation():
    """Test if agent can be created."""
    print("\n" + "=" * 70)
    print("Testing Agent Creation")
    print("=" * 70 + "\n")

    try:
        from thyroid_agent.agent import ThyroidAgent
        from thyroid_agent.tools import SegmentationClassificationTool
        from langchain_openai import ChatOpenAI
        import os

        # Check if API key is available for real test
        if not os.getenv("OPENAI_API_KEY"):
            print("⚠ Skipping agent creation (OPENAI_API_KEY not set)")
            print("  Agent creation requires valid OpenAI credentials")
            return True

        # Create minimal tool
        tool = SegmentationClassificationTool(
            model_checkpoint="/fake/checkpoint.pth",
            model_dir="/fake/dir",
            image_paths=["/fake/img.jpg"],
        )

        # Create LLM
        llm = ChatOpenAI(model="gpt-4o", temperature=0.7)

        # Create agent
        agent = ThyroidAgent(
            model=llm,
            tools=[tool],
            system_prompt="Test prompt",
            log_tools=False,
        )

        print("✓ Agent created successfully")
        print(f"  • Workflow nodes: {list(agent.workflow.nodes.keys())}")
        print(f"  • Tools: {list(agent.tools.keys())}")

        return True

    except Exception as e:
        print(f"✗ Agent creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("Thyroid Agent Setup Verification")
    print("=" * 70)

    tests = [
        ("Package Imports", test_imports),
        ("Thyroid Agent Modules", test_thyroid_agent_imports),
        ("Configuration", test_configuration),
        ("System Prompts", test_prompts),
        ("OpenAI Credentials", test_openai_credentials),
        ("Tool Creation", test_tool_creation),
        ("Agent Creation", test_agent_creation),
    ]

    results = []

    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name} crashed: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))

    # Summary
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70 + "\n")

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8s} {test_name}")

    print(f"\n{passed}/{total} tests passed")

    if passed == total:
        print("\n✅ All tests passed! Your setup is ready.")
        print("\nNext steps:")
        print("  1. Update config.json with your actual model paths")
        print("  2. Set OPENAI_API_KEY environment variable")
        print("  3. Run: python thyroid_agent/main.py --image-dir /path/to/images")
        return 0
    else:
        print("\n⚠ Some tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
