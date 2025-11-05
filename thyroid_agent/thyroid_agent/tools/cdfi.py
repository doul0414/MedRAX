"""CDFI (Color Doppler Flow Imaging) blood flow analysis tool."""

import sys
import traceback
from pathlib import Path
from typing import Dict, Optional, Tuple, Type, Any

from PIL import Image
from pydantic import BaseModel, Field
from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool


class CDFIInput(BaseModel):
    """Input schema for CDFI analysis."""

    image_index: int = Field(
        ...,
        description="Index of the image to analyze for blood flow signals (0-based).",
    )


class CDFIAnalysisTool(BaseTool):
    """
    Analyzes Color Doppler Flow Imaging (CDFI) blood flow signals in thyroid ultrasound.

    This tool detects and characterizes blood flow patterns in thyroid nodules,
    which is important for diagnostic assessment. It can identify:
    - Presence of blood flow signals
    - Type of blood flow (peripheral, central, mixed)
    - Blood flow intensity and distribution

    Returns professional medical descriptions of CDFI findings.
    """

    name: str = "analyze_cdfi_blood_flow"
    description: str = (
        "Analyzes CDFI (Color Doppler Flow Imaging) blood flow signals in thyroid ultrasound images. "
        "Detects and characterizes blood flow patterns including type (peripheral/central/mixed) and intensity. "
        "Returns professional medical description of blood flow findings. "
        "This tool is optional but recommended for comprehensive nodule assessment."
    )
    args_schema: Type[BaseModel] = CDFIInput

    # Tool-specific attributes
    predictor: Optional[Any] = None
    cdfi_tool_dir: str = ""
    prototypes_path: str = ""
    image_paths: list = []
    rgb_threshold: int = 40
    min_flow_ratio: float = 0.001

    def __init__(
        self,
        cdfi_tool_dir: str,
        prototypes_path: str,
        image_paths: list,
        rgb_threshold: int = 40,
        min_flow_ratio: float = 0.001,
        **kwargs: Any,
    ):
        """
        Initialize CDFI analysis tool.

        Args:
            cdfi_tool_dir: Directory containing CDFI predictor code
            prototypes_path: Path to CDFI prototypes JSON file
            image_paths: List of image file paths
            rgb_threshold: RGB threshold for flow detection
            min_flow_ratio: Minimum flow ratio threshold
        """
        super().__init__(**kwargs)
        self.cdfi_tool_dir = cdfi_tool_dir
        self.prototypes_path = prototypes_path
        self.image_paths = image_paths
        self.rgb_threshold = rgb_threshold
        self.min_flow_ratio = min_flow_ratio

    def _load_predictor(self) -> None:
        """Lazy load the CDFI predictor."""
        if self.predictor is not None:
            return

        print("[CDFITool] Loading CDFI predictor...")

        sys.path.insert(0, self.cdfi_tool_dir)
        from cdfi_predictor_enhanced import CDFIPredictorEnhanced

        self.predictor = CDFIPredictorEnhanced(
            prototypes_path=self.prototypes_path,
            rgb_threshold=self.rgb_threshold,
            min_flow_ratio=self.min_flow_ratio,
        )

        print("[CDFITool] Predictor loaded successfully")

    def _validate_image_index(self, image_index: int) -> str:
        """Validate image index and return image path."""
        if not isinstance(image_index, int):
            raise TypeError(f"image_index must be an integer, got: {type(image_index)}")

        if image_index < 0 or image_index >= len(self.image_paths):
            raise ValueError(
                f"image_index {image_index} out of range [0, {len(self.image_paths)-1}]"
            )

        image_path = self.image_paths[image_index]
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        return image_path

    def _run(
        self,
        image_index: int,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Execute CDFI blood flow analysis.

        Returns:
            Tuple of (output_dict, metadata_dict)
        """
        try:
            # Validate input
            image_path = self._validate_image_index(image_index)

            # Load predictor (lazy loading)
            self._load_predictor()

            # Load image
            img = Image.open(image_path).convert("RGB")

            # Analyze blood flow
            full_result = self.predictor.predict(img)
            agent_output = self.predictor.predict_for_agent(img)

            # Prepare output
            output = {
                "cdfi_description": full_result["final_result"],
                "has_flow": full_result["rgb_detection"]["has_flow"],
                "flow_type": full_result["rgb_detection"]["flow_type"],
                "color_ratio": full_result["rgb_detection"]["color_ratio"],
                "stage": full_result["stage"],
                "confidence": full_result["confidence"],
                "agent_report": agent_output,
            }

            metadata = {
                "image_index": image_index,
                "image_path": image_path,
                "analysis_status": "completed",
                "rgb_threshold": self.rgb_threshold,
                "min_flow_ratio": self.min_flow_ratio,
            }

            print(
                f"[CDFITool] Analysis complete: {full_result['final_result']} "
                f"(stage: {full_result['stage']}, confidence: {full_result['confidence']:.2%})"
            )

            return output, metadata

        except Exception as e:
            error_msg = f"CDFI analysis failed: {str(e)}"
            print(f"[CDFITool] {error_msg}")
            traceback.print_exc()

            return (
                {"error": error_msg},
                {
                    "image_index": image_index,
                    "analysis_status": "failed",
                    "error_traceback": traceback.format_exc(),
                },
            )

    async def _arun(
        self,
        image_index: int,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Async execution (currently calls sync version)."""
        return self._run(image_index, run_manager=None)
