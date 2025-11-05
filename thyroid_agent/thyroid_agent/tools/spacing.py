"""Pixel spacing prediction tool for ultrasound images."""

import sys
import traceback
from pathlib import Path
from typing import Dict, Optional, Tuple, Type, Any

from pydantic import BaseModel, Field
from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool


class SpacingInput(BaseModel):
    """Input schema for pixel spacing prediction."""

    image_index: int = Field(
        ...,
        description="Index of the image to calculate pixel spacing for (0-based).",
    )


class PixelSpacingTool(BaseTool):
    """
    Predicts pixel spacing (mm/pixel) for thyroid ultrasound images.

    Pixel spacing is crucial for calculating the actual physical dimensions of nodules.
    This tool predicts the x and y pixel spacing values, which can be used to convert
    pixel measurements to millimeters.

    Returns x and y pixel spacing values in mm/pixel units.
    """

    name: str = "calculate_pixel_spacing"
    description: str = (
        "Predicts pixel spacing (mm/pixel) for ultrasound images in both x and y directions. "
        "This is essential for calculating real physical dimensions of thyroid nodules. "
        "Returns spacing_x_mm and spacing_y_mm values that can be used to convert pixel measurements to millimeters. "
        "Recommended to call this tool when precise size measurements are needed."
    )
    args_schema: Type[BaseModel] = SpacingInput

    # Tool-specific attributes
    evaluator: Optional[Any] = None
    spacing_tool_dir: str = ""
    model_checkpoint: str = ""
    image_paths: list = []

    def __init__(
        self,
        spacing_tool_dir: str,
        model_checkpoint: str,
        image_paths: list,
        **kwargs: Any,
    ):
        """
        Initialize pixel spacing prediction tool.

        Args:
            spacing_tool_dir: Directory containing spacing predictor code
            model_checkpoint: Path to spacing model checkpoint
            image_paths: List of image file paths
        """
        super().__init__(**kwargs)
        self.spacing_tool_dir = spacing_tool_dir
        self.model_checkpoint = model_checkpoint
        self.image_paths = image_paths

    def _load_evaluator(self) -> None:
        """Lazy load the spacing evaluator."""
        if self.evaluator is not None:
            return

        print("[SpacingTool] Loading spacing predictor...")

        sys.path.insert(0, self.spacing_tool_dir)
        from spacing_evaluator import SpacingEvaluator

        self.evaluator = SpacingEvaluator(checkpoint_path=self.model_checkpoint)

        print("[SpacingTool] Predictor loaded successfully")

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
        Execute pixel spacing prediction.

        Returns:
            Tuple of (output_dict, metadata_dict)
        """
        try:
            # Validate input
            image_path = self._validate_image_index(image_index)

            # Load evaluator (lazy loading)
            self._load_evaluator()

            # Predict spacing
            spacing_x, spacing_y = self.evaluator.predict(image_path)

            # Prepare output
            output = {
                "spacing_x_mm": float(spacing_x),
                "spacing_y_mm": float(spacing_y),
                "unit": "mm/pixel",
            }

            metadata = {
                "image_index": image_index,
                "image_path": image_path,
                "analysis_status": "completed",
                "model_checkpoint": self.model_checkpoint,
            }

            print(
                f"[SpacingTool] Prediction complete: "
                f"x={spacing_x:.4f}, y={spacing_y:.4f} mm/pixel"
            )

            return output, metadata

        except Exception as e:
            error_msg = f"Spacing prediction failed: {str(e)}"
            print(f"[SpacingTool] {error_msg}")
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
