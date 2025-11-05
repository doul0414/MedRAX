"""TI-RADS feature analysis tool for thyroid nodules."""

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


class TIRADSInput(BaseModel):
    """Input schema for TI-RADS feature analysis."""

    image_index: int = Field(
        ...,
        description="Index of the image to analyze TI-RADS features for (0-based).",
    )


class TIRADSFeaturesTool(BaseTool):
    """
    Analyzes TI-RADS (Thyroid Imaging Reporting and Data System) features.

    This tool evaluates thyroid nodules according to TI-RADS criteria, providing
    detailed descriptions of:
    - Composition (solid, cystic, mixed)
    - Echogenicity (hypoechoic, isoechoic, hyperechoic)
    - Margin characteristics (smooth, irregular, ill-defined)
    - Echogenic foci (calcifications, colloid, artifacts)

    Returns professional medical descriptions of each TI-RADS feature category.
    """

    name: str = "diagnose_tirads_features"
    description: str = (
        "Analyzes thyroid nodule characteristics according to TI-RADS (Thyroid Imaging Reporting and Data System) criteria. "
        "Evaluates composition, echogenicity, margin, and echogenic foci features. "
        "Returns detailed medical descriptions for each TI-RADS category. "
        "Use this tool for comprehensive nodule feature characterization following standardized reporting guidelines."
    )
    args_schema: Type[BaseModel] = TIRADSInput

    # Tool-specific attributes
    predictor: Optional[Any] = None
    tirads_predictor_dir: str = ""
    model_checkpoint: str = ""
    backbone_name: str = "swin_t"
    image_paths: list = []

    def __init__(
        self,
        tirads_predictor_dir: str,
        model_checkpoint: str,
        image_paths: list,
        backbone_name: str = "swin_t",
        **kwargs: Any,
    ):
        """
        Initialize TI-RADS feature analysis tool.

        Args:
            tirads_predictor_dir: Directory containing TI-RADS predictor code
            model_checkpoint: Path to TI-RADS model checkpoint
            image_paths: List of image file paths
            backbone_name: Model backbone architecture name
        """
        super().__init__(**kwargs)
        self.tirads_predictor_dir = tirads_predictor_dir
        self.model_checkpoint = model_checkpoint
        self.image_paths = image_paths
        self.backbone_name = backbone_name

    def _load_predictor(self) -> None:
        """Lazy load the TI-RADS predictor."""
        if self.predictor is not None:
            return

        print("[TIRADSTool] Loading TI-RADS predictor...")

        sys.path.insert(0, self.tirads_predictor_dir)
        from predictor import ThyroidPredictor

        self.predictor = ThyroidPredictor(
            model_path=self.model_checkpoint,
            backbone_name=self.backbone_name,
        )

        print("[TIRADSTool] Predictor loaded successfully")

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

    def _parse_report_string(self, report_string: str) -> Dict[str, str]:
        """Parse the formatted report string into a dictionary."""
        descriptions = {}
        lines = report_string.strip().split("\n")

        if len(lines) > 1:
            for line in lines[1:]:  # Skip title line
                parts = line.split(": ", 1)
                if len(parts) == 2:
                    key, value = parts
                    descriptions[key] = value

        return descriptions

    def _run(
        self,
        image_index: int,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Execute TI-RADS feature analysis.

        Returns:
            Tuple of (output_dict, metadata_dict)
        """
        try:
            # Validate input
            image_path = self._validate_image_index(image_index)

            # Load predictor (lazy loading)
            self._load_predictor()

            # Predict TI-RADS features
            report_string = self.predictor.predict(image_path, force_choice=True)

            # Parse report into structured format
            feature_descriptions = self._parse_report_string(report_string)

            # Prepare output
            output = {
                "feature_descriptions": feature_descriptions,
                "raw_report": report_string,
            }

            metadata = {
                "image_index": image_index,
                "image_path": image_path,
                "analysis_status": "completed",
                "model_checkpoint": self.model_checkpoint,
                "backbone": self.backbone_name,
            }

            print("[TIRADSTool] Analysis complete")
            print(f"[TIRADSTool] Features: {list(feature_descriptions.keys())}")

            return output, metadata

        except Exception as e:
            error_msg = f"TI-RADS feature analysis failed: {str(e)}"
            print(f"[TIRADSTool] {error_msg}")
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
