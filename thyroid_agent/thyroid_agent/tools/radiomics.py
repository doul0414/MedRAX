"""Radiomics feature extraction tool for thyroid nodules."""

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


class RadiomicsInput(BaseModel):
    """Input schema for radiomics feature extraction."""

    image_index: int = Field(
        ...,
        description="Index of the image to extract radiomics features from (0-based).",
    )
    mask_path: str = Field(
        ...,
        description="Path to the segmentation mask file (obtained from segment_and_classify_nodule tool).",
    )


class RadiomicsExtractionTool(BaseTool):
    """
    Extracts detailed radiomics features from thyroid nodules.

    This tool computes comprehensive shape and texture features from segmented nodules,
    including:
    - Shape features: area, perimeter, sphericity, elongation, etc.
    - First-order texture features: mean intensity, standard deviation, skewness, etc.

    Requires a segmentation mask from the segment_and_classify_nodule tool.
    Returns detailed quantitative feature measurements.
    """

    name: str = "extract_nodule_features"
    description: str = (
        "Extracts detailed radiomics features (shape and texture) from thyroid nodules. "
        "Computes quantitative measurements including area, perimeter, sphericity, elongation, "
        "mean intensity, standard deviation, and other texture features. "
        "Requires mask_path parameter from segment_and_classify_nodule tool output. "
        "Use this for detailed quantitative nodule characterization."
    )
    args_schema: Type[BaseModel] = RadiomicsInput

    # Tool-specific attributes
    radiomics_tool_dir: str = ""
    image_paths: list = []

    def __init__(
        self,
        radiomics_tool_dir: str,
        image_paths: list,
        **kwargs: Any,
    ):
        """
        Initialize radiomics feature extraction tool.

        Args:
            radiomics_tool_dir: Directory containing radiomics extractor code
            image_paths: List of image file paths
        """
        super().__init__(**kwargs)
        self.radiomics_tool_dir = radiomics_tool_dir
        self.image_paths = image_paths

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
        mask_path: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Execute radiomics feature extraction.

        Returns:
            Tuple of (output_dict, metadata_dict)
        """
        try:
            # Validate inputs
            image_path = self._validate_image_index(image_index)

            if not Path(mask_path).exists():
                raise FileNotFoundError(f"Mask file not found: {mask_path}")

            # Import radiomics extractor
            sys.path.insert(0, self.radiomics_tool_dir)
            from radiomics_extractor import RadiomicsExtractor

            # Extract features
            extractor = RadiomicsExtractor()
            features_dict = extractor.extract_features(image_path, mask_path)

            # Prepare output
            num_shape = len(features_dict["shape_features"])
            num_texture = len(features_dict["texture_features"])

            output = {
                "shape_features": features_dict["shape_features"],
                "texture_features": features_dict["texture_features"],
                "num_shape_features": num_shape,
                "num_texture_features": num_texture,
                "total_features": num_shape + num_texture,
            }

            metadata = {
                "image_index": image_index,
                "image_path": image_path,
                "mask_path": mask_path,
                "analysis_status": "completed",
            }

            print(
                f"[RadiomicsTool] Extraction complete: "
                f"{num_shape} shape features, {num_texture} texture features"
            )

            # Debug output
            print("\n[RadiomicsTool] Feature details:")
            for k, v in features_dict["shape_features"].items():
                print(f"  [Shape] {k}: {v}")
            for k, v in features_dict["texture_features"].items():
                print(f"  [Texture] {k}: {v}")

            return output, metadata

        except Exception as e:
            error_msg = f"Radiomics extraction failed: {str(e)}"
            print(f"[RadiomicsTool] {error_msg}")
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
        mask_path: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Async execution (currently calls sync version)."""
        return self._run(image_index, mask_path, run_manager=None)
