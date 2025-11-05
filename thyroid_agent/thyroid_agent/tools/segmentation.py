"""Thyroid nodule segmentation and classification tool."""

import sys
import traceback
from pathlib import Path
from typing import Dict, Optional, Tuple, Type, Any

import torch
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool


class SegmentationInput(BaseModel):
    """Input schema for segmentation and classification."""

    image_index: int = Field(
        ...,
        description="Index of the image to analyze (0-based). Use this to select which image from the provided list to segment and classify.",
    )


class SegmentationClassificationTool(BaseTool):
    """
    Segments thyroid nodules and classifies them as benign or malignant.

    This tool performs two tasks:
    1. Segments the thyroid nodule region in the ultrasound image
    2. Classifies the nodule as benign or malignant with confidence score

    Returns:
    - Segmentation mask path (can be used by other tools)
    - Classification result (benign/malignant)
    - Confidence score
    - Nodule area in pixels
    """

    name: str = "segment_and_classify_nodule"
    description: str = (
        "Performs thyroid nodule segmentation and benign/malignant classification on ultrasound images. "
        "This is a fundamental tool that should be called first for each image. "
        "Returns: segmentation mask path, classification (benign/malignant), confidence score, and nodule area. "
        "The mask_path output can be used as input for other tools like extract_nodule_features."
    )
    args_schema: Type[BaseModel] = SegmentationInput

    # Tool-specific attributes
    model: Optional[Any] = None
    device: str = "cuda"
    model_checkpoint: str = ""
    model_dir: str = ""
    image_paths: list = []
    temp_dir: Path = None

    def __init__(
        self,
        model_checkpoint: str,
        model_dir: str,
        image_paths: list,
        temp_dir: str = "./temp_agent_results",
        device: str = "cuda",
        **kwargs: Any,
    ):
        """
        Initialize the segmentation and classification tool.

        Args:
            model_checkpoint: Path to the trained model checkpoint
            model_dir: Directory containing the model code
            image_paths: List of image file paths
            temp_dir: Directory to save temporary results
            device: Device to run inference on ('cuda' or 'cpu')
        """
        super().__init__(**kwargs)
        self.model_checkpoint = model_checkpoint
        self.model_dir = model_dir
        self.image_paths = image_paths
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.device = device if torch.cuda.is_available() else "cpu"

    def _load_model(self) -> None:
        """Lazy load the segmentation model."""
        if self.model is not None:
            return

        print(f"[SegmentationTool] Loading model from {self.model_checkpoint}...")

        # Add model directory to Python path
        sys.path.insert(0, self.model_dir)
        from model import MultiTaskSwinUNet

        # Initialize model
        self.model = MultiTaskSwinUNet(
            img_size=224,
            patch_size=4,
            in_chans=3,
            num_classes=2,
            embed_dim=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            window_size=7,
        )

        # Load checkpoint
        checkpoint = torch.load(
            self.model_checkpoint,
            map_location=self.device,
            weights_only=False,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        print("[SegmentationTool] Model loaded successfully")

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

    def _preprocess_image(self, image_path: str) -> Tuple[torch.Tensor, tuple]:
        """Preprocess image for model input."""
        from torchvision import transforms

        img = Image.open(image_path).convert("RGB")
        original_size = img.size

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        img_tensor = transform(img).unsqueeze(0).to(self.device)
        return img_tensor, original_size

    def _postprocess_mask(
        self,
        seg_output: torch.Tensor,
        original_size: tuple,
        image_index: int,
    ) -> Tuple[str, int]:
        """Postprocess segmentation mask and save to file."""
        # Get mask prediction
        seg_pred = torch.sigmoid(seg_output)[0, 0].cpu().numpy()
        seg_mask = (seg_pred > 0.5).astype(np.uint8)

        # Resize to original size
        mask_pil = Image.fromarray(seg_mask * 255)
        mask_original = mask_pil.resize(original_size, Image.NEAREST)
        mask_array = np.array(mask_original) > 127

        # Calculate nodule area
        nodule_area = int(np.sum(mask_array))

        # Save mask
        mask_filename = f"mask_img{image_index}.png"
        mask_path = self.temp_dir / mask_filename
        mask_original.save(mask_path)

        return str(mask_path), nodule_area

    def _run(
        self,
        image_index: int,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Execute segmentation and classification.

        Returns:
            Tuple of (output_dict, metadata_dict)
        """
        try:
            # Validate input
            image_path = self._validate_image_index(image_index)

            # Load model (lazy loading)
            self._load_model()

            # Preprocess image
            img_tensor, original_size = self._preprocess_image(image_path)

            # Run inference
            with torch.no_grad():
                cls_out, seg_out = self.model(img_tensor)

                # Classification result
                cls_probs = torch.softmax(cls_out, dim=1)[0].cpu()
                best_threshold = 0.4078  # Validated threshold
                cls_pred = 1 if cls_probs[1] > best_threshold else 0
                confidence = cls_probs[cls_pred].item()
                classification = "malignant" if cls_pred == 1 else "benign"

                # Segmentation result
                mask_path, nodule_area = self._postprocess_mask(
                    seg_out, original_size, image_index
                )

            nodule_detected = nodule_area > 100

            # Prepare output
            output = {
                "nodule_detected": nodule_detected,
                "classification": classification,
                "confidence": float(confidence),
                "malignant_probability": float(cls_probs[1]),
                "nodule_area_pixels": nodule_area,
                "mask_path": mask_path,
            }

            metadata = {
                "image_index": image_index,
                "image_path": image_path,
                "analysis_status": "completed",
                "model_checkpoint": self.model_checkpoint,
            }

            if nodule_detected:
                print(
                    f"[SegmentationTool] Analysis complete: {classification} "
                    f"(confidence: {confidence:.2%}, malignant prob: {cls_probs[1]:.2%})"
                )
            else:
                print("[SegmentationTool] No nodule detected in this image")

            return output, metadata

        except Exception as e:
            error_msg = f"Segmentation failed: {str(e)}"
            print(f"[SegmentationTool] {error_msg}")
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
