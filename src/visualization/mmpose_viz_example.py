"""
Example usage of MMPose visualization functions from debug_viz.py

This file demonstrates how to:
1. Visualize MMPose keypoints on a single image
2. Batch process multiple images
3. Create specialized belly measurement visualizations
"""

import os
import json
import numpy as np
from debug_viz import (
    viz_mmpose_keypoints,
    viz_mmpose_multiple_frames,
    viz_mmpose_belly_measurements
)


def example_single_image_visualization():
    """
    Visualize MMPose keypoints on a single image.
    Similar to the reference belly image with colored measurement points.
    """
    
    # Example 1: Basic visualization with pose keypoints
    image_path = "/path/to/belly_image.jpg"
    output_dir = "/path/to/output"
    
    # Structure of keypoints data (from MMPose detector)
    keypoints_data = {
        "keypoints": [
            [150.5, 200.3],  # Joint 0 (e.g., left flank)
            [300.2, 180.5],  # Joint 1 (e.g., center/navel)
            [450.8, 200.1],  # Joint 2 (e.g., right flank)
        ],
        "scores": [0.95, 0.98, 0.92],  # Confidence scores
        "joint_names": ["left_flank", "belly_center", "right_flank"],
        "skeleton": [
            [0, 1],  # Connect left to center
            [1, 2],  # Connect center to right
        ]
    }
    
    # Measurement points: indices 0, 1, 2 (left, center, right)
    # Colors in BGR format
    measurement_points = [0, 1, 2]
    measurement_colors = [
        (0, 255, 0),    # Green for left flank
        (0, 0, 255),    # Red for belly center
        (0, 255, 0),    # Green for right flank
    ]
    
    # Create visualization
    output_path = viz_mmpose_keypoints(
        image_path=image_path,
        keypoints_data=keypoints_data,
        output_dir=output_dir,
        prefix="example_belly",
        confidence_threshold=0.5,
        show_skeleton=True,
        measurement_points=measurement_points,
        measurement_colors=measurement_colors
    )
    
    print(f"Visualization saved to: {output_path}")


def example_batch_visualization():
    """
    Batch process multiple images with MMPose predictions stored in JSON.
    """
    
    image_dir = "/path/to/image/folder"
    predictions_json = "/path/to/predictions.json"
    output_dir = "/path/to/output"
    
    # JSON file structure:
    # {
    #     "image_001.jpg": {
    #         "keypoints": [[x1, y1], [x2, y2], ...],
    #         "scores": [conf1, conf2, ...],
    #         "skeleton": [[0, 1], [1, 2], ...],
    #         "joint_names": ["left_flank", "belly_center", "right_flank"]
    #     },
    #     "image_002.jpg": {...}
    # }
    
    measurement_point_names = ["left_flank", "belly_center", "right_flank"]
    
    saved_visualizations = viz_mmpose_multiple_frames(
        image_dir=image_dir,
        predictions_json_path=predictions_json,
        output_dir=output_dir,
        prefix="mmpose_batch",
        confidence_threshold=0.5,
        measurement_point_names=measurement_point_names
    )
    
    print(f"Saved {len(saved_visualizations)} visualizations")
    for path in saved_visualizations:
        print(f"  - {path}")


def example_belly_measurements_visualization():
    """
    Create specialized belly measurement visualization with distance calculations.
    This is tailored for the fundal height measurement pipeline.
    """
    
    image_path = "/path/to/belly_image.jpg"
    output_dir = "/path/to/output"
    
    # Scale from calibration (e.g., from ArUco or manual scale picker)
    scale_cm_per_pixel = 0.05  # 0.05 cm per pixel
    
    # MMPose keypoint detections
    keypoints_data = {
        "keypoints": [
            [150.5, 200.3],  # Left flank
            [300.2, 180.5],  # Belly center/navel
            [450.8, 200.1],  # Right flank
            # Can include more keypoints for body pose estimation
        ],
        "scores": [0.95, 0.98, 0.92],
        "joint_names": ["left_flank", "belly_center", "right_flank"],
        "skeleton": [
            [0, 1],  # Left to center
            [1, 2],  # Center to right
        ]
    }
    
    output_path = viz_mmpose_belly_measurements(
        image_path=image_path,
        keypoints_data=keypoints_data,
        scale_cm_per_pixel=scale_cm_per_pixel,
        output_dir=output_dir,
        prefix="belly_measurements"
    )
    
    print(f"Measurement visualization saved to: {output_path}")


def create_example_predictions_json():
    """
    Helper function to create an example predictions JSON file.
    This shows the expected format for batch processing.
    """
    
    predictions = {
        "balloon_005_frame_001.jpg": {
            "keypoints": [
                [150.5, 200.3],
                [300.2, 180.5],
                [450.8, 200.1],
            ],
            "scores": [0.95, 0.98, 0.92],
            "joint_names": ["left_flank", "belly_center", "right_flank"],
            "skeleton": [[0, 1], [1, 2]]
        },
        "balloon_005_frame_002.jpg": {
            "keypoints": [
                [152.1, 202.5],
                [302.3, 182.1],
                [448.9, 201.5],
            ],
            "scores": [0.93, 0.97, 0.91],
            "joint_names": ["left_flank", "belly_center", "right_flank"],
            "skeleton": [[0, 1], [1, 2]]
        },
    }
    
    output_path = "/path/to/mmpose_predictions.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(predictions, f, indent=2)
    
    print(f"Example predictions file created: {output_path}")
    return output_path


if __name__ == "__main__":
    """
    Uncomment the examples you want to run:
    """
    
    # example_single_image_visualization()
    # example_batch_visualization()
    # example_belly_measurements_visualization()
    # create_example_predictions_json()
    
    print("MMPose visualization examples ready!")
    print("See the function docstrings for more details on each visualization type.")
