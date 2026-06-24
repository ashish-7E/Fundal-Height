# MMPose Visualization Guide

This guide explains how to use the new MMPose keypoint visualization functions added to `debug_viz.py`.

## Overview

The MMPose visualizations help you:
- **Verify pose keypoint detection accuracy** before using them in measurements
- **Debug measurement pipeline** by visualizing which keypoints were detected and their confidence scores
- **Create belly measurement visualizations** similar to your reference image (colored dots for measurement points)
- **Calculate real-world distances** between keypoints using calibration scale

## Reference Image Example

Your reference image shows:
- **Green dots** on left and right flanks (lateral measurement points)
- **Red dot** at belly center (central measurement point)
- **Lines connecting points** for distance visualization

The new functions replicate this style for your fundal height measurement pipeline.

## Available Functions

### 1. `viz_mmpose_keypoints()` - Single Image Visualization

Visualize MMPose-detected keypoints on one image with highlighted measurement points.

#### Parameters:
```python
viz_mmpose_keypoints(
    image_path,           # Path to input image
    keypoints_data,       # Dict with keypoints, scores, skeleton, joint_names
    output_dir,           # Output directory
    prefix="mmpose_keypoints",
    confidence_threshold=0.5,      # Only show keypoints with this confidence or higher
    show_skeleton=True,            # Draw lines connecting joints
    measurement_points=None,       # Indices of keypoints to highlight
    measurement_colors=None        # Colors for measurement points (BGR)
)
```

#### Data Structure:
```python
keypoints_data = {
    "keypoints": [
        [x1, y1],          # Pixel coordinates of each joint
        [x2, y2],
        ...
    ],
    "scores": [conf1, conf2, ...],  # Confidence (0-1) for each joint
    "joint_names": ["left_hip", "right_hip", ...],  # Names of joints
    "skeleton": [
        [joint_idx_1, joint_idx_2],  # Indices of joints to connect
        ...
    ]
}
```

#### Colors (BGR format for OpenCV):
- Green: `(0, 255, 0)`
- Red: `(0, 0, 255)`
- Blue: `(255, 0, 0)`
- Cyan: `(255, 255, 0)`
- Yellow: `(0, 255, 255)`
- Magenta: `(255, 0, 255)`

#### Example:
```python
from src.visualization.debug_viz import viz_mmpose_keypoints

keypoints_data = {
    "keypoints": [[150, 200], [300, 180], [450, 200]],
    "scores": [0.95, 0.98, 0.92],
    "joint_names": ["left_flank", "belly_center", "right_flank"],
    "skeleton": [[0, 1], [1, 2]]
}

measurement_points = [0, 1, 2]
measurement_colors = [
    (0, 255, 0),    # Green - left
    (0, 0, 255),    # Red - center
    (0, 255, 0),    # Green - right
]

output = viz_mmpose_keypoints(
    image_path="belly_image.jpg",
    keypoints_data=keypoints_data,
    output_dir="output/viz",
    measurement_points=measurement_points,
    measurement_colors=measurement_colors
)
```

### 2. `viz_mmpose_multiple_frames()` - Batch Processing

Process multiple images at once using predictions stored in a JSON file.

#### Parameters:
```python
viz_mmpose_multiple_frames(
    image_dir,              # Directory containing input images
    predictions_json_path,  # JSON file with predictions for all frames
    output_dir,             # Output directory
    prefix="mmpose",
    confidence_threshold=0.5,
    measurement_point_names=None  # Names of joints to highlight
)
```

#### JSON File Format:
```json
{
  "image_001.jpg": {
    "keypoints": [[x1, y1], [x2, y2], ...],
    "scores": [conf1, conf2, ...],
    "joint_names": ["left_flank", "belly_center", "right_flank"],
    "skeleton": [[0, 1], [1, 2]]
  },
  "image_002.jpg": { ... }
}
```

#### Example:
```python
from src.visualization.debug_viz import viz_mmpose_multiple_frames

saved_paths = viz_mmpose_multiple_frames(
    image_dir="data/input/balloon_005_frames",
    predictions_json_path="output/mmpose_predictions.json",
    output_dir="output/viz/keypoints",
    measurement_point_names=["left_flank", "belly_center", "right_flank"]
)
```

### 3. `viz_mmpose_belly_measurements()` - Specialized Belly Measurement

Create measurement visualizations with pixel-to-cm conversion and distance labels.
This is the most specialized version for fundal height measurements.

#### Parameters:
```python
viz_mmpose_belly_measurements(
    image_path,           # Belly image
    keypoints_data,       # MMPose detections
    scale_cm_per_pixel,   # Calibration scale (from ArUco or manual picker)
    output_dir,           # Output directory
    prefix="mmpose_measurements"
)
```

#### Features:
- Automatically identifies belly center, left flank, right flank from joint names
- Draws measurement lines between points
- Calculates and displays distances in **centimeters** and pixels
- Uses color coding: Green for flanks, Red for center
- Similar appearance to your reference belly image

#### Example:
```python
from src.visualization.debug_viz import viz_mmpose_belly_measurements

keypoints_data = {
    "keypoints": [[150, 200], [300, 180], [450, 200]],
    "scores": [0.95, 0.98, 0.92],
    "joint_names": ["left_flank", "belly_center", "right_flank"],
    "skeleton": [[0, 1], [1, 2]]
}

# Scale from calibration (e.g., from data/output/calibration_manual.json)
scale_cm_per_pixel = 0.0502

output = viz_mmpose_belly_measurements(
    image_path="data/input/balloon_005_frames/frame_001.jpg",
    keypoints_data=keypoints_data,
    scale_cm_per_pixel=scale_cm_per_pixel,
    output_dir="data/output/mmpose_measurements"
)
```

## Integration with Fundal Pipeline

### Step 1: Get MMPose Predictions

Run MMPose on your belly images:

```python
# Pseudocode - adapt to your MMPose setup
mmpose_predictions = {}
for frame in frames:
    result = mmpose_detector(frame)
    mmpose_predictions[frame_name] = {
        "keypoints": result.keypoints[0],  # [N, 2]
        "scores": result.keypoints[0][:, 2],  # Confidence scores
        "joint_names": mmpose_model.joint_names,
        "skeleton": mmpose_model.skeleton
    }

# Save to JSON
import json
with open("mmpose_predictions.json", "w") as f:
    json.dump(mmpose_predictions, f)
```

### Step 2: Get Scale Calibration

Use your existing ArUco or manual scale calibration:

```python
import json

# From ArUco detection or manual scale picker
with open("data/output/calibration_manual.json") as f:
    cal = json.load(f)
    
# Get scale from first frame with calibration
scale_cm_per_pixel = None
for frame_name, calib_data in cal.items():
    if "scale_cm_per_pixel" in calib_data:
        scale_cm_per_pixel = calib_data["scale_cm_per_pixel"]
        break
```

### Step 3: Generate Visualizations

```python
from src.visualization.debug_viz import (
    viz_mmpose_multiple_frames,
    viz_mmpose_belly_measurements
)

# Batch keypoint visualization
viz_mmpose_multiple_frames(
    image_dir="data/input/balloon_005_frames",
    predictions_json_path="mmpose_predictions.json",
    output_dir="data/output/mmpose_viz",
    measurement_point_names=["left_flank", "belly_center", "right_flank"]
)

# Individual measurement visualizations with distances
for frame_name, pred in mmpose_predictions.items():
    image_path = f"data/input/balloon_005_frames/{frame_name}"
    viz_mmpose_belly_measurements(
        image_path=image_path,
        keypoints_data=pred,
        scale_cm_per_pixel=scale_cm_per_pixel,
        output_dir="data/output/mmpose_measurements"
    )
```

## Output Examples

### Example 1: Basic Keypoint Visualization
```
Image with:
- Yellow header showing "MMPose: 3/3 joints detected  avg_conf=0.95"
- Skeleton lines connecting joints (light yellow)
- Green circles for left/right measurements
- Red circle for center measurement
- Joint labels and white outlines
```

### Example 2: Belly Measurements
```
Image with:
- Black header with "Belly Measurements (MMPose)"
- Measurement text showing "Left: 12.5cm (250px)" and "Right: 12.3cm (246px)"
- Green circles at left and right flanks
- Red circle at belly center
- Cyan lines connecting measurement points
```

## Troubleshooting

### No keypoints displayed:
- Check `confidence_threshold` - may be too high
- Verify `keypoints_data` structure matches expected format
- Check image path exists and is readable

### Measurement points not highlighted:
- Ensure `measurement_points` indices are valid (< number of keypoints)
- Check that joints have confidence > `confidence_threshold`
- Verify joint names match in `joint_names` list

### Distances not calculated:
- Make sure `scale_cm_per_pixel` is correct (from calibration)
- Verify joint names include "left", "center", "right" variants
- Check that center joint has the highest confidence

### Skeleton not drawn:
- Set `show_skeleton=True` in function call
- Verify `skeleton` data structure has joint index pairs
- Check joint indices are within valid range

## Advanced: Custom Joint Naming

If your MMPose model uses different joint names, adapt the visualization:

```python
# Your joint names
custom_joints = ["shoulder_left", "torso_center", "shoulder_right"]
keypoints_data["joint_names"] = custom_joints

# Or use indices directly
measurement_points = [0, 1, 2]  # Indices, not names
```

## Performance Notes

- Single image: ~50-100ms for visualization
- Batch processing: Depends on number of frames and image resolution
- Memory: Proportional to image resolution and number of keypoints
- Output: JPG files (~1-3MB per image depending on resolution)

## Files

- `debug_viz.py` - Main module with all visualization functions
- `mmpose_viz_example.py` - Example usage code
- `MMPOSE_VIZ_README.md` - This documentation
