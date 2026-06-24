"""
Debug visualization module.

Generates visual debug outputs at each pipeline stage so you can verify
landmarks, skeleton, measurements, and scale correctness.

This module covers the BELLY pipeline.

Visualization Functions:
========================

**MMPose Keypoint Detection:**
  - viz_mmpose_keypoints(): Visualize pose keypoints on a single image with confidence filtering,
    skeleton connections, and highlighted measurement points (similar to the reference belly image).
  
  - viz_mmpose_multiple_frames(): Batch process multiple images with MMPose predictions from a JSON file.
  
  - viz_mmpose_belly_measurements(): Specialized visualization for belly measurements showing
    center point and lateral flank measurements with pixel-to-cm conversion and distance labels.

**Other Stages:**
  - ArUco marker detection
  - Manual scale calibration  
  - SAM3 segmentation overlay
  - 3D point cloud rendering (multiple views)
  - Belly mesh with back plane
  - Belly button localization
  - Gradient flow convergence
  - And more...

"""

import os
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─── Color palette ────────────────────────────────────────────────
COLORS_BGR = {
    "left_hip": (0, 0, 255), "left_knee": (0, 100, 255), "left_ankle": (0, 200, 255),
    "right_hip": (255, 0, 0), "right_knee": (255, 100, 0), "right_ankle": (255, 200, 0),
}
COLORS_RGB = {
    "left_hip": [1, 0, 0], "left_knee": [1, 0.4, 0], "left_ankle": [1, 0.8, 0],
    "right_hip": [0, 0, 1], "right_knee": [0, 0.4, 1], "right_ankle": [0, 0.8, 1],
}
SKELETON = [
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_hip", "right_hip"),
]
JOINT_LABELS_SHORT = {
    "left_hip": "L-Hip", "left_knee": "L-Knee", "left_ankle": "L-Ankle",
    "right_hip": "R-Hip", "right_knee": "R-Knee", "right_ankle": "R-Ankle",
}


# ─── Helper: dashed line ─────────────────────────────────────────
def _draw_dashed_line(img, p1, p2, color, thickness, dash_len=15):
    x1, y1 = p1; x2, y2 = p2
    dist = np.sqrt((x2-x1)**2 + (y2-y1)**2)
    if dist < 1: return
    dx, dy = (x2-x1)/dist*dash_len, (y2-y1)/dist*dash_len
    for i in range(0, int(dist/dash_len), 2):
        cv2.line(img, (int(x1+dx*i), int(y1+dy*i)),
                 (int(x1+dx*min(i+1, int(dist/dash_len))), int(y1+dy*min(i+1, int(dist/dash_len)))),
                 color, thickness)


# ─── Helper: cylinder mesh ───────────────────────────────────────
def _create_line_mesh(p1, p2, color, radius=0.003):
    import open3d as o3d
    p1, p2 = np.array(p1, float), np.array(p2, float)
    length = np.linalg.norm(p2-p1)
    if length < 1e-6: return o3d.geometry.TriangleMesh()
    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length, resolution=8, split=1)
    cyl.paint_uniform_color(color)
    d = (p2-p1)/length
    z = np.array([0,0,1])
    ra = np.cross(z, d)
    rn = np.linalg.norm(ra)
    if rn < 1e-6:
        R = np.diag([1,-1,-1]) if d[2]<0 else np.eye(3)
    else:
        ra /= rn; a = np.arccos(np.clip(np.dot(z,d),-1,1))
        K = np.array([[0,-ra[2],ra[1]],[ra[2],0,-ra[0]],[-ra[1],ra[0],0]])
        R = np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K)
    cyl.rotate(R, center=[0,0,0]); cyl.translate((p1+p2)/2)
    return cyl


# ─── Stage: MMPose keypoint detection ──────────────────────────────

def viz_mmpose_keypoints(image_path, keypoints_data, output_dir, prefix="mmpose_keypoints",
                          confidence_threshold=0.5, show_skeleton=True,
                          measurement_points=None, measurement_colors=None):
    """
    Visualize MMPose-detected keypoints on an image, similar to the belly measurement example.
    
    Args:
        image_path: Path to the input image file.
        keypoints_data: Dict with 'keypoints' and optionally 'skeleton' and 'scores'.
                       Format: {'keypoints': [(x,y), ...], 'scores': [conf, ...], 
                               'skeleton': [('joint1', 'joint2'), ...], 'joint_names': [...]}
        output_dir: Directory to save the visualization.
        prefix: Prefix for the output filename.
        confidence_threshold: Only draw keypoints with confidence >= this value.
        show_skeleton: Whether to draw skeleton lines connecting joints.
        measurement_points: List of specific joint indices or names to highlight as measurements.
        measurement_colors: List of colors for measurement points (BGR format).
    
    Returns:
        Path to the saved visualization, or None if failed.
    """
    if not os.path.exists(image_path):
        return None
    os.makedirs(output_dir, exist_ok=True)
    
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    keypoints = keypoints_data.get("keypoints", [])
    scores = keypoints_data.get("scores", [1.0] * len(keypoints))
    skeleton = keypoints_data.get("skeleton", [])
    joint_names = keypoints_data.get("joint_names", [f"J{i}" for i in range(len(keypoints))])
    
    if not keypoints:
        return None
    
    # Default measurement points: first (green), middle (red), last (green) if not specified
    if measurement_points is None:
        measurement_points = [0, len(keypoints)//2, len(keypoints)-1]
    if measurement_colors is None:
        measurement_colors = [(0, 255, 0), (0, 0, 255), (0, 255, 0)]  # BGR: green, red, green
    
    # Draw skeleton connections first (so they appear behind points)
    if show_skeleton and skeleton:
        for joint_idx_1, joint_idx_2 in skeleton:
            if isinstance(joint_idx_1, str):
                try:
                    joint_idx_1 = joint_names.index(joint_idx_1)
                except ValueError:
                    continue
            if isinstance(joint_idx_2, str):
                try:
                    joint_idx_2 = joint_names.index(joint_idx_2)
                except ValueError:
                    continue
            
            if (joint_idx_1 < len(keypoints) and joint_idx_2 < len(keypoints) and
                scores[joint_idx_1] >= confidence_threshold and 
                scores[joint_idx_2] >= confidence_threshold):
                pt1 = (int(keypoints[joint_idx_1][0]), int(keypoints[joint_idx_1][1]))
                pt2 = (int(keypoints[joint_idx_2][0]), int(keypoints[joint_idx_2][1]))
                cv2.line(img, pt1, pt2, (200, 200, 100), 2, cv2.LINE_AA)
    
    # Draw all keypoints (non-measurement)
    for i, (kpt, score) in enumerate(zip(keypoints, scores)):
        if score < confidence_threshold or i in measurement_points:
            continue
        x, y = int(kpt[0]), int(kpt[1])
        cv2.circle(img, (x, y), 4, (100, 150, 255), -1)  # Light orange
        cv2.circle(img, (x, y), 4, (150, 150, 150), 1)   # Gray outline
        if joint_names and i < len(joint_names):
            cv2.putText(img, joint_names[i], (x + 5, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    # Draw measurement points with larger circles and prominent colors
    for point_idx, color in zip(measurement_points, measurement_colors):
        if point_idx >= len(keypoints) or scores[point_idx] < confidence_threshold:
            continue
        x, y = int(keypoints[point_idx][0]), int(keypoints[point_idx][1])
        cv2.circle(img, (x, y), 8, color, -1)        # Filled circle
        cv2.circle(img, (x, y), 8, (255, 255, 255), 2)  # White outline
        if joint_names and point_idx < len(joint_names):
            label = joint_names[point_idx]
            cv2.putText(img, label, (x + 12, y - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Add header with detection info
    n_detected = sum(1 for s in scores if s >= confidence_threshold)
    avg_conf = np.mean([s for s in scores if s >= confidence_threshold]) if n_detected > 0 else 0
    header = f"MMPose: {n_detected}/{len(keypoints)} joints detected  avg_conf={avg_conf:.2f}"
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.putText(img, header, (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    out_path = os.path.join(output_dir, f"{prefix}_{os.path.basename(image_path)}")
    cv2.imwrite(out_path, img)
    print(f"  MMPose visualization: {out_path}")
    return out_path


def viz_mmpose_multiple_frames(image_dir, predictions_json_path, output_dir,
                                prefix="mmpose", confidence_threshold=0.5,
                                measurement_point_names=None):
    """
    Batch visualize MMPose predictions across multiple frames.
    
    Args:
        image_dir: Directory containing input images.
        predictions_json_path: Path to JSON file with frame-wise predictions.
                              Format: {filename: {keypoints, scores, skeleton, joint_names}}
        output_dir: Output directory for visualizations.
        prefix: Prefix for output filenames.
        confidence_threshold: Minimum confidence to draw keypoints.
        measurement_point_names: List of joint names to highlight as measurement points.
    
    Returns:
        List of paths to saved visualizations.
    """
    if not os.path.exists(predictions_json_path):
        return None
    
    with open(predictions_json_path) as f:
        predictions = json.load(f)
    
    if not predictions:
        return None
    
    os.makedirs(output_dir, exist_ok=True)
    saved = []
    
    for img_name, pred_data in predictions.items():
        img_path = os.path.join(image_dir, img_name)
        if not os.path.exists(img_path):
            continue
        
        # Identify measurement points by name
        measurement_points = []
        measurement_colors = []
        joint_names = pred_data.get("joint_names", [])
        
        if measurement_point_names:
            for name in measurement_point_names:
                if name in joint_names:
                    idx = joint_names.index(name)
                    measurement_points.append(idx)
                    # Color scheme: first=green, middle=red, rest=green
                    if len(measurement_points) == 2:
                        measurement_colors.append((0, 0, 255))  # Red for middle point
                    else:
                        measurement_colors.append((0, 255, 0))  # Green for others
        
        out = viz_mmpose_keypoints(
            img_path, pred_data, output_dir,
            prefix=f"{prefix}_{os.path.splitext(img_name)[0]}",
            confidence_threshold=confidence_threshold,
            show_skeleton=True,
            measurement_points=measurement_points if measurement_points else None,
            measurement_colors=measurement_colors if measurement_colors else None
        )
        if out:
            saved.append(out)
    
    return saved if saved else None


def viz_mmpose_belly_measurements(image_path, keypoints_data, scale_cm_per_pixel,
                                   output_dir, prefix="mmpose_measurements"):
    """
    Specialized visualization for belly measurements using MMPose keypoints.
    Shows measurement points with real-world distances calculated from pixel distances.
    
    Similar to the reference image: displays belly with measurement markers and distances.
    
    Args:
        image_path: Path to the belly image.
        keypoints_data: MMPose keypoint detection result.
                       Must include specific keypoints for belly measurement:
                       - 'belly_center' or similar for the central protrusion point
                       - 'left_flank' and 'right_flank' for lateral measurement points
        scale_cm_per_pixel: Calibration scale to convert pixel distances to cm.
        output_dir: Output directory for visualization.
        prefix: Prefix for output filename.
    
    Returns:
        Path to saved visualization, or None if failed.
    """
    if not os.path.exists(image_path):
        return None
    os.makedirs(output_dir, exist_ok=True)
    
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    keypoints = keypoints_data.get("keypoints", [])
    scores = keypoints_data.get("scores", [])
    joint_names = keypoints_data.get("joint_names", [])
    
    if not keypoints:
        return None
    
    # Map joint names to indices
    joint_map = {name: i for i, name in enumerate(joint_names)} if joint_names else {}
    
    # Identify key belly measurement points
    center_idx = None
    left_idx = None
    right_idx = None
    
    # Try various naming conventions
    for variant in [['belly_center', 'center', 'navel', 'belly_button'],
                    ['left_flank', 'left_side', 'left'],
                    ['right_flank', 'right_side', 'right']]:
        for name in variant:
            if name in joint_map:
                if 'left' in name:
                    left_idx = joint_map[name]
                elif 'right' in name:
                    right_idx = joint_map[name]
                else:
                    center_idx = joint_map[name]
                break
    
    # If we didn't find specific names, use first/middle/last as fallback
    if center_idx is None and len(keypoints) > 0:
        center_idx = len(keypoints) // 2
    if left_idx is None and len(keypoints) > 1:
        left_idx = 0
    if right_idx is None and len(keypoints) > 2:
        right_idx = len(keypoints) - 1
    
    h, w = img.shape[:2]
    
    # Draw skeleton/belly contour if available
    skeleton = keypoints_data.get("skeleton", [])
    if skeleton:
        for j1, j2 in skeleton:
            if (j1 < len(keypoints) and j2 < len(keypoints) and
                scores[j1] > 0.5 and scores[j2] > 0.5):
                pt1 = (int(keypoints[j1][0]), int(keypoints[j1][1]))
                pt2 = (int(keypoints[j2][0]), int(keypoints[j2][1]))
                cv2.line(img, pt1, pt2, (150, 150, 150), 2, cv2.LINE_AA)
    
    measurements_text = []
    
    # Draw measurement points and calculate distances
    if center_idx is not None and scores[center_idx] > 0.5:
        cx, cy = int(keypoints[center_idx][0]), int(keypoints[center_idx][1])
        cv2.circle(img, (cx, cy), 10, (0, 0, 255), -1)        # Red center
        cv2.circle(img, (cx, cy), 10, (255, 255, 255), 2)
        cv2.putText(img, "Center", (cx + 12, cy - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    if left_idx is not None and scores[left_idx] > 0.5:
        lx, ly = int(keypoints[left_idx][0]), int(keypoints[left_idx][1])
        cv2.circle(img, (lx, ly), 8, (0, 255, 0), -1)         # Green left
        cv2.circle(img, (lx, ly), 8, (255, 255, 255), 2)
        cv2.putText(img, "Left", (lx - 35, ly - 12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    if right_idx is not None and scores[right_idx] > 0.5:
        rx, ry = int(keypoints[right_idx][0]), int(keypoints[right_idx][1])
        cv2.circle(img, (rx, ry), 8, (0, 255, 0), -1)         # Green right
        cv2.circle(img, (rx, ry), 8, (255, 255, 255), 2)
        cv2.putText(img, "Right", (rx + 12, ry - 12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Draw measurement lines and calculate distances
    if center_idx is not None and left_idx is not None and scores[center_idx] > 0.5 and scores[left_idx] > 0.5:
        cx, cy = int(keypoints[center_idx][0]), int(keypoints[center_idx][1])
        lx, ly = int(keypoints[left_idx][0]), int(keypoints[left_idx][1])
        cv2.line(img, (lx, ly), (cx, cy), (0, 255, 200), 2, cv2.LINE_AA)
        
        pixel_dist_left = np.sqrt((cx - lx)**2 + (cy - ly)**2)
        cm_dist_left = pixel_dist_left * scale_cm_per_pixel
        mid_x, mid_y = (lx + cx) // 2, (ly + cy) // 2
        measurements_text.append(f"Left: {cm_dist_left:.1f}cm ({pixel_dist_left:.0f}px)")
        cv2.putText(img, f"{cm_dist_left:.1f}cm", (mid_x - 30, mid_y + 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2)
    
    if center_idx is not None and right_idx is not None and scores[center_idx] > 0.5 and scores[right_idx] > 0.5:
        cx, cy = int(keypoints[center_idx][0]), int(keypoints[center_idx][1])
        rx, ry = int(keypoints[right_idx][0]), int(keypoints[right_idx][1])
        cv2.line(img, (cx, cy), (rx, ry), (0, 255, 200), 2, cv2.LINE_AA)
        
        pixel_dist_right = np.sqrt((rx - cx)**2 + (ry - cy)**2)
        cm_dist_right = pixel_dist_right * scale_cm_per_pixel
        mid_x, mid_y = (cx + rx) // 2, (cy + ry) // 2
        measurements_text.append(f"Right: {cm_dist_right:.1f}cm ({pixel_dist_right:.0f}px)")
    
    # Add header with measurements
    header_height = 60 + len(measurements_text) * 20
    cv2.rectangle(img, (0, 0), (w, header_height), (0, 0, 0), -1)
    cv2.putText(img, "Belly Measurements (MMPose)", (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    for i, text in enumerate(measurements_text):
        cv2.putText(img, text, (15, 50 + i * 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 100), 1)
    
    out_path = os.path.join(output_dir, f"{prefix}_{os.path.basename(image_path)}")
    cv2.imwrite(out_path, img)
    print(f"  Belly measurements viz: {out_path}")
    return out_path


# ─── Stage: ArUco marker detection ─────────────────────────────────

def viz_aruco_detection(image_path, calibration_json_path, output_dir):
    """For each image with detected ArUco markers, draw the marker outline,
    corners, and the computed pixel side length + cm/pixel scale."""
    if not os.path.exists(calibration_json_path):
        return None
    with open(calibration_json_path) as f:
        cal = json.load(f)
    detections = cal.get("detections", {})
    if not detections:
        return None
    os.makedirs(output_dir, exist_ok=True)

    saved = []
    for img_name, dets in detections.items():
        img_path = os.path.join(image_path, img_name) if os.path.isdir(image_path) else image_path
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        for det in dets:
            corners = np.array(cal.get("detections", {}).get(img_name, [{}])[0].get("center"))
            cx, cy = int(det["center"][0]), int(det["center"][1])
            ps = det.get("pixel_size", 0)
            scale = det.get("scale_cm_per_pixel", 0)
            cv2.circle(img, (cx, cy), max(8, int(ps * 0.5)), (0, 255, 0), 4)
            label = f"ID={det.get('marker_id', '?')}  {ps:.0f}px  {scale:.4f}cm/px"
            cv2.rectangle(img, (cx - 200, cy - ps - 60), (cx + 200, cy - ps - 20), (0, 0, 0), -1)
            cv2.putText(img, label, (cx - 195, cy - ps - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        out_path = os.path.join(output_dir, f"aruco_{img_name}.jpg")
        cv2.imwrite(out_path, img)
        saved.append(out_path)
    return saved


# ─── Stage: Manual scale picker ────────────────────────────────────

def viz_scale_calibration(image_path, calibration_json_path, output_dir):
    """For each image with manual scale calibration, show the 2 clicked
    points, the connecting line, and the computed cm/pixel scale."""
    if not os.path.exists(calibration_json_path):
        return None
    with open(calibration_json_path) as f:
        cal = json.load(f)
    if not cal:
        return None

    os.makedirs(output_dir, exist_ok=True)
    saved = []
    for img_name, c in cal.items():
        if "p1" not in c or "p2" not in c:
            continue
        img_path = os.path.join(image_path, img_name) if os.path.isdir(image_path) else image_path
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        p1 = tuple(int(v) for v in c["p1"])
        p2 = tuple(int(v) for v in c["p2"])
        cv2.line(img, p1, p2, (255, 200, 0), 4, cv2.LINE_AA)
        cv2.circle(img, p1, 12, (0, 0, 255), -1)
        cv2.circle(img, p1, 12, (255, 255, 255), 2)
        cv2.circle(img, p2, 12, (0, 200, 0), -1)
        cv2.circle(img, p2, 12, (255, 255, 255), 2)
        midx = (p1[0] + p2[0]) // 2
        midy = (p1[1] + p2[1]) // 2
        d = float(c.get("real_distance_cm", 0))
        s = float(c.get("scale_cm_per_pixel", 0))
        obj = c.get("object_description", "")
        tag = c.get("tracking", "manual")
        text = f"{d:.2f}cm = {c.get('pixel_distance', 0):.0f}px ({s:.5f}cm/px) [{tag}] {obj}"
        cv2.rectangle(img, (midx - 400, midy - 40), (midx + 400, midy), (0, 0, 0), -1)
        cv2.putText(img, text, (midx - 395, midy - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out_path = os.path.join(output_dir, f"scale_{img_name}.jpg")
        cv2.imwrite(out_path, img)
        saved.append(out_path)
    return saved


# ─── Stage: SAM3 segmentation overlay ──────────────────────────────

def viz_segmentation_overlay(image_dir, segmentation_dir, output_dir,
                             alpha=0.45, mask_color=(255, 0, 255)):
    """Overlay SAM3 masks on the original images for visual verification."""
    seg_json = os.path.join(segmentation_dir, "segmentation.json")
    if not os.path.exists(seg_json):
        return None
    with open(seg_json) as f:
        seg = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
    saved = []
    for img_name, data in seg.items():
        img_path = data.get("image_path") or os.path.join(image_dir, img_name)
        mask_path = data.get("combined_mask_path")
        if not (img_path and mask_path and os.path.exists(img_path) and os.path.exists(mask_path)):
            continue
        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        overlay = img.copy()
        m = mask > 127
        overlay[m] = (np.array(mask_color) * alpha + img[m] * (1 - alpha)).astype(np.uint8)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 4)

        n = data.get("num_detections", 0)
        frac = data.get("combined_mask_fraction", 0) * 100
        scores = [round(d.get("score", 0), 2) for d in data.get("detections", [])]
        header = f"{n} detections  scores={scores}  mask={frac:.1f}% of frame"
        h, w = overlay.shape[:2]
        cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.putText(overlay, header, (10, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        out_path = os.path.join(output_dir, f"seg_{img_name}.jpg")
        cv2.imwrite(out_path, overlay)
        saved.append(out_path)
    return saved


# ─── Stage: 3D point cloud — multi-view rendering with matplotlib ──

def _render_pcd_matplotlib(points, colors=None, ax=None, sub=200_000, title=None,
                            highlight_pts=None, highlight_color="red", highlight_label=None,
                            extra_lines=None, view_elev=20, view_azim=-60):
    """Scatter-plot a point cloud on a 3D matplotlib axis."""
    if len(points) > sub:
        idx = np.random.RandomState(0).choice(len(points), sub, replace=False)
        points = points[idx]
        if colors is not None:
            colors = colors[idx]
    if ax is None:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
    if colors is None:
        c_arg = points[:, 2]
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                   c=c_arg, cmap="viridis", s=0.3, alpha=0.5)
    else:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                   c=np.clip(colors, 0, 1), s=0.3, alpha=0.5)
    if highlight_pts is not None and len(highlight_pts):
        hp = np.atleast_2d(highlight_pts)
        ax.scatter(hp[:, 0], hp[:, 1], hp[:, 2], c=highlight_color, s=80,
                   edgecolors="black", linewidth=1, label=highlight_label or "highlight")
    if extra_lines:
        for (p1, p2, color) in extra_lines:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                    color=color, linewidth=2)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.view_init(elev=view_elev, azim=view_azim)
    if title:
        ax.set_title(title, fontsize=10)
    return ax


def viz_pointcloud_views(pcd_path, output_dir, prefix="pc",
                         title_prefix="", highlight_pts=None,
                         highlight_label=None, extra_lines=None):
    """Render a point cloud from 3 standard views (front/side/top)."""
    import open3d as o3d
    if not os.path.exists(pcd_path):
        return None
    os.makedirs(output_dir, exist_ok=True)

    pcd = o3d.io.read_point_cloud(pcd_path)
    points = np.asarray(pcd.points)
    if len(points) == 0:
        return None
    colors = np.asarray(pcd.colors) if len(pcd.colors) else None

    views = [
        ("front", 10, -90, "Front (toward camera)"),
        ("side", 10, 0, "Side (X-axis)"),
        ("top", 89, -90, "Top-down"),
    ]
    saved = []
    fig = plt.figure(figsize=(15, 5))
    for i, (name, elev, azim, label) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        _render_pcd_matplotlib(
            points, colors, ax=ax,
            title=f"{title_prefix}{label}",
            highlight_pts=highlight_pts,
            highlight_label=highlight_label,
            extra_lines=extra_lines,
            view_elev=elev, view_azim=azim,
        )
    fig.suptitle(f"{title_prefix}{os.path.basename(pcd_path)} — {len(points)} points",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}_views.jpg")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    saved.append(out)
    return saved


# ─── Stage: Before/after outlier removal comparison ────────────────

def viz_pointcloud_compare(before_path, after_path, output_dir, label_before="raw", label_after="cleaned"):
    """Side-by-side render of two point clouds (e.g., before vs. after outlier removal)."""
    import open3d as o3d
    if not (os.path.exists(before_path) and os.path.exists(after_path)):
        return None
    os.makedirs(output_dir, exist_ok=True)
    pcd_b = o3d.io.read_point_cloud(before_path)
    pcd_a = o3d.io.read_point_cloud(after_path)
    pts_b = np.asarray(pcd_b.points)
    pts_a = np.asarray(pcd_a.points)
    col_b = np.asarray(pcd_b.colors) if len(pcd_b.colors) else None
    col_a = np.asarray(pcd_a.colors) if len(pcd_a.colors) else None

    fig = plt.figure(figsize=(12, 5))
    for i, (pts, cols, label) in enumerate([(pts_b, col_b, label_before),
                                              (pts_a, col_a, label_after)], 1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        _render_pcd_matplotlib(pts, cols, ax=ax,
                               title=f"{label} — {len(pts)} points",
                               view_elev=10, view_azim=-90)
    plt.tight_layout()
    out = os.path.join(output_dir, "pointcloud_compare.jpg")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


# ─── Stage: Belly mesh + back plane + protrusion direction ─────────

def viz_belly_mesh_with_plane(mesh_path, plane_point, plane_normal,
                               output_dir, prefix="belly_mesh"):
    """Render the belly mesh from multiple angles with the fitted back plane
    and protrusion direction visible."""
    import open3d as o3d
    if not os.path.exists(mesh_path):
        return None
    os.makedirs(output_dir, exist_ok=True)

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles)
    if len(V) == 0:
        return None

    plane_point = np.asarray(plane_point)
    plane_normal = np.asarray(plane_normal)
    plane_normal = plane_normal / (np.linalg.norm(plane_normal) + 1e-12)

    heights = (V - plane_point) @ plane_normal
    h_norm = (heights - heights.min()) / (heights.max() - heights.min() + 1e-12)

    extent = np.linalg.norm(V - plane_point, axis=1).max()
    u = np.cross(plane_normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(plane_normal, [0.0, 1.0, 0.0])
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(plane_normal, u)
    plane_grid = []
    for du in np.linspace(-extent, extent, 6):
        for dv in np.linspace(-extent, extent, 6):
            plane_grid.append(plane_point + du * u + dv * v)
    plane_grid = np.array(plane_grid)

    n_face_max = 5000
    if len(F) > n_face_max:
        sub = np.random.RandomState(0).choice(len(F), n_face_max, replace=False)
    else:
        sub = np.arange(len(F))

    from matplotlib import cm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    cmap = cm.get_cmap("plasma")
    triangles = V[F[sub]]
    avg_h_per_face = h_norm[F[sub]].mean(axis=1)
    face_colors = cmap(avg_h_per_face)
    face_colors[:, 3] = 0.7

    views = [("front", 10, -90), ("side", 10, 0), ("top", 89, -90)]
    fig = plt.figure(figsize=(15, 5))
    for i, (name, elev, azim) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        coll = Poly3DCollection(triangles, facecolors=face_colors,
                                  edgecolors="none", linewidths=0)
        ax.add_collection3d(coll)
        ax.set_xlim(V[:, 0].min(), V[:, 0].max())
        ax.set_ylim(V[:, 1].min(), V[:, 1].max())
        ax.set_zlim(V[:, 2].min(), V[:, 2].max())
        ax.scatter(plane_grid[:, 0], plane_grid[:, 1], plane_grid[:, 2],
                   c="cyan", s=8, alpha=0.6, label="back plane")
        center = V.mean(axis=0)
        tip = center + plane_normal * extent * 0.7
        ax.plot([center[0], tip[0]], [center[1], tip[1]], [center[2], tip[2]],
                color="lime", linewidth=3, label="protrusion dir")
        ax.scatter([tip[0]], [tip[1]], [tip[2]], c="lime", s=80, marker="^")
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"{name} — color = height above back plane")
        if i == 1:
            ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(f"{prefix} | {len(V)} verts, {len(F)} faces", fontsize=11, y=1.02)
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}_with_plane.jpg")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


# ─── NEW: Back plane fit quality overlay ───────────────────────────

def viz_back_plane_fit_quality(belly_pcd_path, plane_point, plane_normal,
                                output_dir, prefix="back_plane_quality"):
    """Scatter of all belly points projected onto the protrusion axis, with a
    vertical line at the 5th-percentile cutoff where the back plane sits.

    Lets you verify the plane is not cutting into the actual belly or floating
    too far behind it.  A second panel shows the residuals (distance of each
    point from the fitted plane) as a histogram — a tight distribution centred
    near zero confirms a good planar fit to the back surface.
    """
    import open3d as o3d
    if not os.path.exists(belly_pcd_path):
        return None
    os.makedirs(output_dir, exist_ok=True)

    pcd = o3d.io.read_point_cloud(belly_pcd_path)
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        return None

    pp = np.asarray(plane_point)
    pn = np.asarray(plane_normal)
    pn = pn / (np.linalg.norm(pn) + 1e-12)

    # Project all points onto protrusion axis (relative to centroid)
    centroid = pts.mean(axis=0)
    rel = pts - centroid
    h = rel @ pn  # signed height along protrusion axis

    # Where is the back-plane cut?
    plane_h_in_centroid_frame = float((pp - centroid) @ pn)

    # Signed distance from the back plane
    signed_dist = (pts - pp) @ pn

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ── Panel 1: height histogram with plane cutoff ──
    axes[0].hist(h * 100, bins=60, color="steelblue", edgecolor="none", alpha=0.8)
    axes[0].axvline(plane_h_in_centroid_frame * 100, color="red", lw=2,
                     linestyle="--", label=f"back plane (5th pct = {plane_h_in_centroid_frame*100:.1f} cm)")
    axes[0].set_xlabel("Height along protrusion axis (cm,  relative to centroid)")
    axes[0].set_ylabel("# points")
    axes[0].set_title("Point distribution along protrusion axis")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # ── Panel 2: signed distance from back plane ──
    axes[1].hist(signed_dist * 100, bins=60, color="coral", edgecolor="none", alpha=0.8)
    axes[1].axvline(0, color="black", lw=1.5, linestyle="-", label="back plane (0)")
    p5, p95 = np.percentile(signed_dist * 100, [5, 95])
    axes[1].axvline(p5, color="navy", lw=1.2, linestyle=":", label=f"5th pct = {p5:.1f} cm")
    axes[1].axvline(p95, color="navy", lw=1.2, linestyle=":", label=f"95th pct = {p95:.1f} cm")
    axes[1].set_xlabel("Signed distance from back plane (cm)  [+ = in front]")
    axes[1].set_ylabel("# points")
    axes[1].set_title("Distance from fitted back plane\n(should be mostly positive = in front of plane)")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # ── Panel 3: scatter of points coloured by height — top-down projection ──
    # Build in-plane basis (u, v) to project into 2D
    u_ax = np.cross(pn, [1.0, 0.0, 0.0])
    if np.linalg.norm(u_ax) < 1e-6:
        u_ax = np.cross(pn, [0.0, 1.0, 0.0])
    u_ax = u_ax / (np.linalg.norm(u_ax) + 1e-12)
    v_ax = np.cross(pn, u_ax)
    u_proj = rel @ u_ax
    v_proj = rel @ v_ax

    n_show = min(len(pts), 30_000)
    idx = np.random.RandomState(0).choice(len(pts), n_show, replace=False)
    sc = axes[2].scatter(u_proj[idx] * 100, v_proj[idx] * 100,
                          c=h[idx] * 100, cmap="plasma", s=2, alpha=0.6)
    plt.colorbar(sc, ax=axes[2], label="Height above centroid (cm)")
    # Draw back-plane boundary (it's a horizontal line in this projection)
    u_range = u_proj.max() - u_proj.min()
    axes[2].axhline(0, color="red", lw=1.5, linestyle="--", label="plane cut")
    axes[2].set_xlabel("u-axis on back plane (cm)")
    axes[2].set_ylabel("v-axis on back plane (cm)")
    axes[2].set_title("Top-down projection (colour = height)")
    axes[2].set_aspect("equal")
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    frac_behind = float((signed_dist < 0).mean())
    fig.suptitle(
        f"Back plane fit quality  —  "
        f"{frac_behind*100:.1f}% of belly points are BEHIND the plane "
        f"(should be < 10%)",
        fontsize=11,
    )
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}.jpg")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Back-plane quality viz: {out}")
    return out


# ─── Stage: Belly button localization (gradient flow) ──────────────

def viz_belly_button(mesh_path, belly_button_3d, plane_point, plane_normal,
                     output_dir, prefix="belly_button",
                     belly_button_info=None):
    """Render the belly mesh with the belly button highlighted."""
    import open3d as o3d
    if not os.path.exists(mesh_path) or belly_button_3d is None:
        return None
    os.makedirs(output_dir, exist_ok=True)

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles)
    if len(V) == 0 or len(F) == 0:
        return None

    bb = np.asarray(belly_button_3d)
    plane_point = np.asarray(plane_point)
    plane_normal = np.asarray(plane_normal)
    plane_normal = plane_normal / (np.linalg.norm(plane_normal) + 1e-12)
    heights = (V - plane_point) @ plane_normal
    h_norm = (heights - heights.min()) / (heights.max() - heights.min() + 1e-12)

    n_face_max = 5000
    if len(F) > n_face_max:
        sub = np.random.RandomState(0).choice(len(F), n_face_max, replace=False)
    else:
        sub = np.arange(len(F))

    from matplotlib import cm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    cmap = cm.get_cmap("plasma")
    triangles = V[F[sub]]
    avg_h_per_face = h_norm[F[sub]].mean(axis=1)
    face_colors = cmap(avg_h_per_face)
    face_colors[:, 3] = 0.8

    extent = np.linalg.norm(V - V.mean(axis=0), axis=1).max()
    needle_back = bb - plane_normal * extent * 0.20
    needle_fwd  = bb + plane_normal * extent * 0.20

    fig = plt.figure(figsize=(15, 5))
    views = [("front", 10, -90), ("isometric", 25, -45), ("side", 10, 0)]
    for i, (name, elev, azim) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        coll = Poly3DCollection(triangles, facecolors=face_colors,
                                  edgecolors="none", linewidths=0)
        ax.add_collection3d(coll)
        ax.set_xlim(V[:, 0].min(), V[:, 0].max())
        ax.set_ylim(V[:, 1].min(), V[:, 1].max())
        ax.set_zlim(V[:, 2].min(), V[:, 2].max())
        ax.plot([needle_back[0], needle_fwd[0]],
                [needle_back[1], needle_fwd[1]],
                [needle_back[2], needle_fwd[2]],
                color="lime", linewidth=2.5, alpha=0.9, label="protrusion dir")
        ax.scatter([bb[0]], [bb[1]], [bb[2]], c="red", s=350,
                    edgecolors="white", linewidth=2, marker="o",
                    label="Belly button", zorder=10)
        ax.scatter([bb[0]], [bb[1]], [bb[2]], c="red", s=80, marker="x", zorder=11)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(name)
        if i == 1:
            ax.legend(loc="upper left", fontsize=8)

    bb_cm = (bb * 100).round(1).tolist()
    title = f"Belly button at {bb_cm} cm"
    if belly_button_info:
        proto_h = belly_button_info.get("protrusion_height_cm")
        conv_frac = belly_button_info.get("convergence_fraction")
        method = belly_button_info.get("method", "?")
        n_lm = belly_button_info.get("n_local_maxima")
        bits = [f"method={method}"]
        if proto_h is not None:
            bits.append(f"max_protrusion={proto_h:.1f}cm")
        if conv_frac is not None:
            bits.append(f"flow_converged={conv_frac*100:.0f}% of verts")
        if n_lm is not None:
            bits.append(f"n_local_maxima={n_lm}")
        title += "  |  " + ", ".join(bits)

    fig.suptitle(title, fontsize=11, y=1.02)
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}.jpg")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def viz_belly_button_height_field(mesh_path, belly_button_3d, plane_point,
                                    plane_normal, output_dir,
                                    prefix="belly_button_height"):
    """2D top-down 'topographic' map of height above back plane."""
    import open3d as o3d
    if not os.path.exists(mesh_path) or belly_button_3d is None:
        return None
    os.makedirs(output_dir, exist_ok=True)

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    V = np.asarray(mesh.vertices)
    if len(V) == 0:
        return None

    bb = np.asarray(belly_button_3d)
    plane_point = np.asarray(plane_point)
    plane_normal = np.asarray(plane_normal)
    plane_normal = plane_normal / (np.linalg.norm(plane_normal) + 1e-12)

    u = np.cross(plane_normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(plane_normal, [0.0, 1.0, 0.0])
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(plane_normal, u)

    rel = V - plane_point
    u_coord = rel @ u
    v_coord = rel @ v
    h_coord = rel @ plane_normal

    bb_rel = bb - plane_point
    bb_u = bb_rel @ u
    bb_v = bb_rel @ v
    bb_h = bb_rel @ plane_normal

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sc = axes[0].scatter(u_coord * 100, v_coord * 100, c=h_coord * 100,
                          cmap="plasma", s=4, alpha=0.7)
    plt.colorbar(sc, ax=axes[0], label="Height above back plane (cm)")
    axes[0].scatter([bb_u * 100], [bb_v * 100], s=400,
                     facecolors="red", edgecolors="white",
                     linewidth=2.5, marker="o",
                     label=f"Belly button (h={bb_h*100:.1f}cm)", zorder=10)
    axes[0].scatter([bb_u * 100], [bb_v * 100], s=120, c="red",
                     marker="x", zorder=11)
    axes[0].set_xlabel("u-axis on back plane (cm)")
    axes[0].set_ylabel("v-axis on back plane (cm)")
    axes[0].set_title("Top-down: vertex projection colored by height")
    axes[0].set_aspect("equal")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    try:
        from scipy.interpolate import griddata
        u_min, u_max = u_coord.min(), u_coord.max()
        v_min, v_max = v_coord.min(), v_coord.max()
        nu, nv = 80, 80
        ui = np.linspace(u_min, u_max, nu)
        vi = np.linspace(v_min, v_max, nv)
        UI, VI = np.meshgrid(ui, vi)
        HI = griddata((u_coord, v_coord), h_coord, (UI, VI), method="linear",
                       fill_value=h_coord.min())
        cf = axes[1].contourf(UI * 100, VI * 100, HI * 100,
                                levels=20, cmap="plasma")
        axes[1].contour(UI * 100, VI * 100, HI * 100, levels=10,
                         colors="black", alpha=0.3, linewidths=0.5)
        plt.colorbar(cf, ax=axes[1], label="Height above back plane (cm)")
    except Exception as e:
        axes[1].text(0.5, 0.5, f"contour failed: {e}",
                      transform=axes[1].transAxes, ha="center", va="center")
    axes[1].scatter([bb_u * 100], [bb_v * 100], s=400,
                     facecolors="red", edgecolors="white",
                     linewidth=2.5, marker="o", zorder=10)
    axes[1].scatter([bb_u * 100], [bb_v * 100], s=120, c="red",
                     marker="x", zorder=11)
    axes[1].set_xlabel("u-axis on back plane (cm)")
    axes[1].set_ylabel("v-axis on back plane (cm)")
    axes[1].set_title("Topographic contours")
    axes[1].set_aspect("equal")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"Belly button localization — height field on back plane "
                 f"(max height = {h_coord.max()*100:.1f}cm)", fontsize=11)
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}.jpg")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def viz_belly_button_gradient_flow(mesh_path, belly_button_3d, plane_point,
                                     plane_normal, output_dir,
                                     prefix="belly_button_flow",
                                     n_arrows=200, max_steps=200):
    """Visualize where gradient flow converges."""
    import open3d as o3d
    if not os.path.exists(mesh_path) or belly_button_3d is None:
        return None
    os.makedirs(output_dir, exist_ok=True)

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles)
    n = len(V)
    if n == 0 or len(F) == 0:
        return None

    bb = np.asarray(belly_button_3d)
    plane_point = np.asarray(plane_point)
    plane_normal = np.asarray(plane_normal)
    plane_normal = plane_normal / (np.linalg.norm(plane_normal) + 1e-12)
    h = (V - plane_point) @ plane_normal

    from collections import defaultdict
    adj = defaultdict(set)
    for tri in F:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        adj[a].add(b); adj[a].add(c)
        adj[b].add(a); adj[b].add(c)
        adj[c].add(a); adj[c].add(b)
    adj = {k: list(v) for k, v in adj.items()}

    convergence = np.full(n, -1, dtype=int)
    for start in range(n):
        cur = start
        for _ in range(max_steps):
            neighbors = adj.get(cur, [])
            if not neighbors:
                break
            best = max(neighbors, key=lambda x: h[x])
            if h[best] <= h[cur]:
                break
            cur = best
        convergence[start] = cur

    unique, counts = np.unique(convergence[convergence >= 0], return_counts=True)
    mode_idx = int(unique[np.argmax(counts)])
    mode_count = int(counts.max())
    mode_frac = mode_count / float(n)
    n_local_maxima = int(len(unique))

    u = np.cross(plane_normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(plane_normal, [0.0, 1.0, 0.0])
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(plane_normal, u)
    rel = V - plane_point
    U_v = rel @ u
    V_v = rel @ v

    rng = np.random.RandomState(0)
    n_arrows = min(n_arrows, n)
    starts = rng.choice(n, n_arrows, replace=False)

    fig = plt.figure(figsize=(15, 5.5))

    from matplotlib import cm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    cmap = cm.get_cmap("plasma")
    h_norm = (h - h.min()) / (h.max() - h.min() + 1e-12)

    ax = fig.add_subplot(1, 3, 1, projection="3d")
    n_face_max = 3000
    if len(F) > n_face_max:
        sub = rng.choice(len(F), n_face_max, replace=False)
    else:
        sub = np.arange(len(F))
    triangles = V[F[sub]]
    avg_h_per_face = h_norm[F[sub]].mean(axis=1)
    face_colors = cmap(avg_h_per_face)
    face_colors[:, 3] = 0.45
    coll = Poly3DCollection(triangles, facecolors=face_colors,
                              edgecolors="none", linewidths=0)
    ax.add_collection3d(coll)
    ax.set_xlim(V[:, 0].min(), V[:, 0].max())
    ax.set_ylim(V[:, 1].min(), V[:, 1].max())
    ax.set_zlim(V[:, 2].min(), V[:, 2].max())
    for s in starts:
        end_idx = convergence[s]
        if end_idx < 0:
            continue
        color = "#00cc44" if end_idx == mode_idx else "#ff6644"
        alpha = 0.55 if end_idx == mode_idx else 0.35
        ax.plot([V[s, 0], V[end_idx, 0]],
                [V[s, 1], V[end_idx, 1]],
                [V[s, 2], V[end_idx, 2]],
                color=color, linewidth=0.8, alpha=alpha)
    ax.scatter([V[mode_idx, 0]], [V[mode_idx, 1]], [V[mode_idx, 2]],
                c="red", s=300, edgecolors="white", linewidth=2, marker="*",
                label="convergence apex", zorder=10)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.view_init(elev=20, azim=-60)
    ax.set_title(f"3D flow: {n_arrows} starts → apex\ngreen = main apex, red = other")

    ax2 = fig.add_subplot(1, 3, 2)
    end_pts_u = U_v[convergence[starts]]
    end_pts_v = V_v[convergence[starts]]
    start_u = U_v[starts]
    start_v = V_v[starts]
    dx = (end_pts_u - start_u) * 100
    dy = (end_pts_v - start_v) * 100
    main_mask = convergence[starts] == mode_idx
    other_mask = ~main_mask
    if main_mask.any():
        ax2.quiver(start_u[main_mask] * 100, start_v[main_mask] * 100,
                    dx[main_mask], dy[main_mask],
                    angles="xy", scale_units="xy", scale=1.0,
                    color="#00aa33", alpha=0.55, width=0.003,
                    label=f"→ main apex ({main_mask.sum()})")
    if other_mask.any():
        ax2.quiver(start_u[other_mask] * 100, start_v[other_mask] * 100,
                    dx[other_mask], dy[other_mask],
                    angles="xy", scale_units="xy", scale=1.0,
                    color="#cc3322", alpha=0.55, width=0.003,
                    label=f"→ other local max ({other_mask.sum()})")
    for lm_idx, lm_count in zip(unique, counts):
        is_main = lm_idx == mode_idx
        ax2.scatter([U_v[lm_idx] * 100], [V_v[lm_idx] * 100],
                     s=280 if is_main else 100,
                     facecolors="red" if is_main else "orange",
                     edgecolors="white", linewidth=2,
                     marker="*" if is_main else "o", zorder=10,
                     label=("apex (main)" if is_main else None))
        ax2.annotate(f"{lm_count}",
                      (U_v[lm_idx] * 100, V_v[lm_idx] * 100),
                      xytext=(6, 6), textcoords="offset points",
                      fontsize=8, fontweight="bold", color="white",
                      bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.7))
    ax2.set_aspect("equal")
    ax2.set_xlabel("u (cm)"); ax2.set_ylabel("v (cm)")
    ax2.set_title(f"Top-down: arrows from start → local max\n"
                  f"{n_local_maxima} local maxima, {mode_frac*100:.0f}% → main")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(1, 3, 3)
    color_palette = plt.get_cmap("tab10").colors + plt.get_cmap("Set3").colors
    target_to_color = {}
    for i, tgt in enumerate(unique):
        if tgt == mode_idx:
            target_to_color[int(tgt)] = (1.0, 0.0, 0.0, 0.7)
        else:
            target_to_color[int(tgt)] = (*color_palette[i % len(color_palette)], 0.6)
    vertex_colors = np.array([target_to_color.get(int(c), (0.5, 0.5, 0.5, 0.3))
                               for c in convergence])
    n_max = 6000
    if n > n_max:
        psub = rng.choice(n, n_max, replace=False)
    else:
        psub = np.arange(n)
    ax3.scatter(U_v[psub] * 100, V_v[psub] * 100, c=vertex_colors[psub], s=4)
    ax3.scatter([U_v[mode_idx] * 100], [V_v[mode_idx] * 100],
                 s=350, marker="*", c="red", edgecolors="white", linewidth=2,
                 zorder=10, label="main apex")
    ax3.set_aspect("equal")
    ax3.set_xlabel("u (cm)"); ax3.set_ylabel("v (cm)")
    ax3.set_title(f"Basin of attraction\nred = vertices → main apex")
    ax3.legend(loc="upper right", fontsize=9)
    ax3.grid(True, alpha=0.3)

    fig.suptitle(
        f"Gradient flow convergence — "
        f"{mode_count}/{n} verts ({mode_frac*100:.1f}%) → main apex, "
        f"{n_local_maxima} local maxima total.",
        fontsize=10,
    )
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}.jpg")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def viz_belly_button_cross_section(mesh_path, belly_button_3d, plane_point,
                                     plane_normal, output_dir,
                                     prefix="belly_button_section",
                                     pubis_3d=None, fundal_3d=None):
    """Cross-section profile through the belly button along two orthogonal planes.

    Extended: if pubis_3d and/or fundal_3d are supplied, they are also
    projected and labelled on the vertical-slice panel so you can see the
    full ante-posterior protrusion curve with all three clinical landmarks
    in one image.
    """
    import open3d as o3d
    if not os.path.exists(mesh_path) or belly_button_3d is None:
        return None
    os.makedirs(output_dir, exist_ok=True)

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    V = np.asarray(mesh.vertices)
    if len(V) == 0:
        return None

    bb = np.asarray(belly_button_3d)
    plane_point = np.asarray(plane_point)
    plane_normal = np.asarray(plane_normal)
    plane_normal = plane_normal / (np.linalg.norm(plane_normal) + 1e-12)

    u = np.cross(plane_normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(plane_normal, [0.0, 1.0, 0.0])
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(plane_normal, u)

    rel = V - plane_point
    U_v = rel @ u
    V_v = rel @ v
    H_v = rel @ plane_normal

    bb_rel = bb - plane_point
    bb_u = bb_rel @ u
    bb_v = bb_rel @ v
    bb_h = bb_rel @ plane_normal

    slice_thickness_m = 0.02

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Horizontal slice
    mask_h = np.abs(V_v - bb_v) < slice_thickness_m
    if mask_h.sum() > 5:
        order = np.argsort(U_v[mask_h])
        axes[0].plot(U_v[mask_h][order] * 100,
                      H_v[mask_h][order] * 100, "b.", markersize=3)
    axes[0].axvline(bb_u * 100, color="red", linestyle="--", alpha=0.7,
                     label=f"belly button (u={bb_u*100:.1f}cm, h={bb_h*100:.1f}cm)")
    axes[0].axhline(bb_h * 100, color="red", linestyle="--", alpha=0.4)
    axes[0].axhline(0, color="cyan", linestyle="-", alpha=0.5, label="back plane")
    axes[0].set_xlabel("u (cm)  — left ↔ right")
    axes[0].set_ylabel("Height above back plane (cm)")
    axes[0].set_title(f"Horizontal slice through belly button (±{slice_thickness_m*100:.0f}cm v-band)")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Vertical slice
    mask_v = np.abs(U_v - bb_u) < slice_thickness_m
    if mask_v.sum() > 5:
        order = np.argsort(V_v[mask_v])
        axes[1].plot(V_v[mask_v][order] * 100,
                      H_v[mask_v][order] * 100, "g.", markersize=3)
    axes[1].axvline(bb_v * 100, color="red", linestyle="--", alpha=0.7,
                     label=f"belly button (v={bb_v*100:.1f}cm)")
    axes[1].axhline(bb_h * 100, color="red", linestyle="--", alpha=0.4)
    axes[1].axhline(0, color="cyan", linestyle="-", alpha=0.5, label="back plane")

    # ── NEW: overlay pubic symphysis and fundal point on vertical slice ──
    if pubis_3d is not None:
        pub = np.asarray(pubis_3d)
        pub_rel = pub - plane_point
        pub_v = pub_rel @ v
        pub_h = pub_rel @ plane_normal
        axes[1].axvline(pub_v * 100, color="blue", linestyle="-.", linewidth=2,
                         label=f"pubic symphysis (v={pub_v*100:.1f}cm, h={pub_h*100:.1f}cm)",
                         alpha=0.85)
        axes[1].scatter([pub_v * 100], [pub_h * 100], s=180, c="blue",
                         marker="D", zorder=10)

    if fundal_3d is not None:
        fund = np.asarray(fundal_3d)
        fund_rel = fund - plane_point
        fund_v = fund_rel @ v
        fund_h = fund_rel @ plane_normal
        axes[1].axvline(fund_v * 100, color="green", linestyle="-.", linewidth=2,
                         label=f"fundal point (v={fund_v*100:.1f}cm, h={fund_h*100:.1f}cm)",
                         alpha=0.85)
        axes[1].scatter([fund_v * 100], [fund_h * 100], s=180, c="green",
                         marker="^", zorder=10)

    axes[1].set_xlabel("v (cm)  — top ↔ bottom")
    axes[1].set_ylabel("Height above back plane (cm)")
    axes[1].set_title(f"Vertical slice through belly button (±{slice_thickness_m*100:.0f}cm u-band)")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Belly cross-section profiles through the belly button"
                 + (" + clinical landmarks" if pubis_3d or fundal_3d else ""),
                 fontsize=11)
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}.jpg")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


# ─── NEW: Pubic symphysis + fundal point 3-D overlay ───────────────

def viz_pubis_fundal_overlay(mesh_path, belly_button_3d, pubis_3d,
                              fundal_3d, plane_point, plane_normal,
                              output_dir, prefix="pubis_fundal",
                              fundal_height_info=None):
    """Render the belly mesh with all three clinical landmarks marked:
      • Belly button  — red circle
      • Pubic symphysis proxy (hip midpoint)  — blue diamond
      • Fundal point (top of uterine bulge)   — green triangle

    A line is drawn from pubis to fundus with both the Euclidean and (if
    available) geodesic distance annotated on each of three views.
    """
    import open3d as o3d
    if not os.path.exists(mesh_path):
        return None
    if pubis_3d is None and fundal_3d is None:
        return None
    os.makedirs(output_dir, exist_ok=True)

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles)
    if len(V) == 0 or len(F) == 0:
        return None

    pp = np.asarray(plane_point)
    pn = np.asarray(plane_normal)
    pn = pn / (np.linalg.norm(pn) + 1e-12)

    heights = (V - pp) @ pn
    h_norm = (heights - heights.min()) / (heights.max() - heights.min() + 1e-12)

    n_face_max = 5000
    sub = (np.random.RandomState(0).choice(len(F), n_face_max, replace=False)
           if len(F) > n_face_max else np.arange(len(F)))

    from matplotlib import cm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    cmap = cm.get_cmap("plasma")
    triangles = V[F[sub]]
    avg_h_per_face = h_norm[F[sub]].mean(axis=1)
    face_colors = cmap(avg_h_per_face)
    face_colors[:, 3] = 0.55   # semi-transparent so landmarks show clearly

    bb = np.asarray(belly_button_3d) if belly_button_3d is not None else None
    pub = np.asarray(pubis_3d) if pubis_3d is not None else None
    fund = np.asarray(fundal_3d) if fundal_3d is not None else None

    # Distance annotation text
    dist_lines = []
    if pub is not None and fund is not None:
        eucl_cm = float(np.linalg.norm(fund - pub) * 100)
        dist_lines.append(f"Euclidean pubis→fundus: {eucl_cm:.1f} cm")
    if fundal_height_info:
        geo = fundal_height_info.get("fundal_height_geodesic_cm")
        euc = fundal_height_info.get("fundal_height_euclidean_cm")
        if geo is not None:
            dist_lines.append(f"Geodesic (heat method): {geo:.1f} cm")
        if euc is not None and geo is None:
            dist_lines.append(f"Euclidean (from JSON): {euc:.1f} cm")
        hip_proxy = fundal_height_info.get("fundal_height_cm")
        if hip_proxy is not None:
            meth = fundal_height_info.get("method", "?")
            dist_lines.append(f"Fundal height proxy ({meth}): {hip_proxy:.1f} cm")

    views = [("front", 10, -90), ("isometric", 25, -45), ("side", 10, 0)]
    fig = plt.figure(figsize=(18, 6))

    for i, (name, elev, azim) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        coll = Poly3DCollection(triangles, facecolors=face_colors,
                                  edgecolors="none", linewidths=0)
        ax.add_collection3d(coll)
        ax.set_xlim(V[:, 0].min(), V[:, 0].max())
        ax.set_ylim(V[:, 1].min(), V[:, 1].max())
        ax.set_zlim(V[:, 2].min(), V[:, 2].max())

        # ── Belly button ──
        if bb is not None:
            ax.scatter([bb[0]], [bb[1]], [bb[2]], c="red", s=300,
                        edgecolors="white", linewidth=2, marker="o",
                        label="Belly button", zorder=10)

        # ── Pubic symphysis ──
        if pub is not None:
            ax.scatter([pub[0]], [pub[1]], [pub[2]], c="blue", s=300,
                        edgecolors="white", linewidth=2, marker="D",
                        label="Pubic symphysis", zorder=10)

        # ── Fundal point ──
        if fund is not None:
            ax.scatter([fund[0]], [fund[1]], [fund[2]], c="limegreen", s=300,
                        edgecolors="white", linewidth=2, marker="^",
                        label="Fundal point", zorder=10)

        # ── Line from pubis to fundus ──
        if pub is not None and fund is not None:
            ax.plot([pub[0], fund[0]], [pub[1], fund[1]], [pub[2], fund[2]],
                     color="gold", linewidth=2.5, linestyle="-",
                     label="pubis → fundus", zorder=9)

        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(name, fontsize=10)
        if i == 1:
            ax.legend(loc="upper left", fontsize=8)

    # Annotate distance measurements under the figure
    dist_text = "  |  ".join(dist_lines) if dist_lines else "No distance data available"
    fig.suptitle(
        "Clinical landmarks: belly button (red) · pubic symphysis (blue) · fundal point (green)\n"
        + dist_text,
        fontsize=11, y=1.03,
    )
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}.jpg")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Pubis + fundal overlay saved: {out}")
    return out


# ─── NEW: Fundal height comparison bar chart ───────────────────────

def viz_fundal_height_comparison(belly_results_path, output_dir,
                                  prefix="fundal_height_comparison"):
    """Bar chart comparing all available fundal height estimates side-by-side.

    Sources pulled from belly_results.json:
      - fundal_height.fundal_height_cm        (hip-proxy Euclidean)
      - fundal_height_geodesic.fundal_height_geodesic_cm  (heat-method geodesic)
      - fundal_height_geodesic.fundal_height_euclidean_cm (straight-line from JSON)
      - fundal_height (fallback midline geometric) when fallback_used=True

    A shaded band at the typical 28–36 cm clinical range is drawn for context.
    When methods disagree by more than 5 cm a red warning annotation is shown.
    """
    if not os.path.exists(belly_results_path):
        return None
    os.makedirs(output_dir, exist_ok=True)

    with open(belly_results_path) as f:
        br = json.load(f)

    estimates = []  # list of (label, value_cm, color)

    fh = br.get("fundal_height") or {}
    if "fundal_height_cm" in fh and "error" not in fh:
        method = fh.get("method", "hip_proxy")
        is_fallback = fh.get("fallback_used", False)
        label = f"{'[fallback] ' if is_fallback else ''}Hip-proxy\nEuclidean\n({method})"
        estimates.append((label, float(fh["fundal_height_cm"]),
                          "#ff8844" if is_fallback else "#3377cc"))

    fhg = br.get("fundal_height_geodesic") or {}
    if "fundal_height_geodesic_cm" in fhg:
        estimates.append(("Geodesic\n(heat method)",
                           float(fhg["fundal_height_geodesic_cm"]), "#2eaa44"))
    if "fundal_height_euclidean_cm" in fhg:
        estimates.append(("Straight-line\n(pubis→fundus)",
                           float(fhg["fundal_height_euclidean_cm"]), "#aa44cc"))

    if not estimates:
        print("  No fundal height estimates found in belly_results.json")
        return None

    labels = [e[0] for e in estimates]
    values = [e[1] for e in estimates]
    colors = [e[2] for e in estimates]

    fig, ax = plt.subplots(figsize=(max(6, len(estimates) * 2.2), 6))

    bars = ax.bar(range(len(estimates)), values, color=colors,
                   edgecolor="white", linewidth=1.5, width=0.55)

    # Clinical reference band (typical fundal height 28-36 cm at term)
    ax.axhspan(28, 36, color="#2e8b3a", alpha=0.10, label="typical 28–36 cm (clinical)")
    ax.axhline(28, color="#2e8b3a", lw=1, ls="--", alpha=0.5)
    ax.axhline(36, color="#2e8b3a", lw=1, ls="--", alpha=0.5)

    # Value labels on bars
    for j, (bar, val) in enumerate(zip(bars, values)):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + max(values) * 0.02,
                f"{val:.1f} cm", ha="center", va="bottom",
                fontsize=11, weight="bold", color="#222")

    # Warning if spread > 5 cm
    if len(values) > 1 and (max(values) - min(values)) > 5.0:
        spread = max(values) - min(values)
        ax.text(0.5, 0.97,
                f"⚠ Methods disagree by {spread:.1f} cm — check scale calibration",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=10, color="#c8302e",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff0f0", ec="#c8302e"))

    ax.set_xticks(range(len(estimates)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Fundal height (cm)", fontsize=11)
    ax.set_ylim(0, max(values) * 1.25 + 5)
    ax.set_title("Fundal height — method comparison", fontsize=13, weight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}.jpg")
    plt.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    print(f"  Fundal height comparison saved: {out}")
    return out


# ─── NEW: Cranio-caudal axis visualization ─────────────────────────

def viz_craniocaudal_axis(reconstruction_pcd_path, craniocaudal_info,
                           pubis_3d, fundal_3d, belly_button_3d,
                           output_dir, prefix="craniocaudal_axis"):
    """Render the full point cloud with the CC axis drawn as an arrow from
    ankle midpoint to shoulder midpoint.

    Also projects the pubis, fundal point, and belly button onto the axis so
    you can verify their cranio-caudal ordering (bottom → top should be:
    pubis < belly button < fundal point).

    Three views: front, side, isometric.  A fourth panel shows a 1-D number
    line of the projected heights of the three landmarks along the CC axis,
    which is the clearest sanity check.
    """
    import open3d as o3d
    if not os.path.exists(reconstruction_pcd_path) or craniocaudal_info is None:
        return None
    os.makedirs(output_dir, exist_ok=True)

    pcd = o3d.io.read_point_cloud(reconstruction_pcd_path)
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors) if len(pcd.colors) else None
    if len(pts) == 0:
        return None

    cc_axis = np.asarray(craniocaudal_info["craniocaudal_axis"], dtype=float)
    cc_axis = cc_axis / (np.linalg.norm(cc_axis) + 1e-12)
    caudal_pt = np.asarray(craniocaudal_info["caudal_point_3d"])   # ankle midpoint
    cranial_pt = np.asarray(craniocaudal_info["cranial_point_3d"]) # shoulder midpoint

    # Extend arrow slightly beyond caudal/cranial endpoints for visibility
    arrow_len = np.linalg.norm(cranial_pt - caudal_pt)
    arrow_start = caudal_pt - cc_axis * arrow_len * 0.05
    arrow_end   = cranial_pt + cc_axis * arrow_len * 0.10

    landmarks = {}
    if pubis_3d is not None:
        landmarks["Pubic\nsymphysis"] = (np.asarray(pubis_3d), "blue",   "D", 200)
    if belly_button_3d is not None:
        landmarks["Belly\nbutton"]    = (np.asarray(belly_button_3d), "red",    "o", 200)
    if fundal_3d is not None:
        landmarks["Fundal\npoint"]    = (np.asarray(fundal_3d), "limegreen", "^", 200)

    views = [("front", 10, -90), ("side", 10, 0), ("iso", 25, -45)]
    fig = plt.figure(figsize=(20, 5.5))

    for i, (name, elev, azim) in enumerate(views, 1):
        ax = fig.add_subplot(1, 4, i, projection="3d")
        _render_pcd_matplotlib(pts, cols, ax=ax, title=f"{name} view",
                               view_elev=elev, view_azim=azim)

        # CC axis arrow
        ax.plot([arrow_start[0], arrow_end[0]],
                 [arrow_start[1], arrow_end[1]],
                 [arrow_start[2], arrow_end[2]],
                 color="gold", linewidth=3, alpha=0.9, label="CC axis")
        ax.scatter(*arrow_end, c="gold", s=120, marker="^", zorder=10)

        # Caudal / cranial endpoint labels
        ax.scatter(*caudal_pt, c="orange", s=100, marker="v",
                    label="ankles (caudal)", zorder=10)
        ax.scatter(*cranial_pt, c="yellow", s=100, marker="^",
                    label="shoulders (cranial)", zorder=10)

        # Clinical landmarks
        for lbl, (pos, col, mrk, sz) in landmarks.items():
            ax.scatter(*pos, c=col, s=sz, marker=mrk,
                        edgecolors="white", linewidth=1.5, zorder=11)
            # Project onto axis and draw a small perpendicular drop-line
            t = float((pos - caudal_pt) @ cc_axis)
            foot = caudal_pt + t * cc_axis
            ax.plot([pos[0], foot[0]], [pos[1], foot[1]], [pos[2], foot[2]],
                     color=col, lw=1.0, ls=":", alpha=0.7)

        if i == 1:
            ax.legend(loc="upper left", fontsize=7)

    # ── Panel 4: 1-D projection number line ──
    ax4 = fig.add_subplot(1, 4, 4)
    ax4.set_xlim(-0.05, 1.05)
    ax4.set_ylim(-0.5, len(landmarks) + 0.5)
    ax4.axis("off")
    ax4.set_title("CC-axis projection\n(caudal → cranial)", fontsize=10)

    # Normalise projections to [0, 1] between caudal and cranial
    cc_range = float(np.linalg.norm(cranial_pt - caudal_pt))
    if cc_range < 1e-6:
        cc_range = 1.0

    # Draw axis line
    ax4.annotate("", xy=(1.02, 0.45), xytext=(-0.02, 0.45),
                  xycoords="axes fraction", textcoords="axes fraction",
                  arrowprops=dict(arrowstyle="->", color="black", lw=2))
    ax4.text(-0.02, 0.38, "caudal\n(ankles)", ha="left", va="top",
              fontsize=9, transform=ax4.transAxes)
    ax4.text(1.02, 0.38, "cranial\n(shoulders)", ha="right", va="top",
              fontsize=9, transform=ax4.transAxes)

    for row_i, (lbl, (pos, col, mrk, _)) in enumerate(landmarks.items()):
        t = float((pos - caudal_pt) @ cc_axis) / cc_range
        t = np.clip(t, 0.0, 1.0)
        ax4.scatter([t], [0.45], c=col, s=250, marker=mrk,
                     edgecolors="black", linewidth=1.2, zorder=10,
                     transform=ax4.get_xaxis_transform())
        ax4.text(t, row_i * 0.18 + 0.60,
                  f"{lbl.replace(chr(10), ' ')}\n{t*cc_range*100:.1f} cm",
                  ha="center", va="bottom", fontsize=8.5,
                  color=col if col != "limegreen" else "green",
                  transform=ax4.get_xaxis_transform(),
                  bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.85))

    fig.suptitle(
        f"Cranio-caudal axis  —  frame {craniocaudal_info.get('frame_used', '?')}  |  "
        f"axis length ≈ {cc_range*100:.1f} cm",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}.jpg")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  CC-axis visualization saved: {out}")
    return out


# ─── NEW: Volume estimate comparison panel ─────────────────────────

def viz_volume_comparison(belly_results_path, output_dir,
                           prefix="volume_comparison"):
    """Bar chart of all five volume estimates from belly_results.json.

    Bars are color-coded by trust level of each method:
      - sphere fit: green/amber/red depending on inlier fraction
      - primary clipped hull: steelblue
      - ellipsoid: orchid
      - full point-cloud hull: coral
      - OBB: grey (rough upper bound)

    The sphere inlier fraction (within 1 cm) is annotated above its bar.
    """
    if not os.path.exists(belly_results_path):
        return None
    os.makedirs(output_dir, exist_ok=True)

    with open(belly_results_path) as f:
        br = json.load(f)

    vol = br.get("volume") or {}

    estimates = []  # (label, value_cm3, bar_color, note)

    primary = vol.get("bulge_volume_cm3")
    if primary is not None:
        estimates.append((
            "Clipped hull\n(primary)",
            float(primary), "steelblue", "",
        ))

    sphere = vol.get("sphere_volume_cm3")
    sphere_inlier = vol.get("sphere_inlier_fraction_within_1cm")
    sphere_r = vol.get("sphere_radius_cm")
    if sphere is not None:
        if sphere_inlier is not None:
            trust_color = ("#2e8b3a" if sphere_inlier > 0.70
                           else "#daa520" if sphere_inlier > 0.50
                           else "#c8302e")
            trust_label = ("TRUST" if sphere_inlier > 0.70
                           else "ok" if sphere_inlier > 0.50
                           else "low-trust")
            note = f"r={sphere_r:.1f}cm\n{sphere_inlier*100:.0f}% inliers\n({trust_label})"
        else:
            trust_color = "grey"
            note = f"r={sphere_r:.1f}cm" if sphere_r else ""
        estimates.append(("Sphere fit\n(LS)", float(sphere), trust_color, note))

    ellipsoid = vol.get("ellipsoid_volume_cm3")
    axes_cm = vol.get("ellipsoid_axes_cm")
    if ellipsoid is not None:
        ax_str = (f"{axes_cm[0]:.1f}×{axes_cm[1]:.1f}×{axes_cm[2]:.1f}cm"
                  if axes_cm else "")
        estimates.append(("Ellipsoid\n(PCA fit)", float(ellipsoid), "orchid", ax_str))

    hull_full = vol.get("point_cloud_hull_full_cm3")
    if hull_full is not None:
        estimates.append(("Full PC hull\n(no clip)", float(hull_full), "coral", ""))

    obb = vol.get("obb_volume_cm3")
    if obb is not None:
        estimates.append(("OBB\n(upper bound)", float(obb), "#aaaaaa", ""))

    if not estimates:
        print("  No volume estimates found in belly_results.json")
        return None

    labels = [e[0] for e in estimates]
    values = [e[1] for e in estimates]
    colors = [e[2] for e in estimates]
    notes  = [e[3] for e in estimates]

    fig, ax = plt.subplots(figsize=(max(8, len(estimates) * 2.0), 6))
    bars = ax.bar(range(len(estimates)), values, color=colors,
                   edgecolor="white", linewidth=1.5, width=0.6)

    # Value + note labels
    y_max = max(values) * 1.30 + 100
    for j, (bar, val, note) in enumerate(zip(bars, values, notes)):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + max(values) * 0.02,
                f"{val:.0f} cm³", ha="center", va="bottom",
                fontsize=10, weight="bold", color="#111")
        if note:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    val + max(values) * 0.10,
                    note, ha="center", va="bottom",
                    fontsize=8, color="#444",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                               ec=colors[j], alpha=0.85))

    # Litre conversion on right axis
    ax2 = ax.twinx()
    ax2.set_ylim(0, y_max / 1000)
    ax2.set_ylabel("Volume (litres)", fontsize=10)

    ax.set_xticks(range(len(estimates)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Volume (cm³)", fontsize=11)
    ax.set_ylim(0, y_max)
    ax.set_title("Volume estimates — method comparison\n"
                 "(for a balloon: sphere fit is the best estimate of true displacement volume)",
                 fontsize=12, weight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)

    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}.jpg")
    plt.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    print(f"  Volume comparison saved: {out}")
    return out


# ─── Stage: Belly button overlay on original images ────────────────

def _project_world_to_recon_pixel(point_3d, extrinsic, intrinsic):
    p_world = np.asarray(point_3d, dtype=float).reshape(3)
    R = np.asarray(extrinsic)[:3, :3]
    t = np.asarray(extrinsic)[:3, 3]
    p_cam = R @ p_world + t
    if p_cam[2] <= 1e-6:
        return None, None, p_cam[2]
    K = np.asarray(intrinsic)
    p_pix = K @ p_cam
    px = float(p_pix[0] / p_pix[2])
    py = float(p_pix[1] / p_pix[2])
    return px, py, float(p_cam[2])


def _recon_pixel_to_orig_pixel(canvas_xy, transform):
    cx, cy = canvas_xy
    if transform is None:
        return cx, cy
    scale = transform.get("scale", 1.0)
    if transform.get("mode") == "pad":
        ox = (cx - transform.get("pad_left", 0)) / scale
        oy = (cy - transform.get("pad_top", 0)) / scale
    else:
        ox = (cx + transform.get("crop_left", 0)) / scale
        oy = (cy + transform.get("crop_top", 0)) / scale
    return ox, oy


def viz_belly_button_overlays(amb3r_npz_path, recon_meta_path, image_dir,
                                belly_button_3d, output_dir,
                                prefix="belly_button_overlay"):
    """Project the 3D belly button back onto each original input image frame."""
    if not (os.path.exists(amb3r_npz_path)
            and os.path.exists(recon_meta_path)
            and image_dir and belly_button_3d is not None):
        return None
    os.makedirs(output_dir, exist_ok=True)
    per_frame_dir = os.path.join(output_dir, prefix)
    os.makedirs(per_frame_dir, exist_ok=True)

    npz = np.load(amb3r_npz_path, allow_pickle=True)
    if "extrinsic" not in npz or "intrinsic" not in npz:
        print("  (no extrinsic/intrinsic in NPZ — cannot project)")
        return None
    extrinsics = npz["extrinsic"]
    intrinsics = npz["intrinsic"]
    canvas_imgs = npz["images_per_frame"]

    with open(recon_meta_path) as f:
        recon_meta = json.load(f)
    transforms = {t["filename"]: t for t in recon_meta.get("preprocess_transforms", [])}
    image_files_in_order = recon_meta.get("image_files_in_order", [])
    if not image_files_in_order:
        image_files_in_order = [f"frame_{i:03d}.jpg" for i in range(len(extrinsics))]

    bb = np.asarray(belly_button_3d, dtype=float)
    saved_paths = []
    grid_thumbs = []

    for frame_idx, fname in enumerate(image_files_in_order):
        if frame_idx >= len(extrinsics):
            break
        canvas_xy_d = _project_world_to_recon_pixel(
            bb, extrinsics[frame_idx], intrinsics[frame_idx])
        canvas_px, canvas_py, depth = canvas_xy_d
        canvas_h, canvas_w = canvas_imgs.shape[1], canvas_imgs.shape[2]
        in_canvas = (canvas_px is not None
                     and 0 <= canvas_px < canvas_w
                     and 0 <= canvas_py < canvas_h
                     and depth > 0)

        orig_path = os.path.join(image_dir, fname)
        if orig_path and os.path.exists(orig_path):
            img = cv2.imread(orig_path)
            if img is None:
                continue
            transform = transforms.get(fname)
            orig_px, orig_py = _recon_pixel_to_orig_pixel(
                (canvas_px, canvas_py) if canvas_px is not None else (0, 0),
                transform,
            ) if canvas_px is not None else (None, None)
            display_img = img
            display_px, display_py = orig_px, orig_py
            in_image = (orig_px is not None
                        and 0 <= orig_px < img.shape[1]
                        and 0 <= orig_py < img.shape[0]
                        and depth > 0)
        else:
            canvas_uint8 = (canvas_imgs[frame_idx] * 255).clip(0, 255).astype(np.uint8)
            display_img = cv2.cvtColor(canvas_uint8, cv2.COLOR_RGB2BGR)
            display_px, display_py = canvas_px, canvas_py
            in_image = in_canvas

        h_img, w_img = display_img.shape[:2]

        if in_image:
            cx_int, cy_int = int(round(display_px)), int(round(display_py))
            r = max(20, int(0.02 * min(w_img, h_img)))
            cv2.circle(display_img, (cx_int, cy_int), r + 8, (0, 0, 0), 6)
            cv2.circle(display_img, (cx_int, cy_int), r, (0, 0, 255), -1)
            cv2.circle(display_img, (cx_int, cy_int), max(3, r // 5),
                        (255, 255, 255), -1)
            cv2.line(display_img, (0, cy_int), (w_img, cy_int),
                      (0, 0, 255), 2, cv2.LINE_AA)
            cv2.line(display_img, (cx_int, 0), (cx_int, h_img),
                      (0, 0, 255), 2, cv2.LINE_AA)
            label = (f"BELLY BUTTON  pixel=({cx_int},{cy_int})  "
                     f"depth={depth*100:.1f}cm  3D={(bb*100).round(1).tolist()}cm")
            color_box, color_text = (0, 0, 0), (255, 255, 255)
        else:
            label = (f"NOT VISIBLE in this frame  "
                     f"(canvas px={canvas_px}, depth={depth:.3f}m)")
            color_box, color_text = (0, 0, 80), (255, 255, 255)

        bar_h = max(60, h_img // 30)
        cv2.rectangle(display_img, (0, 0), (w_img, bar_h), color_box, -1)
        font_scale = max(0.7, w_img / 2400)
        cv2.putText(display_img, f"{fname}   {label}", (12, int(bar_h * 0.7)),
                     cv2.FONT_HERSHEY_SIMPLEX, font_scale, color_text, 2)

        out_path = os.path.join(per_frame_dir, f"{os.path.splitext(fname)[0]}_overlay.jpg")
        cv2.imwrite(out_path, display_img)
        saved_paths.append(out_path)

        thumb_w = 480
        thumb_h = int(h_img * thumb_w / w_img)
        thumb = cv2.resize(display_img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        grid_thumbs.append((fname, thumb, in_image))

    if grid_thumbs:
        n = len(grid_thumbs)
        cols = min(5, n)
        rows = (n + cols - 1) // cols
        thumb_h = grid_thumbs[0][1].shape[0]
        thumb_w = grid_thumbs[0][1].shape[1]
        canvas = np.full((rows * thumb_h, cols * thumb_w, 3), 30, dtype=np.uint8)
        for i, (fname, thumb, in_image) in enumerate(grid_thumbs):
            r, c = i // cols, i % cols
            canvas[r * thumb_h:(r + 1) * thumb_h,
                   c * thumb_w:(c + 1) * thumb_w] = thumb
            if not in_image:
                cv2.rectangle(canvas, (c * thumb_w + 2, r * thumb_h + 2),
                                ((c + 1) * thumb_w - 2, (r + 1) * thumb_h - 2),
                                (0, 0, 200), 4)
        grid_path = os.path.join(output_dir, f"{prefix}_grid.jpg")
        cv2.imwrite(grid_path, canvas)
        saved_paths.append(grid_path)

    return saved_paths


# ─── Stage: Belly + feet + distances scene ─────────────────────────

def viz_belly_scene(reconstruction_pcd_path, belly_button_3d, feet_info,
                    distances, output_dir, prefix="belly_scene"):
    """Render the full scene: full point cloud + belly button + ankles +
    distance lines from belly button to feet/ground."""
    import open3d as o3d
    if not os.path.exists(reconstruction_pcd_path):
        return None
    os.makedirs(output_dir, exist_ok=True)

    pcd = o3d.io.read_point_cloud(reconstruction_pcd_path)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if len(pcd.colors) else None
    if len(points) == 0:
        return None

    bb = np.asarray(belly_button_3d) if belly_button_3d is not None else None
    extra_lines = []
    highlights = []
    if bb is not None:
        highlights.append(bb)
    if feet_info:
        l = np.asarray(feet_info.get("left_ankle_3d", []))
        r = np.asarray(feet_info.get("right_ankle_3d", []))
        mid = np.asarray(feet_info.get("midfoot_3d", []))
        if len(l) == 3:
            highlights.append(l)
        if len(r) == 3:
            highlights.append(r)
        if bb is not None and len(mid) == 3:
            extra_lines.append((bb, mid, "yellow"))

    highlights = np.array(highlights) if highlights else None

    fig = plt.figure(figsize=(15, 5))
    views = [("front", 10, -90), ("side", 10, 0), ("isometric", 25, -45)]
    for i, (name, elev, azim) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        _render_pcd_matplotlib(
            points, colors, ax=ax,
            title=name, highlight_pts=highlights,
            highlight_color="red",
            extra_lines=extra_lines,
            view_elev=elev, view_azim=azim,
        )

    title = "Belly scene"
    if distances:
        d_feet = distances.get("distance_belly_to_midfeet_cm")
        if d_feet is not None:
            title += f" — to midfoot: {d_feet:.1f} cm"

    fig.suptitle(title, fontsize=11, y=1.02)
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}.jpg")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


# ─── Stage: belly point-cloud confidence histogram + spatial extent ──

def viz_belly_pointcloud_stats(belly_pcd_path, output_dir, prefix="belly_pc"):
    """Plot histograms of X/Y/Z extent and a 2D top-down outline of the belly cloud."""
    import open3d as o3d
    if not os.path.exists(belly_pcd_path):
        return None
    os.makedirs(output_dir, exist_ok=True)
    pcd = o3d.io.read_point_cloud(belly_pcd_path)
    points = np.asarray(pcd.points)
    if len(points) == 0:
        return None

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for i, (label, idx) in enumerate(zip(["X (cm)", "Y (cm)", "Z (cm)"], [0, 1, 2])):
        axes[i].hist(points[:, idx] * 100, bins=50, color="steelblue", edgecolor="black")
        axes[i].set_title(f"{label} distribution")
        axes[i].set_xlabel(label); axes[i].set_ylabel("# points")
    axes[3].scatter(points[:, 0] * 100, points[:, 2] * 100, s=0.5, c="darkgreen", alpha=0.4)
    axes[3].set_title("Top-down (X vs Z, in cm)")
    axes[3].set_xlabel("X (cm)"); axes[3].set_ylabel("Z (cm)")
    axes[3].set_aspect("equal")

    fig.suptitle(f"{prefix} | {len(points)} points  | "
                 f"span X={(points[:,0].max()-points[:,0].min())*100:.1f}cm, "
                 f"Y={(points[:,1].max()-points[:,1].min())*100:.1f}cm, "
                 f"Z={(points[:,2].max()-points[:,2].min())*100:.1f}cm",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    out = os.path.join(output_dir, f"{prefix}_stats.jpg")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


# ─── AMB3R debug ──────────────────────────────────────────────────
def debug_amb3r_pointmap(amb3r_npz_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(amb3r_npz_path, allow_pickle=True)
    pts, conf, imgs = data["points_per_frame"], data["conf_per_frame"], data["images_per_frame"]
    T = pts.shape[0]
    for t in range(T):
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.suptitle(f"Frame {t} — AMB3R Debug", fontsize=14)
        axes[0].imshow(np.clip(imgs[t], 0, 1)); axes[0].set_title("Input"); axes[0].axis("off")
        depth = np.linalg.norm(pts[t], axis=-1)
        valid = depth > 0.01
        dv = np.zeros_like(depth)
        if valid.any():
            dv[valid] = depth[valid]
            lo, hi = np.percentile(dv[valid], [2, 98])
            dv = np.clip((dv-lo)/(hi-lo+1e-8), 0, 1)
        axes[1].imshow(dv, cmap="viridis"); axes[1].set_title("Depth"); axes[1].axis("off")
        cf = conf[t][...,0] if conf[t].ndim==3 else conf[t]
        axes[2].imshow(cf, cmap="hot"); axes[2].set_title(f"Conf (mean={cf.mean():.2f})"); axes[2].axis("off")
        fp = pts[t].reshape(-1,3)
        fv = np.linalg.norm(fp,axis=-1)>0.01
        if fv.sum()>0:
            s = fp[fv]; s = s[np.random.choice(len(s),min(10000,len(s)),replace=False)] if len(s)>10000 else s
            axes[3].scatter(s[:,0],s[:,2],s=0.1,c=s[:,1],cmap="viridis")
            axes[3].set_title("Top-down XZ"); axes[3].set_aspect("equal")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"debug_amb3r_frame_{t:02d}.png"), dpi=120, bbox_inches="tight")
        plt.close()


# ─── Top-level: belly pipeline visualizations ──────────────────────

def run_belly_debug(output_dir, image_dir=None):
    """Generate all debug visualizations for the belly pipeline.

    Steps:
      [1]  Scale calibration overlay
      [2]  SAM3 belly segmentation overlay
      [3]  Reconstruction point cloud — multi-view
      [4]  Belly point cloud — stats + multi-view
      [5]  Belly mesh + back plane + protrusion direction
      [6a] Belly button — 3D mesh views
      [6b] Belly button — top-down height field + topographic contours
      [6c] Belly button — orthogonal cross-section profiles (+ clinical landmarks)
      [6d] Belly button — gradient-flow convergence arrows
      [6e] Belly button — overlay on every original input image
      [7]  Full belly scene (point cloud + belly button + feet)
      [NEW-A] Back plane fit quality
      [NEW-B] Pubic symphysis + fundal point 3-D overlay
      [NEW-C] Fundal height method comparison bar chart
      [NEW-D] Cranio-caudal axis visualization
      [NEW-E] Volume estimate comparison bar chart
    """
    debug_dir = os.path.join(output_dir, "debug")
    os.makedirs(debug_dir, exist_ok=True)

    print("\n" + "="*60 + "\nGENERATING BELLY DEBUG VISUALIZATIONS\n" + "="*60)

    # [1] Scale calibration
    if image_dir:
        cal_path = os.path.join(image_dir, "scale_calibration.json")
        if os.path.exists(cal_path):
            print("\n[1] Scale calibration overlay:")
            saved = viz_scale_calibration(image_dir, cal_path,
                                           os.path.join(debug_dir, "scale"))
            if saved:
                print(f"  Saved {len(saved)} scale-overlay images")

    # [2] SAM3 belly segmentation
    seg_dir = os.path.join(output_dir, "segmentation")
    if os.path.isdir(seg_dir):
        print("\n[2] SAM3 belly segmentation overlay:")
        saved = viz_segmentation_overlay(image_dir, seg_dir,
                                         os.path.join(debug_dir, "segmentation"),
                                         mask_color=(255, 0, 200))
        if saved:
            print(f"  Saved {len(saved)} segmentation overlays")

    # [3] Reconstruction point cloud — multi-view
    recon_ply = os.path.join(output_dir, "reconstruction", "point_cloud.ply")
    if os.path.exists(recon_ply):
        print("\n[3] Reconstruction point cloud — multi-view:")
        viz_pointcloud_views(recon_ply, os.path.join(debug_dir, "reconstruction"),
                             prefix="full_pc", title_prefix="Full scene — ")

    # [4] Belly point cloud — stats + multi-view
    belly_pc = os.path.join(output_dir, "belly", "belly_pointcloud.ply")
    if os.path.exists(belly_pc):
        print("\n[4] Belly point cloud — stats + views:")
        viz_belly_pointcloud_stats(belly_pc, os.path.join(debug_dir, "belly"),
                                    prefix="belly_pointcloud")
        viz_pointcloud_views(belly_pc, os.path.join(debug_dir, "belly"),
                             prefix="belly_pc", title_prefix="Belly only — ")

    # Load belly_results.json for all remaining steps
    belly_results_path = os.path.join(output_dir, "belly", "belly_results.json")
    belly_mesh_path = os.path.join(output_dir, "belly", "belly_mesh.ply")
    br = {}
    if os.path.exists(belly_results_path):
        with open(belly_results_path) as f:
            br = json.load(f)

    plane_point    = br.get("plane_point")
    protrusion_dir = br.get("protrusion_direction")
    bb             = (br.get("belly_button") or {}).get("position_3d")
    pubis_3d       = (br.get("pubis") or {}).get("pubis_3d")
    fundal_3d      = (br.get("fundal_point") or {}).get("fundal_point_3d")
    cc_info        = br.get("craniocaudal_axis")
    fh_geo         = br.get("fundal_height_geodesic")
    fh_proxy       = br.get("fundal_height")

    if plane_point and protrusion_dir:
        # [5] Belly mesh + back plane
        if os.path.exists(belly_mesh_path):
            print("\n[5] Belly mesh + back plane + protrusion direction:")
            viz_belly_mesh_with_plane(belly_mesh_path, plane_point, protrusion_dir,
                                      os.path.join(debug_dir, "belly"))

        # [NEW-A] Back plane fit quality
        if os.path.exists(belly_pc):
            print("\n[NEW-A] Back plane fit quality:")
            try:
                viz_back_plane_fit_quality(belly_pc, plane_point, protrusion_dir,
                                            os.path.join(debug_dir, "belly"))
            except Exception as e:
                print(f"     (back plane quality viz failed: {e})")

    if bb and plane_point and protrusion_dir and os.path.exists(belly_mesh_path):
        bb_info = br.get("belly_button") or {}

        # [6a] 3D mesh views
        print("\n[6a] Belly button — 3D mesh views:")
        viz_belly_button(belly_mesh_path, bb, plane_point, protrusion_dir,
                         os.path.join(debug_dir, "belly"),
                         belly_button_info=bb_info)

        # [6b] Height field + topographic contours
        print("\n[6b] Belly button — top-down height field:")
        try:
            viz_belly_button_height_field(belly_mesh_path, bb, plane_point,
                                           protrusion_dir,
                                           os.path.join(debug_dir, "belly"))
        except Exception as e:
            print(f"     (height field viz failed: {e})")

        # [6c] Cross-section — now with pubis + fundal if available
        print("\n[6c] Belly button — cross-section profiles + clinical landmarks:")
        try:
            viz_belly_button_cross_section(
                belly_mesh_path, bb, plane_point, protrusion_dir,
                os.path.join(debug_dir, "belly"),
                pubis_3d=pubis_3d,
                fundal_3d=fundal_3d,
            )
        except Exception as e:
            print(f"     (cross-section viz failed: {e})")

        # [6d] Gradient-flow convergence
        print("\n[6d] Belly button — gradient-flow convergence:")
        try:
            viz_belly_button_gradient_flow(belly_mesh_path, bb, plane_point,
                                            protrusion_dir,
                                            os.path.join(debug_dir, "belly"))
        except Exception as e:
            print(f"     (gradient flow viz failed: {e})")

        # [6e] Overlay on original images
        print("\n[6e] Belly button — overlay on original input images:")
        try:
            npz_path   = os.path.join(output_dir, "reconstruction", "point_cloud.npz")
            rmeta_path = os.path.join(output_dir, "reconstruction", "reconstruction_meta.json")
            viz_belly_button_overlays(npz_path, rmeta_path, image_dir, bb,
                                       os.path.join(debug_dir, "belly"))
        except Exception as e:
            print(f"     (overlay viz failed: {e})")

    # [7] Full belly scene
    print("\n[7] Full belly scene (point cloud + belly button + feet):")
    feet_info = br.get("distances") or {}
    feet_for_scene = {
        "left_ankle_3d":  feet_info.get("left_ankle_3d"),
        "right_ankle_3d": feet_info.get("right_ankle_3d"),
        "midfoot_3d":     feet_info.get("midfoot_3d"),
    } if feet_info else None
    if os.path.exists(recon_ply):
        viz_belly_scene(recon_ply, bb, feet_for_scene, feet_info,
                        os.path.join(debug_dir, "belly"), prefix="belly_scene")

    # ── NEW VISUALIZATIONS ──────────────────────────────────────────

    # [NEW-B] Pubic symphysis + fundal point 3-D overlay
    if os.path.exists(belly_mesh_path) and (pubis_3d or fundal_3d):
        print("\n[NEW-B] Pubic symphysis + fundal point 3-D overlay:")
        try:
            fh_info = fh_geo or fh_proxy or {}
            viz_pubis_fundal_overlay(
                belly_mesh_path, bb, pubis_3d, fundal_3d,
                plane_point, protrusion_dir,
                os.path.join(debug_dir, "belly"),
                fundal_height_info=fh_info,
            )
        except Exception as e:
            print(f"     (pubis/fundal overlay failed: {e})")
    else:
        print("\n[NEW-B] Skipping pubis/fundal overlay — pubis or fundal data not available")

    # [NEW-C] Fundal height comparison
    if os.path.exists(belly_results_path):
        print("\n[NEW-C] Fundal height method comparison:")
        try:
            viz_fundal_height_comparison(belly_results_path,
                                          os.path.join(debug_dir, "belly"))
        except Exception as e:
            print(f"     (fundal height comparison failed: {e})")

    # [NEW-D] Cranio-caudal axis
    if cc_info is not None and os.path.exists(recon_ply):
        print("\n[NEW-D] Cranio-caudal axis visualization:")
        try:
            viz_craniocaudal_axis(
                recon_ply, cc_info,
                pubis_3d=pubis_3d,
                fundal_3d=fundal_3d,
                belly_button_3d=bb,
                output_dir=os.path.join(debug_dir, "belly"),
            )
        except Exception as e:
            print(f"     (CC-axis viz failed: {e})")
    else:
        print("\n[NEW-D] Skipping CC-axis viz — craniocaudal_axis not in belly_results.json")

    # [NEW-E] Volume comparison
    if os.path.exists(belly_results_path):
        print("\n[NEW-E] Volume estimate comparison:")
        try:
            viz_volume_comparison(belly_results_path,
                                   os.path.join(debug_dir, "belly"))
        except Exception as e:
            print(f"     (volume comparison failed: {e})")

    print(f"\nAll belly debug outputs: {debug_dir}")
    return debug_dir


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--image_dir", default=None,
                        help="Original input image dir (for overlay visualizations)")
    args = parser.parse_args()
    run_belly_debug(args.output_dir, image_dir=args.image_dir)
