"""Debug script to visualize OpenPose keypoints for a specific frame."""
import sys
from pathlib import Path

# Add workspace root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
from evaluation.image_to_mesh.config import BEVRefineConfig
from evaluation.image_to_mesh.pipeline.utils import load_openpose_people_from_json
import cv2
import numpy as np
import torch

# OpenPose BODY_25 keypoint names
BODY25_NAMES = [
    "Nose", "Neck",
    "RShoulder", "RElbow", "RWrist",
    "LShoulder", "LElbow", "LWrist",
    "MidHip",
    "RHip", "RKnee", "RAnkle", "RSmallToe", "RBigToe", "RHeel",
    "LHip", "LKnee", "LAnkle", "LSmallToe", "LBigToe", "LHeel",
    "Neck", "Head", "LeftEye", "RightEye", "LeftEar", "RightEar"
]

def visualize_openpose_keypoints(pair: str, category: str, cam_id: int, frame_id: str):
    """Load and visualize OpenPose keypoints for a given frame."""
    cfg = BEVRefineConfig()
    
    # Find OpenPose JSON
    json_path = cfg.openpose_json_path(pair, category, frame_id, cam_id)
    
    if json_path is None:
        print(f"OpenPose JSON path not found for {pair}/{category} cam{cam_id} frame {frame_id}")
        # Try to find candidates
        candidates = cfg.openpose_json_candidates(pair, category, frame_id, cam_id)
        print(f"Candidates: {candidates}")
        return
    
    print(f"\n{'='*80}")
    print(f"OpenPose Keypoints Debug - {pair}/{category} cam{cam_id} frame {frame_id}")
    print(f"{'='*80}")
    print(f"JSON Path: {json_path}")
    
    json_file = Path(json_path)
    if not json_file.exists():
        print(f"ERROR: File does not exist: {json_path}")
        return
    
    # Load raw JSON
    with json_file.open("r") as f:
        data = json.load(f)
    
    print(f"\nRaw JSON keys: {data.keys()}")
    
    people = data.get("people", [])
    print(f"\nNumber of people detected: {len(people)}")
    
    for person_idx, person in enumerate(people):
        print(f"\n--- Person {person_idx} ---")
        
        pose_keypoints = person.get("pose_keypoints_2d", [])
        if not pose_keypoints:
            print("  No pose_keypoints_2d")
            continue
        
        print(f"  Total keypoint values (x,y,conf): {len(pose_keypoints)}")
        
        # Parse keypoints
        keypoints = np.array(pose_keypoints).reshape(-1, 3)
        print(f"  Keypoints shape: {keypoints.shape}")
        
        # Show detections with confidence > 0.1
        print(f"\n  Detected keypoints (conf > 0.1):")
        for kp_idx, (x, y, conf) in enumerate(keypoints):
            if conf > 0.1:
                name = BODY25_NAMES[kp_idx] if kp_idx < len(BODY25_NAMES) else f"kp_{kp_idx}"
                print(f"    {kp_idx:2d} {name:20s}: ({x:7.1f}, {y:7.1f}) conf={conf:.3f}")
        
        # Statistics
        confs = keypoints[:, 2]
        print(f"\n  Confidence statistics:")
        print(f"    Mean: {confs.mean():.3f}")
        print(f"    Min:  {confs.min():.3f}")
        print(f"    Max:  {confs.max():.3f}")
        print(f"    >0.1: {(confs > 0.1).sum()}/{len(confs)}")
        print(f"    >0.2: {(confs > 0.2).sum()}/{len(confs)}")
        print(f"    >0.5: {(confs > 0.5).sum()}/{len(confs)}")
    
    # Also load with the function used in refinement
    print(f"\n{'='*80}")
    print("Loaded by refinement pipeline:")
    print(f"{'='*80}")
    openpose_people = load_openpose_people_from_json(json_path)
    print(f"Number of people: {len(openpose_people)}")
    for person_idx, person in enumerate(openpose_people):
        xy = person["xy"]  # (25, 2)
        conf = person["conf"]  # (25,)
        print(f"\nPerson {person_idx}:")
        print(f"  xy shape: {xy.shape}, conf shape: {conf.shape}")
        print(f"  Keypoints with conf > 0.1:")
        for kp_idx in range(len(xy)):
            if conf[kp_idx] > 0.1:
                x, y = xy[kp_idx]
                c = conf[kp_idx]
                name = BODY25_NAMES[kp_idx] if kp_idx < len(BODY25_NAMES) else f"kp_{kp_idx}"
                print(f"    {kp_idx:2d} {name:20s}: ({x:7.1f}, {y:7.1f}) conf={c:.3f}")

    # Try to visualize
    image_path = cfg.image_path(pair, category, frame_id, cam_id)
    image_file = Path(image_path)
    if image_file.exists():
        print(f"\n{'='*80}")
        print(f"Image path: {image_path}")
        img = cv2.imread(image_path)
        h, w = img.shape[:2]
        print(f"Image shape: {h}x{w}")
        
        # Color map for different people (BGR format for OpenCV)
        person_colors_base = [
            (255, 0, 0),      # Person 0: Blue
            (0, 0, 255),      # Person 1: Red
        ]
        
        # Draw keypoints on image
        for person_idx, person in enumerate(openpose_people):
            xy = person["xy"].numpy()
            conf = person["conf"].numpy()
            
            # Get base color for this person
            base_color = person_colors_base[person_idx % len(person_colors_base)]
            
            for kp_idx, (x, y) in enumerate(xy):
                c = conf[kp_idx]
                if c > 0.1:
                    # Scale color intensity by confidence
                    color = tuple(int(ch * c) for ch in base_color)
                    cv2.circle(img, (int(x), int(y)), 4, color, -1)
                    cv2.putText(img, f"P{person_idx}_{kp_idx}", (int(x)+5, int(y)-5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        
        # Save visualization
        out_path = Path(image_path).parent / f"{Path(image_path).stem}_keypoints_viz.jpg"
        cv2.imwrite(str(out_path), img)
        print(f"Saved visualization to: {out_path}")
        print(f"\nColor legend:")
        print(f"  Person 0 (Blue):  ■ BLUE")
        print(f"  Person 1 (Red):   ■ RED")
        print(f"  Confidence affects color intensity (darker = lower confidence)")
    else:
        print(f"Image not found: {image_path}")

if __name__ == "__main__":
    # Debug the specific frame
    pair = "pair37"
    category = "pose37"
    cam_id = 64
    frame_id = "000081"
    
    visualize_openpose_keypoints(pair, category, cam_id, frame_id)
