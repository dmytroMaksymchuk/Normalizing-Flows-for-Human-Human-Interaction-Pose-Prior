import mediapipe as mp
import cv2
import numpy as np

path = "../image_data/dima/"

if __name__ == '__main__':
    image = cv2.imread(path + 'img.jpg')
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose()

    results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    if results.pose_landmarks:
        # Access landmarks through .landmark
        kpts = np.array([[lm.x * image.shape[1], lm.y * image.shape[0], lm.visibility]
                         for lm in results.pose_landmarks.landmark])
        np.savez(path + 'kpts.npz', **{'0': kpts})
        print(f"Saved {len(kpts)} keypoints to kpts.npz")
    else:
        print("No pose detected in image!")