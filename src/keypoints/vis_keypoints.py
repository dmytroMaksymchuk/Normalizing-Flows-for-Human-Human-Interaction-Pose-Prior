import cv2
import numpy as np
import os

path = "../images/"
if __name__ == '__main__':
    image_path = path + 'two_people_dance.jpg'

    # Check if file exists
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        print(f"Current directory: {os.getcwd()}")
        print(f"Files in current directory: {os.listdir('..')}")
        exit(1)

    image = cv2.imread(image_path)

    if image is None:
        print(f"Error: Could not read image from {image_path}")
        exit(1)

    print(f"Image shape: {image.shape}")

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose()

    results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    if results.pose_landmarks:
        # Access landmarks through .landmark
        kpts = np.array([[lm.x * image.shape[1], lm.y * image.shape[0], lm.visibility]
                         for lm in results.pose_landmarks.landmark])

        # Draw keypoints and skeleton on the image
        h, w, c = image.shape

        # Draw circles for each keypoint
        for i, (x, y, visibility) in enumerate(kpts):
            if visibility > 0.5:  # Only draw if confidence is high
                cv2.circle(image, (int(x), int(y)), 5, (0, 255, 0), -1)
                cv2.putText(image, str(i), (int(x) + 5, int(y) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

        # Draw skeleton connections
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 7),  # Head
            (0, 4), (4, 5), (5, 6), (6, 8),  # Head other side
            (9, 10),  # Shoulders
            (11, 12),  # Shoulders to body
            (11, 13), (13, 15),  # Left arm
            (12, 14), (14, 16),  # Right arm
            (11, 23),  # Left shoulder to hip
            (12, 24),  # Right shoulder to hip
            (23, 24),  # Hips
            (23, 25), (25, 27), (27, 29), (29, 31), (31, 32),  # Left leg
            (24, 26), (26, 28), (28, 30), (30, 32), (32, 28),  # Right leg
        ]

        for start, end in connections:
            if start < len(kpts) and end < len(kpts):
                x1, y1, vis1 = kpts[start]
                x2, y2, vis2 = kpts[end]
                if vis1 > 0.5 and vis2 > 0.5:  # Draw if both joints are confident
                    cv2.line(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)

        # Save the annotated image
        cv2.imwrite(image_path + '_keypoints.jpg', image)
        print("Saved keypoints visualization to" + image_path + '_keypoints.jpg')

        # Display the image
        cv2.imshow('Pose Keypoints', image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("No pose detected in image!")
