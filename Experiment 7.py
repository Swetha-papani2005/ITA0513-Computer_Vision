import cv2
video = cv2.VideoCapture(r"C:/Users/DELL/Downloads/CV/LAB/vedio.mp4")
if not video.isOpened():
    print("Video not found")
else:
    fps = video.get(cv2.CAP_PROP_FPS)
    while True:
        ret, frame = video.read()
        if not ret:
            break
        cv2.imshow("Original Video", frame)
        cv2.waitKey(int(1000 / fps))
    video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    while True:
        ret, frame = video.read()
        if not ret:
            break
        cv2.imshow("Slow Motion", frame)
        cv2.waitKey(int(2000 / fps))
    video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    while True:
        ret, frame = video.read()
        if not ret:
            break
        cv2.imshow("Fast Motion", frame)
        cv2.waitKey(int(500 / fps))
    video.release()
    cv2.destroyAllWindows()
