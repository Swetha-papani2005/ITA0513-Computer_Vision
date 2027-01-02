import cv2
img = cv2.imread("C:/Users/DELL/Downloads/CV/image.jpg")
if img is None:
    print("Image not found")
else:
    rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    cv2.imshow("Original Image", img)
    cv2.imshow("90 Degree Clockwise Rotated Image", rotated)
    cv2.imwrite("rotated_image.jpg", rotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
