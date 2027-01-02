
import cv2
img = cv2.imread(r"C:\Users\DELL\Downloads\CV\image.jpg")
if img is None:
    print("Image not found")
else:
    cv2.imshow("Original Image", img)
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    cv2.imshow("Blurred Image", blur)
    cv2.imwrite("blur_image.jpg", blur)
    print("Original Image Shape:", img.shape)
    print("Blurred Image Shape:", blur.shape)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
