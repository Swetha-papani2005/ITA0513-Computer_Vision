
import cv2
img = cv2.imread("C:/Users/DELL/Downloads/CV/image.jpg")
if img is None:
    print("Image not found")
else:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    cv2.imshow("Original Image", gray)
    cv2.imshow("Equalized Image", equalized)
    cv2.imwrite("equalized_image.jpg", equalized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
