
import cv2

img = cv2.imread(r"C:\Users\DELL\Downloads\CV\image.jpg")
if img is None:
    print("Image not found")
else:
    cv2.imshow("Original Image", img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    cv2.imshow("Image Outline", edges)
    cv2.imwrite("outline.jpg", edges)
    print("Original Image Shape:", img.shape)
    print("Outline Image Shape:", edges.shape)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
