import cv2
import matplotlib.pyplot as plt
def analyze_histogram(img):
    colors = ('b', 'g', 'r')
    for i, color in enumerate(colors):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        plt.plot(hist, color=color)
    plt.title("Color Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Number of Pixels")
    plt.xlim([0, 256])
    plt.show()
img = cv2.imread("C:/Users/DELL/Downloads/CV/image.jpg")
if img is None:
    print("Image not found")
else:
    cv2.imshow("Original Image", img)
    analyze_histogram(img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
