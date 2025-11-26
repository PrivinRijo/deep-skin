import cv2
import matplotlib.pyplot as plt

class Resize:
    def resize_image(self,img):
        image = cv2.imread(img)

        # Resize the image to 512x512
        resized_image = cv2.resize(image, (1200, 1200))

        # Convert from BGR to RGB for displaying using Matplotlib
        resized_image_rgb = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
        return resized_image_rgb
#
# # Plot the resized image
# plt.imshow(resized_image_rgb)
# plt.title("Resized Image (512x512)")
# plt.axis('off')
# plt.show()
