from PIL import Image
import base64


import base64
# Convert the image to base64 format
with open("test_img_for_api.png", "rb") as f:
    encoded_image = base64.b64encode(f.read())

# Save the encoded image to a file
with open("test_base64_for_api.txt", "w") as f:
    f.write(encoded_image.decode("utf-8"))