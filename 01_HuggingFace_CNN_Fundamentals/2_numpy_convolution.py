import numpy as np

def convolution(image, kernel, stride=1, padding=0):

    image = np.pad(
        image,
        ((padding, padding), (padding, padding)),
        mode='constant'
    )

    image_height, image_width = image.shape
    kernel_height, kernel_width = kernel.shape

    output_height = ((image_height - kernel_height) // stride) + 1
    output_width = ((image_width - kernel_width) // stride) + 1

    output = np.zeros((output_height, output_width))

    for i in range(0, output_height):
        for j in range(0, output_width):

            region = image[
                i * stride:i * stride + kernel_height,
                j * stride:j * stride + kernel_width
            ]

            output[i, j] = np.sum(region * kernel)

    return output

image = np.array([
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
    [21, 22, 23, 24, 25]
])

kernel_3x3 = np.ones((3, 3))
kernel_2x2 = np.ones((2, 2))

print("Original Image:")
print(image)

print("\n3x3 Kernel, Stride=1, Padding=0:")
print(convolution(image, kernel_3x3, stride=1, padding=0))

print("\n2x2 Kernel, Stride=1, Padding=0:")
print(convolution(image, kernel_2x2, stride=1, padding=0))

print("\n3x3 Kernel, Stride=2, Padding=0:")
print(convolution(image, kernel_3x3, stride=2, padding=0))

print("\n3x3 Kernel, Stride=1, Padding=1:")
print(convolution(image, kernel_3x3, stride=1, padding=1))

print("\nProgram 2 completed successfully!")