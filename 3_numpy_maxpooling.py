import numpy as np

def max_pooling(image, pool_size=2, stride=2):

    height, width = image.shape

    output_height = ((height - pool_size) // stride) + 1
    output_width = ((width - pool_size) // stride) + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):

            region = image[
                i * stride:i * stride + pool_size,
                j * stride:j * stride + pool_size
            ]

            output[i, j] = np.max(region)

    return output


# Input image
image = np.array([
    [1, 3, 2, 4],
    [5, 6, 1, 2],
    [7, 8, 9, 3],
    [4, 2, 6, 5]
])

print("Original Image:")
print(image)

# Experiment 1: 2x2 Max Pooling, Stride 2
print("\n2x2 Max Pooling, Stride=2:")
print(max_pooling(image, pool_size=2, stride=2))

# Experiment 2: 2x2 Max Pooling, Stride 1
print("\n2x2 Max Pooling, Stride=1:")
print(max_pooling(image, pool_size=2, stride=1))

# Experiment 3: 3x3 Max Pooling, Stride 1
print("\n3x3 Max Pooling, Stride=1:")
print(max_pooling(image, pool_size=3, stride=1))

print("\nProgram 3 completed successfully!")