import numpy as np

def morphological_op(image: list, kernel: list, operation: str) -> list:
    """
    Returns the eroded or dilated binary image.
    """

    img = np.array(image)
    kernel = np.array(kernel)

    kh, kw = kernel.shape

    # Padding
    ph = kh // 2
    pw = kw // 2

    padded = np.pad(img, ((ph, ph), (pw, pw)),
                    mode='constant')

    # Output image
    output = np.zeros_like(img)

    # Slide kernel over image
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):

            # Extract region according to kernel size
            region = padded[i:i+kh, j:j+kw]

            # Consider only active kernel positions
            values = region[kernel == 1]

            if operation == "erode":
                if np.all(values == 1):
                    output[i, j] = 1

            elif operation == "dilate":
                if np.any(values == 1):
                    output[i, j] = 1

    

    return output.tolist()