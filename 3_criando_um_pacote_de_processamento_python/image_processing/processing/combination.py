import numpy as np
from skimage.color import rgb2gray, rgba2rgb
from skimage.exposure import match_histograms
from skimage.metrics import structural_similarity

def safe_rgb2gray(image):
    if image.ndim == 2:
        return image
    elif image.shape[-1] == 4:
        image = rgba2rgb(image)
    return rgb2gray(image)

def find_difference(image1, image2):
    assert image1.shape[:2] == image2.shape[:2], "Images must have the same dimensions"
    gray_image1 = safe_rgb2gray(image1)
    gray_image2 = safe_rgb2gray(image2)
    score, difference_image = structural_similarity(gray_image1, gray_image2, full=True)
    print("Similarity of the images:", score)
    normalized_difference_image = (difference_image - np.min(difference_image)) / (np.max(difference_image) - np.min(difference_image))
    return normalized_difference_image

def transfer_histogram(image1, image2):
    matched_image = match_histograms(image1, image2, channel_axis=-1)
    return matched_image

