import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import argparse
import cv2
import os
from PIL import Image
from tqdm import tqdm

from scipy.spatial import KDTree

from pepe.preprocess import imageType, checkImageType, maskFeature, polygonMask, removePadding
from pepe.analysis import gSquared
from pepe.topology import spatialClusterCenters

from multiprocessing import Pool, Lock
from multiprocessing.sharedctypes import Array

# When providing an input path, we can either specify a video
# file with one of the former extensions, or a directory containing
# images with any of the latter extensions
VIDEO_EXTENSIONS = ['mov', 'avi', 'mp4']
IMAGE_EXTENSIONS = ['jpg', 'png', 'tif', 'nef']

def loadImages(path, start=None, end=None):
    """
    Load in images from either a video file, or from a directory
    of images.

    This yields each item as a generator to reduce the amount of
    memory required, which is especially helpful for high resolution
    images.

    Parameters
    ----------
    path : str
        Path to a video file or directory of images.

    start : int or None
        The index of the first image that will be returned.

    end : int or None
        The index of the last image that will be returned
    """
    
    if path[-3:].lower() in VIDEO_EXTENSIONS:
        # If we have a video file, we read each frame using opencv
        cam = cv2.VideoCapture(path)
       
        # To keep track of how many images we have, in case some n
        # is provided
        i = start if start is not None else 0
        while(True):
            if end is not None and i > end:
                break

            # Ret will be false if we've come to the end of the video
            ret, frame = cam.read()

            if ret:
                yield frame.astype(np.uint8)
                i += 1
            else:
                break
    
    elif os.path.isdir(path):
        # If we have a directory, we take every file that is an image
        for f in tqdm(np.sort(os.listdir(path)[start:end])):

            if f[-3:].lower() in IMAGE_EXTENSIONS and not 'mask' in f.lower():
                #yield np.array(cv2.imread(path + '/' + f)).astype(np.uint8)
                yield checkImageType(os.path.join(path, f))


def getNumFrames(path, start=None, end=None):
    """
    Returns the number of images to be loaded.

    Since the images are loaded via a generator, we cannot
    efficiently read how many total images there are directory
    from the generator object.

    Parameters
    ----------
    path : str
        Path to a video file or directory of images.

    n : int or None
        The maximum number of images to load. If provided,
        this function will return min(available_images, n).
    """

    if path[-3:].lower() in VIDEO_EXTENSIONS:
        cam = cv2.VideoCapture(path)
        length = int(cam.get(cv2.CAP_PROP_FRAME_COUNT))

    elif os.path.isdir(path):
        length = len([p for p in os.listdir(path) if p[-3:].lower() in IMAGE_EXTENSIONS])

    return length if (start is None and end is None) else min(length, (end if end is not None else length) - (start if start is not None else 0))


def analyzeFrame(image, greenChannel, g2Threshold, clusterLength, minimumWeight, priorityFactor, priorityRadius, mask=1, previousPoints=None):
    """
    """
    # Mask (and crop, if needed)
    maskedImage = image[:,:,greenChannel]*mask
    maskedImage = removePadding(maskedImage)

    nanImage = maskedImage.copy().astype(np.float64)
    # Set values of 0 to nan so they don't mess with the G2
    nanImage[nanImage == 0] = np.nan

    #plt.imshow(maskedImage)
    #plt.colorbar()
    #plt.show()

    g2ScatterPoints = np.array(np.where(gSquared(nanImage) > g2Threshold)).T
    
    if len(g2ScatterPoints) == 0:
        return np.array((0,2))

    # Now, check in the vicinity of points from the last frame, lowering
    # the threshold slightly to encourage continuous detection of strands
    if hasattr(previousPoints, '__iter__'):
        # Look at the locations in the previous layer
        # Generate kd tree, which we will use to check how close
        # new points are to the old ones
        prevkdTree = KDTree(previousPoints)

        # Check G2 threshold again but lowering the threshold slightly
        potentialExtraPoints = np.array(np.where(gSquared(nanImage) > g2Threshold/priorityFactor)).T
        kdTree = KDTree(potentialExtraPoints)

        radius = np.sqrt(np.sum(np.array(nanImage.shape)**2))*priorityRadius
        # Find all neighbors between the trees
        neighborPairs = kdTree.query_ball_tree(prevkdTree, radius)

        # If a new point has > 0 neighbors, it means it is close enough to an
        # old point, so we keep it
        priorityG2ScatterPoints = np.array([potentialExtraPoints[j] for j in range(len(potentialExtraPoints)) if len(neighborPairs[j]) > 0])

        # If we found any, add them to the list
        if len(priorityG2ScatterPoints) > 0:
            g2ScatterPoints = np.concatenate((g2ScatterPoints, priorityG2ScatterPoints))

    centers, weights = spatialClusterCenters(g2ScatterPoints, l=clusterLength, return_weights=True)

    indices = np.where(weights > minimumWeight)
    centers = centers[indices]
    #weights = weights[indices]

    return centers


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='inputPath', type=str)
    parser.add_argument('-o', dest='outputPath', type=str, help='Output file path for the data', default='point_cloud.npy')

    parser.add_argument('-g', dest='g2Threshold', type=float, help='Gradient-squared threshold value to include in scatter', default=10)
    parser.add_argument('-l', dest='clusterLength', type=float, help='Cluster length parameter', default=.001)
    parser.add_argument('-w', dest='minimumWeight', type=float, help='Minimum weight parameter', default=.001)
    parser.add_argument('-p', dest='priorityFactor', type=float, help='Factor to reduce G2 threshold in vicinity of other points', default=2)
    parser.add_argument('-r', dest='priorityRadius', type=float, help='Priority length parameter', default=.001)

    parser.add_argument('-s', dest='start', type=int, help='Index of image to start with', default=None)
    parser.add_argument('-e', dest='end', type=int, help='Index of image to end with', default=None)
    parser.add_argument('-m', dest='mask', type=str, help='Path to mask to apply to the images', default=None)
    parser.add_argument('--ds', dest='downsample', type=int, help='Factor to downsample scatter points by', default=1)
    parser.add_argument('--channel', dest='channel', type=int, help='Color channel of image to analyze (0, 1, or 2)', default=1)
    parser.add_argument('--spacing', dest='spacing', type=float, help='Step spacing along scan direction', default=1)

    args = parser.parse_args()

    if not args.mask is None: 
        # Convert to [0,1] range instead of [0,255]
        maskImage = checkImageType(args.mask)/255
        # Grayscale if necessary
        if len(maskImage.shape) == 3:
            maskImage = np.mean(maskImage, axis=-1)
    else:
        maskImage = 1

    totalFrames = getNumFrames(args.inputPath, args.start, args.end)

    print('\nParameters:')
    print(f'G2 threshold: {args.g2Threshold}')
    print(f'Cluster length: {args.clusterLength}')
    print(f'Minimum weight: {args.minimumWeight}')
    print(f'Priority factor: {args.priorityFactor}')
    print(f'Priority radius: {args.priorityRadius}')
    print(f'Downsample factor: {args.priorityFactor}')
    print(f'Frame spacing: {args.spacing}')
    print(f'Channel: {args.channel}')
    print(f'Mask: {args.mask}')
    print(f'Start: {args.start}')
    print(f'End: {args.end}')

    print(f'\nRunning point cloud generation with {totalFrames} images.')
    bar = tqdm(total=totalFrames, desc='Processing images')

    points = []

    for i, image in enumerate(loadImages(args.inputPath, start=args.start, end=args.end)):

        planarPoints = analyzeFrame(image, args.channel, args.g2Threshold, args.clusterLength,
                                    args.minimumWeight, args.priorityFactor, args.priorityRadius,
                                    maskImage, points[-1] if len(points) > 0 else None)
        points.append(planarPoints)

    # Convert from lists of points in 2D to a single array of points in 3D
    allPoints = []
    for i in range(len(points)):
        allPoints += [(*p, args.spacing*i) for p in points[i]]

    # Downsample
    allPoints = np.array(allPoints, dtype=np.float32)[::args.downsample]

    print(f'\nFound {allPoints.shape[0]} points.')

    with open(args.outputPath, 'wb') as f:
        np.save(f, allPoints)
