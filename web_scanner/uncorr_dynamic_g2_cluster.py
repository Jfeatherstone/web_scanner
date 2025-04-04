"""
Algorithm
---------
uncorr_dynamic_g2_cluster

Version
-------
1.0.0

Description
-----------
This algorithm identifies points in slices by thresholding
the gradient squared across the image with a dynamic value,
and then performing clustering to identifying likely points
of interest. These clustered points are then thresholded based
on the number of points included in each cluster with a static
value.

The function is parallelized using the `-p` flag.

The dynamic g2 threshold is calculated as:
    g + (g2/g2_0- 1)*k

where g2 is the sum of all gradients squared, and g2_0
is the sum of all gradients squared for the first image.


Command Line Usage
------------------
python3 uncorr_dynamic_g2_cluster [opts] <dataset_path>

Command Line Options
--------------------
Output Path, -o
    Output file path for the data

Processes, -p
    Number of processors to use

G2 threshold lower bound, -g
    Lower bound threshold for the magnitude of the gradient squared

G2 threshold multiplier, -k
    Multiplying factor for the g2 threshold based on the sum of all
    gradients in the image. Exact threshold is calculated for the ith
    frame is:
        <lower bound> + (sum(g2_i)/sum(g2_0) - 1)*<multiplier>

Cluster length, -l
    Cluster length parameter for the clustering algorithm

Minimum weight, -w
    Static threshold for the weight (fraction of points included)
    of the clusters.

Start index, -s
    Index of the frame to start the analysis with

End index, -e
    Index of the frame to end the analysis with

Mask, -m
    Path to the mask file to use. If not given, will
    look for the file 'mask.JPG' in the <dataset_path>
    (only if it is a directory)

Downsample factor, --ds
    Factor to randomly downsample the final number of points
    by

Channel, --channel
    Channel of the image (0, 1, 2) to analyze. If greyscale images,
    this option is irrelevant

Spacing, --spacing
    The spacing of the frames; default is 1

"""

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

DEFAULT_MASK_NAME = 'mask.JPG'

def loadImages(path, start=None, end=None, channel=None):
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
                img = frame.astype(np.uint8)

                # Take the channel that we care about (if necessary)
                if len(np.shape(img)) == 2 or channel is None:
                    yield img
                elif channel is not None:
                    yield img[:,:,channel]

                i += 1
            else:
                break
    
    elif os.path.isdir(path):
        # If we have a directory, we take every file that is an image
        possibleImagePaths = np.sort([os.path.join(path, f) for f in os.listdir(path) if f[-3:].lower() in IMAGE_EXTENSIONS and f != DEFAULT_MASK_NAME])

        for f in tqdm(possibleImagePaths[start:end]):
            #yield np.array(cv2.imread(path + '/' + f)).astype(np.uint8)
            img = checkImageType(os.path.join(path, f))

            # Take the channel that we care about (if necessary)
            if len(np.shape(img)) == 2 or channel is None:
                yield img
            elif channel is not None:
                yield img[:,:,channel]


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


def analyzeFrame(image, g2LowerBound, g2Multiplier, g2Norm, clusterLength, minimumWeight, mask=1):
    """
    Method called on each (single channel) frame to find the points in that
    image that are of interest.
    """
    maskedImage = image*mask
    gSqr = gSquared(maskedImage)

    # Find all points where the gSquared is above the threshold
    g2Threshold = g2LowerBound + (np.nansum(gSqr) / g2Norm - 1) * g2Multiplier
    print(g2Threshold)
    aboveThresholdIndices = np.where(gSqr > g2Threshold)
    aboveThresholdPoints = np.array(aboveThresholdIndices).T

    if len(aboveThresholdPoints) == 0:
        return np.array((0,2))

    # Order the points based on their g squared (this is relevant
    # for the clustering process)
    order = np.argsort(gSqr[aboveThresholdIndices])
    aboveThresholdPoints = aboveThresholdPoints[order]
    
    # Look at the size of clusters to check the weight parameter
    centers, weights = spatialClusterCenters(aboveThresholdPoints, clusterLength, randomize=False, return_weights=True)

    # Scale the weights to not depend on the number of g2 points but on
    # the total number of pixels in the image
    weights *= len(aboveThresholdPoints) / np.product(image.shape)

    return centers[np.where(weights > minimumWeight)]


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='inputPath', type=str)
    parser.add_argument('-o', dest='outputPath', type=str, help='Output file path for the data', default='point_cloud.npy')
    parser.add_argument('-p', dest='processes', type=int, help='Number of cores to use', default=1)

    parser.add_argument('-g', dest='g2LowerBound', type=float, help='Gradient-squared threshold lower bound to include in scatter', default=40)
    parser.add_argument('-k', dest='g2Multiplier', type=float, help='Gradient-squared threshold multiplier to include in scatter', default=10)
    parser.add_argument('-l', dest='clusterLength', type=float, help='Cluster length parameter', default=.001)
    parser.add_argument('-w', dest='minimumWeight', type=float, help='Minimum weight parameter', default=.001)

    parser.add_argument('-s', dest='start', type=int, help='Index of image to start with', default=None)
    parser.add_argument('-e', dest='end', type=int, help='Index of image to end with', default=None)
    parser.add_argument('-m', dest='mask', type=str, help='Path to mask to apply to the images', default=None)
    parser.add_argument('--ds', dest='downsample', type=int, help='Factor to downsample scatter points by', default=1)
    parser.add_argument('--channel', dest='channel', type=int, help='Color channel of image to analyze (0, 1, or 2). For single channel images, this options is irrelevant.', default=1)
    parser.add_argument('--spacing', dest='spacing', type=float, help='Step spacing along scan direction', default=1)

    args = parser.parse_args()

    if args.mask is None: 
        # First, look for a mask in the input directory (if it is a directory)
        if os.path.isdir(args.inputPath) and os.path.exists(os.path.join(args.inputPath, DEFAULT_MASK_NAME)):
            maskPath = os.path.join(args.inputPath, DEFAULT_MASK_NAME)
        else:
            # Otherwise, we have no mask
            maskPath = None

    else:
        maskPath = args.mask

    # If we found a mask by either method, load it
    if maskPath is not None:
        # Convert to [0,1] range instead of [0,255]
        mask = checkImageType(maskPath)/255

        # Grayscale if necessary
        if len(mask.shape) == 3:
            mask = np.mean(mask, axis=-1)

        # Add nan values in so the masked regions don't
        # mess with calculations
        mask[mask == 0] = np.nan
    else:
        mask = 1

    totalFrames = getNumFrames(args.inputPath, args.start, args.end)

    # Debug info
    print('\nParameters:')
    print(f'Input data: {args.inputPath}')
    print(f'Output file: {args.outputPath}\n')

    print(f'G2 lower bound: {args.g2LowerBound}')
    print(f'G2 multiplier: {args.g2Multiplier}')
    print(f'Cluster length: {args.clusterLength}')
    print(f'Minimum weight: {args.minimumWeight}')
    print(f'Downsample factor: {args.downsample}')
    print(f'Frame spacing: {args.spacing}')
    print(f'Channel: {args.channel}')
    print(f'Mask: {maskPath}')
    print(f'Start: {args.start}')
    print(f'End: {args.end}')
    print(f'\nRunning point cloud generation with {totalFrames} images.')

    points = []
    lock = Lock()

    # Take the first image to calculate the norm for the sum of
    # all gradients for the dynamic g2 threshold
    for img in loadImages(args.inputPath, start=args.start, end=args.end, channel=args.channel):

        firstImage = img
        g2Norm = np.nansum(gSquared(img*mask))
        break

    def processFunc(tup):
        i, image = tup

        planarPoints = analyzeFrame(image, args.g2LowerBound, args.g2Multiplier, g2Norm, args.clusterLength, args.minimumWeight, mask)
        
        return [(*p, args.spacing*i) for p in planarPoints]

    # We can only pass one argument to our process function,
    # so we need to combine our generators for indices and
    # images into a single generator. Unfortunately we can't
    # just use enumerate alone since that gives something not
    # compatible with multiprocessing (no idea why)
    def combinedGenerator():
        for i, image in enumerate(loadImages(args.inputPath, start=args.start, end=args.end, channel=args.channel)):
            yield i, image

    with Pool(processes=args.processes) as pool:

        for res in pool.imap_unordered(processFunc, combinedGenerator()):
            lock.acquire()
            points += res
            lock.release()

        # Downsample
        points = np.array(points, dtype=np.float32)[::args.downsample]

        print(f'\nFound {points.shape[0]} points.')

        with open(args.outputPath, 'wb') as f:
            np.save(f, points)
