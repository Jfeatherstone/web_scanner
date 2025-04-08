#!/usr/bin/env python3
"""

The function is parallelized using the `-p` flag.

Command Line Usage
------------------
python3 analyze_cli [opts] <dataset_path>

Command Line Options
--------------------
Output Path, -o
    Output file path for the data

Processes, -p
    Number of processors to use

G2 threshold, -g
    Static threshold for the magnitude of the gradient squared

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
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from scipy.spatial import KDTree

from pepe.preprocess import imageType, checkImageType, maskFeature, polygonMask, removePadding
from pepe.analysis import gSquared
from pepe.topology import spatialClusterCenters

from multiprocessing import Pool, Lock
from multiprocessing.sharedctypes import Array

# This script file is located in its own directory, so just
# to be safe, we add the parent directory (not needed if the package
# is installed through pip).
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web_scanner import analyzeFrame_MaxBrightness, analyzeFrame_Metropolis, analyzeFrame_MetropolisLin, removeBottomPoints, removeTopPoints, contractPointsAlongDimension

# When providing an input path, we can either specify a video
# file with one of the former extensions, or a directory containing
# images with any of the latter extensions
VIDEO_EXTENSIONS = ['mov', 'avi', 'mp4']
IMAGE_EXTENSIONS = ['jpg', 'png', 'tif', 'nef']

DEFAULT_MASK_NAME = 'mask.png'

# These two variables were measured once and then
# used for subsequent data; see lab notebook on
# 2024-09-19 "Calibration for Camera Pixels and Linear Stage Steps"
CAMERA_MM_PER_PIXEL = 0.0370
STAGE_MM_PER_STEP = 0.00625
# This might vary experiment to experiment, but it should be noted in the
# big table of data
STAGE_STEPS_PER_IMAGE = 20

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
            # We put a try here just in case an image is corrupted
            # so it doesn't break the rest of the analysis
            try:
                #yield np.array(cv2.imread(path + '/' + f)).astype(np.uint8)
                img = checkImageType(os.path.join(path, f))

                # Take the channel that we care about (if necessary)
                if len(np.shape(img)) == 2 or channel is None:
                    yield img
                elif channel is not None:
                    yield img[:,:,channel]
            except Exception as ex:
                print(f'Exception occured while reading file: {f}\n{ex}')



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


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='inputPath', type=str)

    parser.add_argument('-o', dest='outputPath', type=str, help='Output file path for the data', default=None)
    parser.add_argument('-oe', dest='outputExtension', type=str, help='Extra text to add at the end of the ouput name', default='')
    parser.add_argument('-p', dest='processes', type=int, help='Number of cores to use', default=1)

    parser.add_argument('-t', dest='threshold', type=float, help='Temperature in metropolis algorithm.', default=1.)

    parser.add_argument('-s', dest='start', type=int, help='Index of image to start with', default=None)
    parser.add_argument('-e', dest='end', type=int, help='Index of image to end with', default=None)
    parser.add_argument('-m', dest='mask', type=str, help='Path to mask to apply to the images', default=None)
    parser.add_argument('--ds', dest='downsample', type=int, help='Factor to downsample scatter points by', default=1)
    parser.add_argument('--channel', dest='channel', type=int, help='Color channel of image to analyze (0, 1, or 2). For single channel images, this options is irrelevant.', default=1)
    parser.add_argument('--clean', dest='clean', action='store_true', help='Include flag to clean the point cloud after generation.', default=False)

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
        mask[mask > 0] = 1

        # For debugging
        #print(np.unique(mask, return_counts=True))

    else:
        mask = 1

    totalFrames = getNumFrames(args.inputPath, args.start, args.end)

    outputFile = Path(args.inputPath).stem + f'_T{args.threshold}' + args.outputExtension

    # Debug info
    print('\nParameters:')
    print(f'Input data: {args.inputPath}')
    print(f'Output file: {outputFile}\n')

    print(f'Threshold: {args.threshold}')
    print(f'Downsample factor: {args.downsample}')
    print(f'Channel: {args.channel}')
    print(f'Mask: {maskPath}')
    print(f'Start: {args.start}')
    print(f'End: {args.end}')
    print(f'Clean: {args.clean}')
    print(f'\nRunning point cloud generation with {totalFrames} images.')

    points = []
    lock = Lock()

    imageSpacing = STAGE_STEPS_PER_IMAGE * STAGE_MM_PER_STEP

    def processFunc(tup):
        """
        Parameters
        ----------
        tup : tuple(int, numpy.ndarray[H,W])
            A tuple containing the index of the current frame, and
            the frame itself.

            Needs to be structued this was to work with parallelization scheme.
        """
        i, image = tup

        if len(image.shape) == 3:
            image = image[:,:,args.channel]

        #planarPoints = analyzeFrame_MaxBrightness(image, args.threshold, mask)
        planarPoints = analyzeFrame_Metropolis(image * mask, args.threshold)

        #print(f'Found {len(planarPoints)} points in frame {i}')
        
        return [(*(p*CAMERA_MM_PER_PIXEL), imageSpacing*i) for p in planarPoints]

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

        if args.clean:
            print(f'Cleaning points...')
           
            # Remove points at the top and bottom of the point cloud
            # since they are likely noise.

            zFrac = 0.03
            print(f'Removing points in bottom {zFrac} of cloud')
            bottomRemovedPoints = removeBottomPoints(points, zFrac=zFrac)
            print(f'Removed {len(points) - len(bottomRemovedPoints)} points.')

            zFrac = 0.05
            print(f'Removing points in top {zFrac} of cloud')
            cleanPoints = removeTopPoints(bottomRemovedPoints, zFrac=zFrac)
            print(f'Removed {len(bottomRemovedPoints) - len(cleanPoints)} points.')

            points = cleanPoints

            # Now, correct for the finite beam width.
            # The parameters for this were just chosen empirically
            repeats = 0
            latticeSize = 300
            p = 4

            print(f'Performing single dimension contraction with parameters:\nRepeats: {repeats}\nLattice Size: {latticeSize}\nStrength: {p}')

            for _ in range(repeats):
                points = contractPointsAlongDimension(points, 2, latticeSize=latticeSize, p=p)

        np.savetxt(f'{outputFile}.csv', points, delimiter=',')

        with open(f'{outputFile}.npy', 'wb') as f:
            np.save(f, points)
