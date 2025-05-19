#!/usr/bin/env python3
"""
Script to process raw image types (eg. NEF) into easily readible ones
(eg. png).

Current version: 1.1

Patch Notes
-----------

Version 1.1
 - Added argument to change the output directory (-o).
"""
import numpy as np
import matplotlib.pyplot as plt

import argparse
import cv2
import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import rawpy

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

from web_scanner import analyzeFrame_MaxBrightness

RAW_IMAGE_EXTENSIONS = ['nef']
IMAGE_EXTENSIONS = ['jpg', 'png', 'tif']

# Raw images are processed using the rawpy library
# Here are the default processing parameters for the
# rawpy.postprocess() function, chosen manually.
DEFAULT_RAWPY_PARAMS = {'use_camera_wb': False,
                        'use_auto_wb': False,
                        'user_black': 80,
                        'no_auto_bright': True,
                        'highlight_mode': 1,
                        'exp_shift': 4}

# Explanation of parameters:
# See the lab notebook post "Converting from Raw Image Types" for more info.
#
# use_camera_wb = False
#   We don't want to use the auto white balancing function, because that
#   could lead to differences in each image, so we stick with the camera
#   settings, which should be the same for every image.
#
# use_auto_wb = False
#   Same as above.
#
# user_black = 20
#   We set a pretty low black level (pixels under this value are set
#   to zero) since we don't want to remove too much information in this
#   early stage; most of that removal and selection will happen in the
#   analyze stage. Mostly this helps with image compression, but also
#   reduces noise a little bit.
#
# no_auto_bright = True
#   Since most of our image is black, rawpy will try to brighten it up,
#   but that makes us lose resolution at the upper limit of our intensity
#   scale.
#
# highlight_mode = 1
#   I think rawpy has some highlighting operation they do by default,
#   which we don't want here (1 is the code for ignore).
#
# exp_shift = 4
#   Do a little bit of highlighting. Note that this works best if
#   your black level is high enough to ward off noise.


def loadImages(path, start=None, end=None, channel=None):
    """
    Load in raw images from a directory.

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
   
    if not os.path.isdir(path):
        raise Exception('Provided path is not a directory!')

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
    if not os.path.isdir(path):
        raise Exception('Provided path is not a directory!')

    length = len([p for p in os.listdir(path) if p[-3:].lower() in RAW_IMAGE_EXTENSIONS])

    return length if (start is None and end is None) else min(length, (end if end is not None else length) - (start if start is not None else 0))

def processRawImage(args):
    """
    """
    rawImagePath, convertedImagePath, force = args

    # Yuliya's change
    # Skip hidden files
    if os.path.basename(rawImagePath).startswith('.'):
        print(f"Skipping hidden file: {rawImagePath}")
        return

    # Skip if the file already exists
    if os.path.exists(convertedImagePath) and not force:
        return

    with rawpy.imread(rawImagePath) as raw:
        image = raw.postprocess(**DEFAULT_RAWPY_PARAMS)

        Image.fromarray(image).save(convertedImagePath)


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='inputPath', type=str)
    parser.add_argument('--ext', dest='extension', type=str, help='Extension to convert images to (\'png\', \'jpg\', \'tif\')', default='png')
    parser.add_argument('-p', dest='processes', type=int, help='Number of cores to use', default=1)

    parser.add_argument('-s', dest='start', type=int, help='Index of image to start with', default=None)
    parser.add_argument('-e', dest='end', type=int, help='Index of image to end with', default=None)

    parser.add_argument('--force', dest='force', action='store_true', help='Overwrite files if they already exist.', default=False)
    parser.add_argument('-o', dest='outputDir', type=str, help='Parent directory of the output folder. If \'None\' is pased, the default value will be used.', default=None)

    args = parser.parse_args()

    if not args.extension in IMAGE_EXTENSIONS:
        raise Exception(f'Invalid output extension ({args.extension})')

    totalFrames = getNumFrames(args.inputPath, args.start, args.end)


    # We are taking in a directory of images, and (by default) will
    # create a directory at the same level with the appropriate extension, eg.
    # |- 2024-08-25_Test
    # ||- image_1.nef
    # ||- image_2.nef
    # ||- ...
    # |- 2024-08-25_Test_PNG
    # ||- image_1.png
    # ||- image_2.png
    # ||- ...

    # If the -o flag was used, we take whatever directory
    # was given as the *parent* directory, so using:
    # python3 preprocess_cli.py /path/to/data -o /other/directory/ --ext png
    # we would create the folder:
    # /other/directory/data_PNG
    if args.outputDir is not None and args.outputDir != "None":
        parentDir = args.outputDir

        # Create the parent directory if it doesn't exist
        if not os.path.exists(parentDir):
            os.mkdir(parentDir)
    else:
        parentDir = os.path.dirname(args.inputPath)

    outputPath = os.path.join(parentDir, f'{os.path.basename(args.inputPath)}_{args.extension.upper()}')
   
    # Create the directory if it doesn't exist
    if not os.path.exists(outputPath):
        os.mkdir(outputPath)

    # Debug info
    print('\nParameters:')
    print(f'Input data: {args.inputPath}')
    print(f'Output file: {outputPath}\n')

    print(f'Output extension: {args.extension}')
    print(f'Start: {args.start}')
    print(f'End: {args.end}')
    print(f'Force overwrite: {args.force}')
    print(f'\nConverting {totalFrames} raw images.')

    # We can only pass one argument to our process function,
    # so we need to combine our generators for indices and
    # images into a single generator. Unfortunately we can't
    # just use enumerate alone since that gives something not
    # compatible with multiprocessing (no idea why)
    def pathGenerator(inputPath, outputPath, start, end):
        imagePaths = np.sort([os.path.join(inputPath, f) for f in os.listdir(inputPath) if f[-3:].lower() in RAW_IMAGE_EXTENSIONS])
        outputPaths = np.sort([os.path.join(outputPath, f'{os.path.splitext(os.path.basename(ip))[0]}.{args.extension.lower()}') for ip in imagePaths])

        for imgPath, outPath in tqdm(zip(imagePaths[start:end], outputPaths[start:end]), total=totalFrames):
            yield imgPath, outPath, args.force

    with Pool(processes=args.processes) as pool:

        for res in pool.imap_unordered(processRawImage, pathGenerator(args.inputPath, outputPath, args.start, args.end)):
            pass

    
