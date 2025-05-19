#!/usr/bin/env python3
"""
This script takes in the path to a folder of images, and extracts points
of interest from each image, creating a 3D point cloud.

While there are several algorithms available, this script currently
using a probabilistic sampling algorithm ("Metropolis") similar to the
Ising model, with the energy being a function of the pixel brightness.

The function is parallelized using the `-p` flag.

Command Line Usage
------------------
python3 analyze_cli.py [opts] <dataset_path>

Command Line Options
--------------------
Input path
    Input path to the data; can be either a folder containing images,
    or a video file.

Output path, -o
    Output file path for the data

Output extension, -oe
    Output file path for the data

Processes, -p
    Number of processors to use

Config name, -c
    The name of the preset configuration in this script to use.
    See below imports for description of each configuration.

Start index, -s
    Index of the frame to start the analysis with

End index, -e
    Index of the frame to end the analysis with

Mask, -m
    Path to the mask file to use. If not given, will
    look for the file 'mask.png' in the <dataset_path>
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
import tqdm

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

from web_scanner import analyzeFrame_Metropolis, analyzeFrame_MetropolisLin, analyzeFrame_Sigmoid
from web_scanner import removeBottomPoints, removeTopPoints, contractPointsAlongDimension

# When providing an input path, we can either specify a video
# file with one of the former extensions, or a directory containing
# images with any of the latter extensions
VIDEO_EXTENSIONS = ['mov', 'avi', 'mp4']
IMAGE_EXTENSIONS = ['jpg', 'png', 'tif', 'nef']

DEFAULT_MASK_NAME = 'mask.png'

#############################################
# Configurations
#
# These presets are manually entered for importing data of a specific
# type.

# RED
# These values were measured by rotation student Yuliya Osika.
# Stage mm per step is reused from the old setup, since it
# should not have changed.
redConfig = {"CAMERA_MM_PER_PIXEL": 0.0328,
             "STAGE_MM_PER_STEP": 0.00625,
             "STAGE_STEPS_PER_IMAGE": 20,
             "motionDirection": 2,
             "channel": 0,
             "reversePlane": False}

# GREEN
# These values were measured by rotation student Yuliya Osika
greenConfig = {"CAMERA_MM_PER_PIXEL": 0.0438,
               "STAGE_MM_PER_STEP": 0.00625,
               "STAGE_STEPS_PER_IMAGE": 20,
               "motionDirection": 1,
               "channel": 1,
               "reversePlane": False}
# OLD
# These two variables were measured once and then
# used for subsequent data; see lab notebook on
# 2024-09-19 "Calibration for Camera Pixels and Linear Stage Steps"
oldConfig = {"CAMERA_MM_PER_PIXEL": 0.0370,
             "STAGE_MM_PER_STEP": 0.00625,
             "STAGE_STEPS_PER_IMAGE": 20,
             "motionDirection": 1,
             "channel": 1,
             "reversePlane": False}

configKwargs = {"red": redConfig,
                "green": greenConfig,
                "old": oldConfig}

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

        for f in possibleImagePaths[start:end]:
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
    parser.add_argument('-ot', dest='outputType', type=str, help='File type to output; can be any combination of [\'npy\', \'pcd\', \'csv\']', default='npy')
    parser.add_argument('-p', dest='processes', type=int, help='Number of cores to use', default=1)

    parser.add_argument('-c', dest='config', type=str, help='Configuration name to use for reading in data.', default='green')
    parser.add_argument('-t', dest='temperature', type=float, help='Temperature in metropolis algorithm.', default=1.)

    parser.add_argument('-s', dest='start', type=int, help='Index of image to start with', default=None)
    parser.add_argument('-e', dest='end', type=int, help='Index of image to end with', default=None)
    parser.add_argument('-m', dest='mask', type=str, help='Path to mask to apply to the images', default=None)
    parser.add_argument('--ds', dest='downsample', type=int, help='Factor to downsample scatter points by', default=1)
    #parser.add_argument('--channel', dest='channel', type=int, help='Color channel of image to analyze (0, 1, or 2). For single channel images, this options is irrelevant.', default=1)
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

    # Make sure the config is valid
    assert args.config.lower() in configKwargs.keys(), f'Invalid configuration name provided: {args.config}'
    config = configKwargs[args.config.lower()]
    config["imageSpacing"] = config["STAGE_STEPS_PER_IMAGE"] * config["STAGE_MM_PER_STEP"]

    totalFrames = getNumFrames(args.inputPath, args.start, args.end)

    outputFile = Path(args.inputPath).stem + f'_T{args.temperature}' + args.outputExtension

    # Debug info
    print('\nParameters:')
    print(f'Input data: {args.inputPath}')
    print(f'Output file: {outputFile}\n')
    print(f'Processes: {args.processes}\n')

    print(f'Temperature: {args.temperature}')
    print(f'Downsample factor: {args.downsample}')
    print(f'Mask: {maskPath}')
    print(f'Start: {args.start}')
    print(f'End: {args.end}')
    print(f'Clean: {args.clean}\n')

    print(f'Config: {args.config}')
    for k,v in config.items():
        print(f'{k}: {v}')

    print(f'\nRunning point cloud generation with {totalFrames} images.')

    points = []
    lock = Lock()

    def processFunc(tup):
        """
        Parameters
        ----------
        tup : tuple(int, numpy.ndarray[H,W])
            A tuple containing the index of the current frame, and
            the frame itself.

            Needs to be structued this way to work with parallelization scheme.
        """
        i, image = tup

        if len(image.shape) == 3:
            image = image[:,:,config["channel"]]

        planarPoints = analyzeFrame_Metropolis(image * mask, args.temperature)

        # DEBUG
        #print(f'Found {len(planarPoints)} points in frame {i}')

        if len(planarPoints) == 0:
            return []

        # Now embed the points in 3D
        threeDimPoints = np.zeros((len(planarPoints), 3))
        # Get the two indices that aren't the direction of motion
        nonScanningDims = [i for i in [0,1,2] if i != config["motionDirection"]]

        # Some configs need to reverse the non motion direction order
        if config["reversePlane"]:
            nonScanningDims = nonScanningDims[::-1]

        threeDimPoints[:,config["motionDirection"]] = config["imageSpacing"]*i
        threeDimPoints[:,nonScanningDims[0]] = planarPoints[:,0] * config["CAMERA_MM_PER_PIXEL"]
        threeDimPoints[:,nonScanningDims[1]] = planarPoints[:,1] * config["CAMERA_MM_PER_PIXEL"]
       
        # Have to convert back to list
        return list(threeDimPoints)

    # We can only pass one argument to our process function,
    # so we need to combine our generators for indices and
    # images into a single generator. Unfortunately we can't
    # just use enumerate alone since that gives something not
    # compatible with multiprocessing (no idea why)
    def combinedGenerator():
        for i, image in enumerate(loadImages(args.inputPath, start=args.start, end=args.end, channel=config["channel"])):
            yield i, image

    with Pool(processes=args.processes) as pool:

        # We use a tqdm object so we can easily set the description
        progressBar = tqdm.tqdm()

        for res in pool.imap_unordered(processFunc, combinedGenerator()):
            lock.acquire()

            # Add the new points
            points += res

            # Update the progress bar
            progressBar.update(1)
            progressBar.set_description(f'Total points: {len(points)}')

            lock.release()

        # Downsample
        points = np.array(points, dtype=np.float32)[::args.downsample]

        print(f'\nFound {points.shape[0]} points.')

        # Save the uncleaned point clouds in requested format(s)
        if 'npy' in args.outputType.lower():
            with open(f'{outputFile}.npy', 'wb') as f:
                np.save(f, points)

        if 'csv' in args.outputType.lower():
            np.savetxt(f'{outputFile}.csv', points, delimiter=',')

        if 'pcd' in args.outputType.lower():
            # Only import this now, since it isn't needed otherwise
            import open3d as o3d

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)

            o3d.io.write_point_cloud(f'{outputFile}.pcd', pcd)

        if args.clean:
            print(f'Cleaning points...')
           
            # Remove points at the top and bottom of the point cloud
            # since they are likely noise.

            zFrac = 0.02
            print(f'Removing points in bottom {zFrac} of cloud')
            bottomRemovedPoints = removeBottomPoints(points, zFrac=zFrac, axis=config["motionDirection"])
            print(f'Removed {len(points) - len(bottomRemovedPoints)} points.')

            zFrac = 0.05
            print(f'Removing points in top {zFrac} of cloud')
            cleanPoints = removeTopPoints(bottomRemovedPoints, zFrac=zFrac, axis=config["motionDirection"])
            print(f'Removed {len(bottomRemovedPoints) - len(cleanPoints)} points.')

            points = cleanPoints

            # Now, correct for the finite beam width.
            # The parameters for this were just chosen empirically
            repeats = 8
            latticeSize = 600
            p = 10

            print(f'\nPerforming single dimension contraction with parameters:\nRepeats: {repeats}\nLattice Size: {latticeSize}\nStrength: {p}')
            
            for _ in range(repeats):
                points = contractPointsAlongDimension(points, config["motionDirection"], latticeSize=latticeSize, p=p)

            # Save the cleaned point clouds in requested format(s)
            if 'npy' in args.outputType.lower():
                with open(f'{outputFile}_clean.npy', 'wb') as f:
                    np.save(f, points)

            if 'csv' in args.outputType.lower():
                np.savetxt(f'{outputFile}_clean.csv', points, delimiter=',')

            if 'pcd' in args.outputType.lower():
                # Only import this now, since it isn't needed otherwise
                import open3d as o3d

                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points)

                o3d.io.write_point_cloud(f'{outputFile}_clean.pcd', pcd)
