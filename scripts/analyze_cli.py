#!/usr/bin/env python3
"""
This script takes in the path to a folder of images, and extracts points
of interest from each image, creating a 3D point cloud.

While there are several algorithms available, this script currently
using a probabilistic sampling algorithm ("Metropolis") similar to the
Ising model, with the energy being a function of the pixel brightness.
This is then tethered to a masking algorithm which supresses points that
are bright but not particularly sharp, since we are looking for thin, 
thread-like features.

The function is parallelized using the `-p` flag.

Command Line Usage
------------------
python3 analyze_cli.py [opts] <dataset_path>

Command Line Options
--------------------
Input path
    Input path to the data; can be either a folder containing images, 
    or a video file. For allowed formats, see the variables
    `IMAGE_EXTENSIONS` and `VIDEO_EXTENSIONS` in this file.

Output path, -o
    Output folder for the data. Note that the name will be automatically
    determined based on the input data name.

Output extension, -oe
    String to be appended to the output name, for example if you want
    to test different parameter options and thus have multiple analyzed
    files for the same dataset.

Output type, -ot
    The format of the output point cloud. Available formats are:

        ['npy', 'pcd', 'csv', 'h5']

    **Highly recommended** to use h5 format, as this will then include all
    of the metadata for the experimental and analysis conditions. Multiple
    formats can be provided as a list (eg. `['csv', 'h5']` ) if you want
    to save the data in multiple formats.

    You can convert between formats after analysis using the script
    `scripts/convert_pc.py`. See that file for information.

Processes, -p
    Number of processes to use in performing the analysis. Since each frame
    is analyzed independently, this will speed up the analysis by a factor
    of roughly p.

Config name, -c
    The name of the preset configuration in this script to use.
    See definition section in this file for a description of each
    configuration and/or to create your own.

    This value determines which color channel to analyze, how to space
    the planar images in 3D, and several other options.

Temperature, -t
    Controls the 'temperature' of the Metropolis point sampling method.
    Can be thought of as the temperature in an Ising model if that helps:
    a higher value means more points will be included in the final point
    cloud, and a lower value means the algorithm is much more selective.

    For an exact definition, see the source code in `web_scanner/analyze_frame.py`.

    Reasonable values generally range from 0.1 (very few points) to 10 (lots
    of points).

Mu, -m
    A parameter of the Metropolis point sampling that sets the 'center'
    of the probability curve. For simplicity, think of a sigmoid curve:
    this value controls the shift of the sigmoid, and the temperature
    controls the slope. The real probability function is not a sigmoid, but
    qualitatively it is similar.

    For an exact definition, see the source code in `web_scanner/analyze_frame.py`.

    Reasonable values generally range from 50 (lots of points) to 200 (very
    few points)

G2 Threshold, -g
    The Metropolis sampling algorithm is tethered to a masking approach
    in which only points within a certain distance of some 'sharp' feature
    (judged by the local gradient squared, or G2, of the image) are allowed
    to be selected.

    Reasonable values generally range from 10 (lots of points) to 100 (very
    few points).

G2 Kernel, -k
    The kernel size of the G2 masking, ie. you must be within this distance
    (in pixel) to a point that is sufficiently sharp (high G2 value) in order
    to be considered as a point to be sampled.

    Reasonable values generally range from 1 (very few points) to 100 (lots
    of points).

Downsample factor, -ds
    Factor to randomly downsample the final number of points
    by.

Dilation kernel, -d
    The size by which to dilate the selected voxels, essentially filling
    in small gaps of the point cloud. Note that this increases the number
    of points by a factor of roughly kernel**2, so even modest values
    can cause a high performance computer to run out of memory.

Noise strength, -n
    The strength of noise to be added to each point in 3D space, with the
    goal of smoothing out the point cloud. Similar effect to adding a dilation
    kernel and a higher downsample factor, but less resource intensive.

    This value sets the width of a normal distribution centered at 0 from
    which random perturbations are drawn.

Start index, -s
    Index of the frame to start the analysis with.

End index, -e
    Index of the frame to end the analysis with.

Mask, --mask
    Path to the mask file to use. If not given, will look for the file
    'mask.png' in the <dataset_path> (only if it is a directory). To set
    this default mask name, see the variable `DEFAULT_MASK_NAME`.

Contract, --contract
    Whether to perform center of mass contraction on the resulting point
    cloud to clean up messy regions. If performed, this point cloud
    will be saved separately from the original, either in the same file
    (if using h5 format) or a separate file with '_contracted' appended
    to the end of the name (any other format).
    
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import argparse
import cv2
import os
import itertools
from pathlib import Path
from skimage.filters import gaussian
from PIL import Image
import tqdm
import h5py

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

from web_scanner import removeBottomPoints, removeTopPoints, contractPointsAlongDimension, centerOfMassContract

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
redConfig = {"camera_mm_per_pixel": 0.0328,
             "stage_mm_per_step": 0.00625,
             "stage_steps_per_image": 20,
             "stage_motion_direction": 2,
             "camera_channel": 0,
             "analyze_flip_plane": False}

# GREEN
# These values were measured by rotation student Yuliya Osika
greenConfig = {"camera_mm_per_pixel": 0.0438,
               "stage_mm_per_step": 0.00625,
               "stage_steps_per_image": 20,
               "stage_motion_direction": 1,
               "camera_channel": 1,
               "analyze_flip_plane": False}
# OLD
# These two variables were measured once and then
# used for subsequent data; see lab notebook on
# 2024-09-19 "Calibration for Camera Pixels and Linear Stage Steps"
oldConfig = {"camera_mm_per_pixel": 0.0370,
             "stage_mm_per_step": 0.00625,
             "stage_steps_per_image": 20,
             "stage_motion_direction": 1,
             "camera_channel": 1,
             "analyze_flip_plane": False}

configKwargs = {"red": redConfig,
                "green": greenConfig,
                "old": oldConfig}

#############################################
# Other options

# The function to extract points from the images
# Note that the way that this function is called means that
# all of the older version no longer work, since Metropolis gradient
# function requires some extra parameters. Since this function gives
# the best results, I don't imagine you'd ever want to switch back,
# but if you did, you'd have to remove passing of the extra
# arguments (g2 threshold and kernel size) from the function call.
from web_scanner import analyzeFrame_MetropolisGradient
analyzeMethod = analyzeFrame_MetropolisGradient

# Parameters for removing points at the top/bottom of the scan
# given as a fraction of the total point cloud height.
zBottomFrac = 0.04
zTopFrac = 0.08

# The parameters for peak sharpening to account for finite beam width
repeats = 3

# These parameters are only used if you don't provide a
# value in the command line
# See the file web_scanner/analyze_frame.py for more info
# on what each one does
DEFAULT_G2_THRESHOLD  = 40
DEFAULT_G2_KERNEL  = 25
DEFAULT_TEMPERATURE = 2.0
DEFAULT_MU = 130

#############################################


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
    efficiently read how many total images there are directly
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
    parser.add_argument('-ot', dest='outputType', type=str, help='File type to output; can be any combination of [\'npy\', \'pcd\', \'csv\', \'h5\']', default='h5')
    parser.add_argument('-p', dest='processes', type=int, help='Number of cores to use', default=1)

    parser.add_argument('-c', dest='config', type=str, help='Configuration name to use for reading in data.', default='green')
    # Parameters for analyze frame
    parser.add_argument('-t', dest='temperature', type=float, help='Temperature in analysis algorithm.', default=DEFAULT_TEMPERATURE)
    parser.add_argument('-m', dest='mu', type=float, help='Offset value in analysis algorithm.', default=DEFAULT_MU)
    parser.add_argument('-g', dest='g2Threshold', type=float, help='Threshold value for gradient magnitude.', default=DEFAULT_G2_THRESHOLD)
    parser.add_argument('-k', dest='g2Kernel', type=float, help='Kernel size for the gradient thresholding mask.', default=DEFAULT_G2_KERNEL)
    # Extra parameters
    parser.add_argument('-ds', dest='downsample', type=int, help='Factor to downsample scatter points by', default=1)
    parser.add_argument('-d', dest='dilationKernel', type=int, help='(half) Dilation kernel to increase continuity after analysis.', default=None)
    parser.add_argument('-n', dest='noiseStrength', type=int, help='Scalar factor for noise to be added to the resulting points.', default=None)

    parser.add_argument('-s', dest='start', type=int, help='Index of image to start with', default=None)
    parser.add_argument('-e', dest='end', type=int, help='Index of image to end with', default=None)
    parser.add_argument('--mask', dest='mask', type=str, help='Path to mask to apply to the images', default=None)
    parser.add_argument('--contract', dest='contract', action='store_true', help='Include flag to contract the point cloud after generation.', default=False)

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
    config["image_spacing"] = config["stage_steps_per_image"] * config["stage_mm_per_step"]

    totalFrames = getNumFrames(args.inputPath, args.start, args.end)

    datasetName = Path(args.inputPath).stem
    outputFile = datasetName + args.outputExtension

    # Debug info
    print('\nParameters:')
    print(f'Input data: {args.inputPath}')
    print(f'Dataset name: {datasetName}')
    print(f'Output file: {outputFile}')
    print(f'Processes: {args.processes}\n')

    print(f'Temperature: {args.temperature}')
    print(f'Mu : {args.mu}')
    print(f'G2 threshold: {args.g2Threshold}')
    print(f'G2 kernel : {args.g2Kernel}\n')

    print(f'Downsample factor: {args.downsample}')
    print(f'Mask: {maskPath}')
    print(f'Start: {args.start}')
    print(f'End: {args.end}')
    print(f'Contract: {args.contract}\n')

    print(f'Config: {args.config}')
    for k,v in config.items():
        print(f'{k}: {v}')

    print(f'\nRunning point cloud generation with {totalFrames} images.')

    lock = Lock()

    def processFunc(tup):
        """
        Parameters
        ----------
        tup : tuple(int, numpy.ndarray[H,W])
            A tuple containing the index of the current frame, and
            the frame itself.

            Needs to be structured this way to work with parallelization scheme.
        """
        i, image = tup

        if len(image.shape) == 3:
            image = image[:,:,config["camera_channel"]]

        # This analyzeMethod is set towards the top of the file
        # planarPoints has shape (N, 2)
        planarPoints = np.array(analyzeMethod(image * mask,
                                              args.temperature,
                                              args.mu,
                                              args.g2Threshold,
                                              args.g2Kernel), dtype=np.int64)

        # Now get the brightness values at each point
        brightnessArr = image[planarPoints[:,0], planarPoints[:,1]]

        # DEBUG
        #print(f'Found {len(planarPoints)} points in frame {i}')

        if len(planarPoints) == 0:
            # Empty arrays for both points and brightness
            return np.zeros((0,3)), np.zeros(0)

        # Now embed the points in 3D
        threeDimPoints = np.zeros((len(planarPoints), 3))
        # Get the two indices that aren't the direction of motion
        nonScanningDims = [i for i in [0,1,2] if i != config["stage_motion_direction"]]

        # Some configs need to reverse the non motion direction order
        #if config["analyze_flip_plane"]:
        #    nonScanningDims = nonScanningDims[::-1]

        threeDimPoints[:,config["stage_motion_direction"]] = i
        threeDimPoints[:,nonScanningDims[0]] = planarPoints[:,0]
        threeDimPoints[:,nonScanningDims[1]] = planarPoints[:,1]

        # DEBUG
        #if not os.path.exists('images/'):
        #    os.mkdir('images')

        #fig, ax = plt.subplots(1, 2, figsize=(12,6))
        #ax[0].imshow(image)

        #ax[1].scatter(*planarPoints.T[::-1], s=0.25, c='tab:red', alpha=0.6)
        #imshow = ax[1].imshow(image)
        #fig.colorbar(imshow)
        #fig.tight_layout()
        #plt.savefig(f'images/frame_{i}.png')
        #plt.close()
       
        return threeDimPoints, brightnessArr

    # We can only pass one argument to our process function,
    # so we need to combine our generators for indices and
    # images into a single generator. Unfortunately we can't
    # just use enumerate alone since that gives something not
    # compatible with multiprocessing (no idea why)
    def combinedGenerator():
        for i, image in enumerate(loadImages(args.inputPath, start=args.start, end=args.end, channel=config["camera_channel"])):
            yield i, image


    # Empty array we will append to
    # Note that storing this as an array and using
    # numpy.concatenate (or append) is terribly inefficient
    # as it requires copying the data many times. It is instead better
    # to keep it as a list and then convert to a numpy array afterwards.
    pointsList = []
    intensityList = []

    with Pool(processes=args.processes) as pool:

        # We use a tqdm object so we can easily set the description
        progressBar = tqdm.tqdm(total=totalFrames)

        for res in pool.imap_unordered(processFunc, combinedGenerator()):

            # Unpack
            newPoints, newIntensity = res

            lock.acquire()

            # Add the new points
            pointsList += list(newPoints)

            # Add the new brightness values
            intensityList += list(newIntensity)

            # Update the progress bar
            progressBar.update(1)
            progressBar.set_description(f'Total points: {len(pointsList)}')

            lock.release()

        # Cleanup the progress bar
        progressBar.close()
        print('')
        print('Cleaning up processing pool...')

    # We no longer need the pool of processes since the rest of this
    # isn't parallelized

    ################################################
    # CONVERT UNITS
    ################################################
    print(f'Downsampling {len(pointsList)} points by a factor of {args.downsample}')
    # Downsample and convert to arrays
    #selectedIndices = np.random.choice(np.arange(len(pointsList)), replace=False, size=len(pointsList)//args.downsample)
    #print(f'Selected random indices...')

    pointsArr = np.array(pointsList[::args.downsample], dtype=np.float32)
    intensityArr = np.array(intensityList[::args.downsample], dtype=np.uint8)

    # Now we convert to proper units
    nonScanningDims = [i for i in [0,1,2] if i != config["stage_motion_direction"]]

    pointsArr[:,config["stage_motion_direction"]] *= config["image_spacing"]
    pointsArr[:,nonScanningDims[0]] *= config["camera_mm_per_pixel"]
    pointsArr[:,nonScanningDims[1]] *= config["camera_mm_per_pixel"]

    print(f'\nFound {pointsArr.shape[0]} points.')

    ################################################
    # TRIM POINT CLOUD
    ################################################
    print(f'Trimming point cloud...')
   
    # Remove points at the top and bottom of the point cloud
    # since they are likely noise. 
    # We have to do this by indices so we can also remove those
    # values from the brightness array

    # The axis to look at the top and bottom of
    axis = config["stage_motion_direction"]

    bottomIndices = np.where(pointsArr[:,axis] - np.min(pointsArr[:,axis]) <= (np.max(pointsArr[:,axis]) - np.min(pointsArr[:,axis]))*zBottomFrac)[0]
    topIndices = np.where(pointsArr[:,axis] - np.min(pointsArr[:,axis]) >= (np.max(pointsArr[:,axis]) - np.min(pointsArr[:,axis]))*(1-zTopFrac))[0]

    removalIndices = np.concatenate((bottomIndices, topIndices))

    # Now get the indices that aren't going to be removed.
    keepIndices = [i for i in range(len(pointsArr)) if not (i in removalIndices)]

    print(f'Removed {len(bottomIndices)} points in bottom {zBottomFrac} of cloud')
    print(f'Removed {len(topIndices)} points in top {zTopFrac} of cloud')

    pointsArr = pointsArr[keepIndices]
    intensityArr = intensityArr[keepIndices]

    ################################################
    # POINT DILATION
    ################################################
    # Dilate the points if requested
    if args.dilationKernel is not None and args.dilationKernel > 0:
        print(f'Beginning point dilation with kernel of {args.dilationKernel}')

        # Now we need to dilate the points (to increase connectivity)
        extraPointsList = []
        for p in tqdm.tqdm(pointsArr):
            # This is very stupid but we have to first convert to a list and
            # numpy array to add the current point value, then back to
            # a list to append...
            extraPointsList += list(np.array(list(itertools.product(np.arange(-args.dilationKernel, args.dilationKernel+1), repeat=3)), dtype=np.int32) + p)
            # We can't easily add new intensity values here, so we will
            # just fill in the dilated points with the mean afterwards

        # Now take unique entries
        pointsArr = np.unique(np.concatenate((pointsArr, np.array(extraPointsList))), axis=0)

        print(f'Found {len(pointsArr)} unique points after dilation.')
        # Now fill in the intensity values
        intensityArr = np.concatenate((intensityArr, [np.mean(intensityList)*0.8]*(len(pointsArr) - len(intensityArr))))
        print('Dilation completed!')


    ################################################
    # NOISE
    ################################################
    # Add some random noise to the points if requested
    # This can help fill out some parts better, playing the part
    # of dilation (but continuous).
    # Also, if we contract, we should first do that, and then add the noise
    if args.noiseStrength is not None and args.noiseStrength > 0 and not args.contract:
        pointsArr += np.random.normal(0, args.noiseStrength*config["camera_mm_per_pixel"], size=np.shape(pointsArr))

    ################################################
    # SAVE DATA
    ################################################
    # Save the uncleaned point clouds in requested format(s)
    # Note that brightness/intensity data will only be saved if
    # using h5 format

    if 'npy' in args.outputType.lower():
        with open(f'{outputFile}.npy', 'wb') as f:
            np.save(f, pointsArr)

        print(f'Saved points to file: {outputFile}.npy')

    if 'csv' in args.outputType.lower():
        np.savetxt(f'{outputFile}.csv', pointsArr, delimiter=',')
        print(f'Saved points to file: {outputFile}.csv')

    if 'pcd' in args.outputType.lower():
        # Only import this now, since it isn't needed otherwise
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pointsArr)

        o3d.io.write_point_cloud(f'{outputFile}.pcd', pcd)

        print(f'Saved points to file: {outputFile}.pcd')

    # h5 files are a little more complicated since we want to include
    # lots of metadata and things
    if 'h5' in args.outputType.lower():
        with h5py.File(f'{outputFile}.h5', 'w') as f:
            # The points as their own dataset
            ds = f.create_dataset('raw/points', data=pointsArr)

            # We add 'analyze' before everything because this h5 file
            # will end up getting metadata added about the experimental
            # conditions too, so we wouldn't want to confuse the real
            # temperature for the 'temperature' used in the analysis.
            metadata = {}
            metadata["dataset"] = datasetName
            metadata["analyze_method"] = analyzeMethod.__name__

            metadata["analyze_temperature"] = args.temperature
            metadata["analyze_offset"] = args.mu
            metadata["analyze_g2_threshold"] = args.g2Threshold
            metadata["analyze_g2_kernel"] = args.g2Kernel

            # Can't have None in h5 files
            metadata["analyze_dilation_kernel"] = args.dilationKernel if args.dilationKernel is not None else 0
            metadata["analyze_downsample"] = args.downsample
            metadata["analyze_noise_strength"] = args.noiseStrength if args.noiseStrength is not None else 0

            ds.attrs["analyze_lower_bound_frac"] = zBottomFrac
            ds.attrs["analyze_upper_bound_frac"] = zTopFrac
            
            ds.attrs.update(metadata)
            ds.attrs.update(config)

            # Also save the intensity data
            ds = f.create_dataset('raw/intensity', data=intensityArr)

        print(f'Saved points to file: {outputFile}.h5')

    ################################################
    # POINT CONTRACTION
    ################################################
    if args.contract:
        print(f'Contracing points...')
       
        #print(f'\nPerforming single dimension contraction with parameters:\nRepeats: {repeats}\nLattice Size: {latticeSize}\nStrength: {p}')
       
        # I used to do this peak sharpening-based contraction, but it always
        # introduces weird artifacts, so now I use the center of mass
        # technique below
        #for _ in range(repeats):
        #    pointsArr = contractPointsAlongDimension(pointsArr, config["motionDirection"], latticeSize=latticeSize, p=p)

        for i in range(repeats):
            # These parameters seem to work pretty well
            contractionStrength = 0.75
            contractionRadius = 1.0
            pointsArr = centerOfMassContract(pointsArr,
                                             neighborRadius=contractionRadius,
                                             strength=contractionStrength,
                                             steps=1, distanceWeights=True, verbose=True)

            if i < repeats - 1:
                # Add some noise between each contraction
                pointsArr += np.random.normal(0, contractionRadius/2, size=np.shape(pointsArr))

        # Add noise after contraction if requested
        if args.noiseStrength is not None and args.noiseStrength > 0:
            pointsArr += np.random.normal(0, args.noiseStrength*config["camera_mm_per_pixel"], size=np.shape(pointsArr))

        # Save the cleaned point clouds in requested format(s)
        if 'npy' in args.outputType.lower():
            with open(f'{outputFile}_clean.npy', 'wb') as f:
                np.save(f, pointsArr)

        if 'csv' in args.outputType.lower():
            np.savetxt(f'{outputFile}_clean.csv', pointsArr, delimiter=',')

        if 'pcd' in args.outputType.lower():
            # Only import this now, since it isn't needed otherwise
            import open3d as o3d

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pointsArr)

            o3d.io.write_point_cloud(f'{outputFile}_clean.pcd', pcd)

        # For h5, we actually use the same file, but just add the
        # cleaned points alongside the others
        if 'h5' in args.outputType.lower():
            with h5py.File(f'{outputFile}.h5', 'a') as f:
                # The points as their own dataset
                ds = f.create_dataset('contracted/points', data=pointsArr)

                # Copy over metadata from old points
                ds.attrs.update(dict(f["raw/points"].attrs))

                # Add new metadata from cleaning process
                ds.attrs["contraction"] = repeats > 0
                ds.attrs["contraction_repeats"] = repeats
                ds.attrs["contraction_strength"] = contractionStrength
                ds.attrs["contraction_radius"] = contractionRadius

                # Also save the intensity data
                ds = f.create_dataset('contracted/intensity', data=intensityArr)
