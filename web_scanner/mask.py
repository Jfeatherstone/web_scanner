import numpy as np
import matplotlib.pyplot as plt

import os

from scipy.signal import savgol_filter
from scipy.stats import linregress
from scipy.spatial import KDTree

def detectEnclosureBoundaries(image, spaceSkipInterval=20, intensityThreshold=5, outlierSig=0.2, minNeighbors=1, neighborDistanceFactor=3, extremaFrac=0.05, debug=False):
    """
    Detect the edges of an enclosure (rectangular shape).

    Finds pixels close to the edges of the image row- and
    column-wise, and then fits lines for each side.

    Parameters
    ----------
    image : numpy.ndarray[H,W]
        The image to detect the boundaries in. Should be a single
        channel image.

    spaceSkipInterval : int
        The interval at which to sample rows and columns. For large
        images, we don't need to sample every single row and column,
        so a larger value will lead to faster computation.

    intensityThreshold : float
        The intensity of a pixel for it to be considered part of
        a boundary. If there is a lot of noise *outside* of the
        enclosure (inside doesn't matter), raising this threshold may
        help.

    outlierSig : float
        The factor to multiply by the standard deviation of the spatial
        position of points to detect outliers. This is done on the short
        direction of each side, eg. if we are looking at the top of the
        enclosure, we find the distribution of y values for points on that
        side. We then compute the standard deviation of those y values, and
        through out points that are further from the median that this factor
        times the standard deviation.

    minNeighbors : int
        We remove points on each side that have very few neighbors, as they likely
        represent noise. This is the number of neighbors in a small region around
        each point. This is properly scaled with `spaceSkipInterval`, so this
        filtering is independent of that parameter.

    neighborDistanceFactor : float
        The distance within which points are considered neighbors;  see
        `minNeighbors`.

    extremaFrac : float
        In the end, we fit lines to the beginning and end of the points for each side.
        This parameter gives the fraction of the space at the beginning and end that
        we actually use.

    debug : bool
        Whether to show debug information (print statements, plots, etc.).

    Returns
    -------
    boundaries : numpy.ndarray[4,2]
        The four points representing the corners of the shape, in cyclical
        ordering ie. [boundaries[i], boundaries[i+1]] always forms a valid
        boundary line.

        These are given in [y,x] order since we are working with images.
    """

    # Four lists for the upper, lower, left, and right lines
    linePoints = {"upper":[], "lower":[], "left":[], "right":[]}
    dimArr = {"upper":1, "lower":1, "left":0, "right":0}

    # Columns
    for j in range(image.shape[1])[::spaceSkipInterval]:
        pixelColumn = image[:,j]
        pixelColumn = savgol_filter(pixelColumn, 3, 1)
        aboveThresholdPoints = np.where(pixelColumn >= intensityThreshold)[0]
        if len(aboveThresholdPoints) > 0:
            minPoint = np.min(aboveThresholdPoints)
            maxPoint = np.max(aboveThresholdPoints)

            linePoints["upper"] += [[j, minPoint]]
            linePoints["lower"] += [[j, maxPoint]]

    # Rows
    for j in range(image.shape[0])[::spaceSkipInterval]:
        pixelRow = image[j,:]
        pixelRow = savgol_filter(pixelRow, 3, 1)
        aboveThresholdPoints = np.where(pixelRow >= intensityThreshold)[0]

        if len(aboveThresholdPoints) > 0:
            minPoint = np.min(aboveThresholdPoints)
            maxPoint = np.max(aboveThresholdPoints)

            linePoints["left"] += [[minPoint, j]]
            linePoints["right"] += [[maxPoint, j]]

    # Remove outliers based on the median of each line
    for k,v in linePoints.items():
        v = np.array(v)
        cleanedV = np.where(np.abs(v[:,dimArr[k]] - np.median(v[:,dimArr[k]])) < outlierSig*np.std(v[:,dimArr[k]]))[0]
        linePoints[k] = v[cleanedV]

    # Remove outliers based on the distance in the long direction
    neighborDistance = spaceSkipInterval*neighborDistanceFactor
    for k,v in linePoints.items():
        kdTree = KDTree(v)

        neighbors = kdTree.query_ball_tree(kdTree, neighborDistance)
        numNeighbors = np.array([len(n)-1 for n in neighbors])

        linePoints[k] = v[numNeighbors > minNeighbors]

    # Make sure we found points for each side; if we didn't find
    # all four, we've failed
    for k,v in linePoints.items():
        if len(v) == 0:
            if debug:
                print(f'Found no points on side of enclosure: {k}')

            return None

    if debug:
        plt.imshow(image)
        for k,v in linePoints.items():
            if len(v) > 0:
                plt.scatter(*np.array(v).T, alpha=0.3)
                if k in ["upper", "lower"]:
                    plt.axhline(np.median(np.array(v)[:,1]))
                else:
                    plt.axvline(np.median(np.array(v)[:,0]))

        plt.show()

    # Compute the lines that connect the ends of each side
    # We only use the data at the ends since there might be
    # some inner points (from the inside wall of the box) in
    # the middle.
    lines = {}

    for k,v in linePoints.items():

        # Note that is the extreme points in the long direction of each side;
        # before we removed outliers based on the short direction of each side
        minExtremaLimit = np.min(v[:,1-dimArr[k]]) + extremaFrac*(np.max(v[:,1-dimArr[k]]) - np.min(v[:,1-dimArr[k]]))
        maxExtremaLimit = np.max(v[:,1-dimArr[k]]) - extremaFrac*(np.max(v[:,1-dimArr[k]]) - np.min(v[:,1-dimArr[k]]))

        endPoints = v[np.where(v[:,1-dimArr[k]] < minExtremaLimit)]
        endPoints = np.concatenate((endPoints, v[np.where(v[:,1-dimArr[k]] > maxExtremaLimit)]), axis=0)

        # If there are no points to do the regression on, we failed
        if len(endPoints) <= 1:
            if debug:
                print(f'Found no points to perform linear regression on for side: {k}')

            return None
        # Linear regression on the extreme points
        res = linregress(*endPoints.T)#[::(2*dimArr[k]-1)])

        lines[k] = res

        # if debug:
        #     x = endPoints[:,1-dimArr[k]]
        #     pointsOnLine = np.array([x, res.intercept + res.slope*x])[::(2*dimArr[k]-1)].T
        #     plt.plot(*pointsOnLine.T, 'r')
        #     plt.imshow(image)
        #     plt.scatter(*endPoints.T)
        #     plt.show()

    # Square up the lines so that the shape is a rectangle (TODO?)
    #for k in lines:
    #    print(lines[k])

    # Now find the intersections of the lines to find the corners
    cornerPairs = [["upper", "left"], ["upper", "right"], ["lower", "right"], ["lower", "left"]]
    cornerPoints = []

    for i in range(len(cornerPairs)):
        k1 = cornerPairs[i][0]
        k2 = cornerPairs[i][1]

        m1 = lines[k1].slope
        m2 = lines[k2].slope
        b1 = lines[k1].intercept
        b2 = lines[k2].intercept

        # Set both lines equal to find the intersection point in the x direction
        # m1 * x + b1 = m2 * x + b2
        x = (b2 - b1) / (m1 - m2)
        # Now solve for y
        # y = mx + b
        y = m1 * x + b1

        # y,x because we are working with images
        cornerPoints += [[y,x]]

    cornerPoints = np.array(cornerPoints)

    # for k,res in linePoints.items():
    #     x = endPoints[:,1-dimArr[k]]
    #     pointsOnLine = np.array([x, res.intercept + res.slope*x])[::(2*dimArr[k]-1)].T
    #     plt.plot(*pointsOnLine.T, 'r')
    #     plt.imshow(image)
    #     plt.scatter(*endPoints.T)
    #     plt.show()

    if debug:
        plt.imshow(image)
        for i in range(4):
            plt.scatter(*np.array(cornerPoints)[i:i+1].T[::-1])
        plt.show()

    return cornerPoints


def generateMask(dataFolder, greenChannel=1, imageExtension='png', numSamples=5, enclosureSize=(21,15), boundaryKwargs={}, postApproxSize=450, debug=False):
    """
    Generate a mask for a dataset by automatically detecting
    the boundaries of the enclosure.

    Makes use of `detectEnclosureBoundaries()`, but repeats the process
    for a selection of images, and takes the best one, then adds
    the masks for the posts relative to the enclosure corners.

    Parameters
    ----------
    dataFolder : string or Path
        The path to the data folder containing images.

    greenChannel : int
        The channel of the images to analyze.

    imageExtension : string
        The extension of the images in this dataset.

    numSamples : int
        The number of frames to look at from the dataset.

    enclosureSize : tuple(W,H)
        The width and size of the enclosure to calculate the aspect
        ratio. Boundary detections are evaluated on how close the
        measured aspect ratio is to the true aspect ratio.

    boundaryKwargs : dict
        Keyword arguments for the function `detectEnclosureBoundaries()`.

    debug : bool
        Whether to show debug information.

    Returns
    -------
    innerCorners : numpy.ndarray[4,2]
        The points representing the inner corners of the enclosure.
        Ordered cyclically. Given in [y,x] order.

    postCenters : numpy.ndarray[6,2]
        The centers of the posts in the enclosure. Given in [y,x] order.
    """
    from pepe.preprocess import imageType, checkImageType, maskFeature, polygonMask, removePadding, rectMask

    imageFiles = np.sort([f for f in os.listdir(dataFolder) if f[-3:].lower() == imageExtension.lower()])

    cornerArr = []

    # Detect corners for the first `numSamples` images
    for i in range(numSamples):
        image = checkImageType(os.path.join(dataFolder, imageFiles[i]))
        image = image[:,:,greenChannel]

        corners = detectEnclosureBoundaries(image, **boundaryKwargs)
        cornerArr.append(corners)

    # Now compute the width and height for each, and use the ratio
    # of these two quantities to determine if we did a good job
    aspectRatioArr = np.zeros(numSamples)

    for i in range(numSamples):
        if not hasattr(cornerArr[i], '__iter__'):
            aspectRatioArr[i] = np.nan
            continue

        height = (np.sqrt(np.sum((cornerArr[i][3] - cornerArr[i][0])**2)) + np.sqrt(np.sum((cornerArr[i][2] - cornerArr[i][1])**2)))/2
        width = (np.sqrt(np.sum((cornerArr[i][1] - cornerArr[i][0])**2)) + np.sqrt(np.sum((cornerArr[i][2] - cornerArr[i][3])**2)))/2

        aspectRatioArr[i] = width/height

    if debug:
        print(f'Aspect ratios found: \n {aspectRatioArr}')

    # Find the best sample
    bestFrame = np.nanargmin(np.abs(enclosureSize[0]/enclosureSize[1] - aspectRatioArr))
    bestCorners = cornerArr[bestFrame]

    # Find the inner corners, which we just add a set translation
    # from the outer corners
    innerSpacing = 350
    innerCorners = bestCorners + np.array([[1, 1],
                                           [1, -1],
                                           [-1, -1],
                                           [-1, 1]])*innerSpacing

    # Post locations, relative to the top left corner
    postCenters = np.array([[650, 650],
                            [650, 3000],
                            [650, 5300],
                            [3600, 650],
                            [3600, 3000],
                            [3600, 5300]])

    # Calculate the rotation of the enclosure
    # Average over all four sides to get the best estimate
    upperVector = bestCorners[3] - bestCorners[0]
    lowerVector = bestCorners[2] - bestCorners[1]
    leftVector = bestCorners[1] - bestCorners[0]
    rightVector = bestCorners[2] - bestCorners[3]

    # Reminder: these are all in [y,x]
    upperRotation = np.arccos(np.dot(upperVector, [1,0]) / np.sqrt(np.sum(upperVector**2)))
    lowerRotation = np.arccos(np.dot(lowerVector, [1,0]) / np.sqrt(np.sum(lowerVector**2)))
    leftRotation = np.arccos(np.dot(leftVector, [0,1]) / np.sqrt(np.sum(leftVector**2)))
    rightRotation = np.arccos(np.dot(rightVector, [0,1]) / np.sqrt(np.sum(rightVector**2)))

    # Rotate the post centers to be aligned with the enclosure
    rotation = np.mean([upperRotation, lowerRotation, leftRotation, rightRotation])
    rotationMatrix = np.array([[np.cos(rotation), -np.sin(rotation)],
                               [np.sin(rotation), np.cos(rotation)]])

    rotatedPostCenters = np.array([rotationMatrix @ p + bestCorners[0] for p in postCenters])


    image = checkImageType(os.path.join(dataFolder, imageFiles[bestFrame]))

    # Take only the region inside the box
    totalMask = polygonMask(innerCorners, image.shape[:2])

    for i in range(len(postCenters)):
        #totalMask += maskFeature(img, postCenters[i], 200, minIslandSize=9, concaveHullParameter=0, extraPadding=50, debug=False)
        totalMask -= rectMask(image.shape, rotatedPostCenters[i] - np.repeat(postApproxSize/2, 2), np.repeat(postApproxSize, 2))[:,:,0]

    totalMask = totalMask == np.max(totalMask)


    if debug:
        print(f'Best aspect ratio: {aspectRatioArr[bestFrame]}')

        fig, ax = plt.subplots(1, 2, figsize=(8,4))
        ax[0].imshow(image[:,:,greenChannel])
        ax[0].scatter(*bestCorners.T[::-1], c='r')
        ax[0].scatter(*innerCorners.T[::-1], c='white')
        ax[0].scatter(*rotatedPostCenters.T[::-1], c='g')

        ax[1].imshow(totalMask)
        plt.show()

    return totalMask
