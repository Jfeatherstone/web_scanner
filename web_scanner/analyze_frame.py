"""
This file includes several methods which take a frame as
input, and return the points of interest in that frame.

Generally, these methods should all have the signature:
    func(image, *kwargs) -> numpy.ndarray[N,2]
"""

import numpy as np
import matplotlib.pyplot as plt
from skimage.filters import sobel, gaussian

from pepe.analysis import gSquared
from pepe.topology import spatialClusterCenters

def analyzeFrame_MeanBrightness(image, threshold=1, mask=1):
    """
    Method called on each (single channel) frame to find the points in that
    image that are of interest.

    Selection of pixels by choosing points whose brightness (as a fraction
    of the mean brightness) exceeds a certain threshold.

    Parameters
    ----------
    img : numpy.ndarray[H,W]
        Single channel image to analyzed. Should be normalized
        between [0, 255]. Likely will not work if the image is
        normalized between [0, 1].

    threshold : float
        Threshold for the brightness, given as fraction of the
        mean brightness.

    Returns
    -------
    points : numpy.ndarray[N,2]
        Array of N points identified in the image to be important.
    """
    mImage = mask*image
    points = np.array(np.where(mImage > np.nanmean(mImage[mImage > 0])*threshold)).T

    return points


def analyzeFrame_MaxBrightness(image, threshold=.8, mask=1):
    """
    Method called on each (single channel) frame to find the points in that
    image that are of interest.

    Selection of pixels by choosing points whose brightness (as a fraction
    of the max brightness) exceeds a certain threshold.

    Parameters
    ----------
    img : numpy.ndarray[H,W]
        Single channel image to analyzed. Should be normalized
        between [0, 255]. Likely will not work if the image is
        normalized between [0, 1].

    threshold : float
        Threshold for the brightness, given as fraction of the
        maximum brightness.

    Returns
    -------
    points : numpy.ndarray[N,2]
        Array of N points identified in the image to be important.
    """
    mImage = mask*image
    points = np.array(np.where(mImage > np.nanmax(mImage)*threshold)).T

    return points

def analyzeFrame_G2(image, g2Threshold=100, mask=1):
    """
    Method called on each (single channel) frame to find the points in that
    image that are of interest.

    Selection of pixels by choosing points whose local gradient squared
    exceeds a certain threshold.

    Parameters
    ----------
    img : numpy.ndarray[H,W]
        Single channel image to analyzed. Should be normalized
        between [0, 255]. Likely will not work if the image is
        normalized between [0, 1].

    g2Threshold : float
        Threshold for the magnitude of the local gradient squared.

    Returns
    -------
    points : numpy.ndarray[N,2]
        Array of N points identified in the image to be important.
    """
    g2Img = gSquared(image*mask)
    g2Points = np.array(np.where(g2Img > g2Threshold)).T

    return g2Points


def analyzeFrame_G2Cluster(image, g2Threshold=100, clusterLength=0.001, minimumWeight=1e-6, mask=1):
    """
    Method called on each (single channel) frame to find the points in that
    image that are of interest.

    Selection of pixels by performing spatial clustering on
    points whose local gradient squared exceeds a certain threshold.

    Parameters
    ----------
    img : numpy.ndarray[H,W]
        Single channel image to analyzed. Should be normalized
        between [0, 255]. Likely will not work if the image is
        normalized between [0, 1].

    g2Threshold : float
        Threshold for the magnitude of the local gradient squared.

    clusterLength : float
        Threshold for the typical size of clusters to detect, given
        as fraction of the total system size (diagonal length).

    minimumWeight : float
        Threshold for the minimum weight of a cluster for it to be
        included as an important point, defined as the number of points
        in the cluster divided by the total number of points in the image.

    Returns
    -------
    points : numpy.ndarray[N,2]
        Array of N points identified in the image to be important.
    """
    maskedImage = image*mask
    gSqr = gSquared(maskedImage)

    # Find all points where the gSquared is above the threshold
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


def analyzeFrame_Metropolis(image, t=1, mu=255):
    """
    Method called on each (single channel) frame to find the points in that
    image that are of interest.

    Probablistic selection of pixels, using the intensity
    of a pixel (inversely) to compute a probability of selection, similar
    to how spin flips are chosen in an Ising model.

    Parameters
    ----------
    image : numpy.ndarray[H,W]
        Single channel image to analyzed. Should be normalized
        between [0, 255]. Likely will not work if the image is
        normalized between [0, 1].

    t : float
        Threshold for the probabilistic selection, equivalent to
        temperature in the Ising model. ie. probability of selection
        is calculatd as:
            ~ exp(mu / (I(x,y) * t))

    mu : float
        Offset value of the intensity values in the threshold function,
        ie. probability of selection is calculatd as:
            ~ exp(mu / (I(x,y) * t))

    Returns
    -------
    points : numpy.ndarray[N,2]
        Array of N points identified in the image to be important.
    """
    # We get a floating point issue (divide by zero error) if we
    # don't cast our image to a non-int type.
    # The +1 acts as an epsilon, but it doesn't need to be that
    # small since we are in the exponential.
    probabilities = np.exp(-(mu / (image.astype(np.float64) + 1)) / t)

    randomValues = np.random.uniform(0, 1, size=probabilities.shape)
    return np.array(np.where(~np.isnan(probabilities) & (randomValues < probabilities))).T


def analyzeFrame_MetropolisLin(image, t=1, mu=255):
    """
    Method called on each (single channel) frame to find the points in that
    image that are of interest.

    Probablistic selection of pixels, using the intensity
    of a pixel (linearly) to compute a probability of selection, similar
    to how spin flips are chosen in an Ising model.

    Parameters
    ----------
    image : numpy.ndarray[H,W]
        Single channel image to analyzed. Should be normalized
        between [0, 255]. Likely will not work if the image is
        normalized between [0, 1].

    t : float
        Threshold for the probabilistic selection, equivalent to
        temperature in the Ising model. ie. probability of selection
        is calculatd as:
            ~ exp(I(x,y)/(mu*t))

    mu : float
        Offset value of the intensity values in the threshold function,
        ie. probability of selection is calculatd as:
            ~ exp(I(x,y)/(mu*t))

    Returns
    -------
    points : numpy.ndarray[N,2]
        Array of N points identified in the image to be important.
    """
    # I cannot fathom why these two lines don't
    # give the same answer, but apparently only the
    # first one works...
    probabilities = 1 - 1 / np.exp(image / mu * t)

    randomValues = np.random.uniform(0, 1, size=probabilities.shape)
    return np.array(np.where((1 - np.isnan(probabilities)) & (randomValues < probabilities))).T


def analyzeFrame_Sigmoid(image, t=1, mu=200):
    """
    Method called on each (single channel) frame to find the points in that
    image that are of interest.

    Probablistic selection of pixels, using the intensity
    of a pixel to compute a probability of selection, similar
    to how spin flips are chosen in an Ising model.

    Mathematical form of the probability functional is a sigmoid.

    Parameters
    ----------
    image : numpy.ndarray[H,W]
        Single channel image to analyzed. Should be normalized
        between [0, 255]. Likely will not work if the image is
        normalized between [0, 1].

    t : float
        Threshold for the probabilistic selection, similar to
        temperature in the Ising model. ie. probability of selection
        is calculatd as:
            ~ 1 / (1 + exp(- (I(x,y) - mu) * t))

    mu : float
        Median value of the intensity values in the sigmoid function,
        ie. probability of selection is calculatd as:
            ~ 1 / (1 + exp(- (I(x,y) - mu) * t))

    Returns
    -------
    points : numpy.ndarray[N,2]
        Array of N points identified in the image to be important.

    """
    # Sigmoid function
    # I scale the parameter t by a factor of 100 since it
    # makes the range of reasonable t values ~[0.1 - 10].
    probabilities = 1 / (1 + np.exp(-(image - mu) * t / 100))

    # Choose a random value for each point, and see if it is greater
    # than the probability based on the intensity. If it is greater,
    # that point is included.
    randomValues = np.random.uniform(0, 1, size=probabilities.shape)
    return np.array(np.where((1 - np.isnan(probabilities)) & (randomValues < probabilities))).T


def analyzeFrame_MetropolisGradient(image, t=1, mu=128, g=0.4, kernelSize=5):
    """
    Method called on each (single channel) frame to find the points in that
    image that are of interest.

    Probablistic selection of pixels, using the intensity
    of a pixel (inversely) to compute a probability of selection, similar
    to how spin flips are chosen in an Ising model.

    This is tethered to a gradient masking, where pixels must be within
    a certain distance (`kernelSize`) if a high gradient (sharp feature)
    in order to be selected.

    Parameters
    ----------
    image : numpy.ndarray[H,W]
        Single channel image to analyzed. Should be normalized
        between [0, 255]. Likely will not work if the image is
        normalized between [0, 1].

    t : float
        Threshold for the probabilistic selection, equivalent to
        temperature in the Ising model. ie. probability of selection
        is calculatd as:
            ~ exp(mu / (I(x,y) * t))

    mu : float
        Offset value of the intensity values in the threshold function,
        ie. probability of selection is calculatd as:
            ~ exp(mu / (I(x,y) * t))

    g : float
        Threshold for gradient masking. The gradient is calculated using
        the (bidirectional) sobel filter, so reasonable values are generally
        in the range [0, 2].

    kernelSize : odd int
        The maximum distance (in pixels) a point can be from a point with a gradient
        value above the threshold (`g`) and be considered for selection.

        Named as a "kernel" since the mask is computed by remove all gradient
        values except those above the threshold, burring with a gaussian
        filter of kernel size `kernelSize`,  and then taking all values
        above 0 as the mask.

    Returns
    -------
    points : numpy.ndarray[N,2]
        Array of N points identified in the image to be important.
    """
    # Use sobel edge detection as our gradient
    gradientArr = sobel(image)
   
    # Now find points that are within kernelSize distance of a point
    # that has a strong gradient.
    gradientArr[gradientArr < g] = 0
    blurredGradientArr = gaussian(gradientArr.astype(np.float64), sigma=(1, 1), truncate=kernelSize)
    binarizedGradientArr = (blurredGradientArr > 0).astype(np.float64)
   
    # Mask our image so only points near large gradients are included
    maskedImage = image * binarizedGradientArr

    # We get a floating point issue (divide by zero error) if we
    # don't cast our image to a non-int type.
    # The +1 acts as an epsilon, but it doesn't need to be that
    # small since we are in the exponential.
    probabilities = 1/(np.exp((mu / (maskedImage.astype(np.float64) + 1)) / t) + 1e-5)
    
    randomValues = np.random.uniform(0, 1, size=probabilities.shape)
    return np.array(np.where(~np.isnan(probabilities) & (randomValues < probabilities))).T
