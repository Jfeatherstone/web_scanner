import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import savgol_filter
from scipy.spatial import KDTree

from .course_grain import courseGrainField

import robust_laplacian
from scipy import sparse
import scipy.sparse.linalg as sla


def removeBottomPoints(points, zFrac=0.03, axis=-1, debug=False):
    """
    """
    if debug:
        plt.hist(points[:,axis], bins=50)
        plt.axvline((np.max(points[:,axis]) - np.min(points[:,axis]))*zFrac, c='red', linestyle='--')
        plt.show()

    cleanPoints = points[points[:,axis] - np.min(points[:,axis]) > (np.max(points[:,axis]) - np.min(points[:,axis]))*zFrac]

    return cleanPoints


def removeTopPoints(points, zFrac=0.03, axis=-1, debug=False):
    """
    """

    if debug:
        plt.hist(points[:,axis], bins=50)
        plt.axvline((np.max(points[:,axis]) - np.min(points[:,axis]))*zFrac, c='red', linestyle='--')
        plt.show()

    cleanPoints = points[points[:,axis] - np.min(points[:,axis]) < (np.max(points[:,axis]) - np.min(points[:,axis]))*(1 - zFrac)]

    return cleanPoints


def contractPointsAlongDimension(points, dim=0, p=1, latticeSize=100):
    """
    Contract a point cloud along a single dimension by performing
    peak sharpening on the point density field.

    This is used to correct for the finite width of the laser beam.

    Parameters
    ----------
    points : numpy.ndarray[N,d]
        The points representing the cloud.

    dim : int
        The index of the dimension along which to perform
        the contraction; should be in [0, 1, ... d).

    p : float
        Contraction parameter controlling the strength of
        contraction. Recommended to start with a small value,
        and then increase it as possible.

        Too large of a value will lead to points actually spreading
        out more because they will overshoot local high density regions.

    latticeSize : int
        The size of the lattice to break the point cloud into for calculating
        the density field. Should be large enough such that points can be found
        in the same lattice cells, but not so large that a single cell contains
        multiple structural features.

    Returns
    -------
    contractedPoints : numpy.ndarray[N,d]
        Contracted points, in the same order as the input.
    """
    # Compute the density field
    densityField, fieldSpacing, fieldCorner = courseGrainField(points, fieldSize=latticeSize, returnSpacing=True, returnCorner=True)

    dimSizeArr = densityField.shape
    # Planar dimensions refers to the two dimensions that we are
    # not contracting over
    planarDimArr = [i for i in range(len(dimSizeArr)) if i != dim]
    planarDimSizeArr = [dimSizeArr[i] for i in planarDimArr]

    # Generate the set of indices that will allow us to get
    # 1D slices of the density field based on the planar dimensions
    individualAxes = [np.arange(d) for d in planarDimSizeArr]
    planarIndices = np.array(np.meshgrid(*individualAxes)).T
    planarIndices = planarIndices.reshape((np.prod(planarDimSizeArr), len(planarDimSizeArr)))

    # This part is slightly confusing, but we need to generate a list of
    # objects that allow us to index densityField to get one dimensional slices.
    # Imagine if we have a 3D point cloud; our planar dimensions might be x and y,
    # and then the dimension over which we are contracting would be z. So we want
    # a set of indexing objects that give us vertical lines through the point cloud
    # (or through the densityField actually). Since this could include a variable number
    # of dimensions, and the location of the defined vs. undefined indices could change,
    # we have to do some fancy things with the slice() objects.
    fullIndices = [[slice(None)]*len(dimSizeArr) for _ in range(len(planarIndices))]

    # This will put the d-1 dimensional indices from planarIndices into a d dimensional
    # indexing object where that last dimension is the equivalent of a ":", ie to keep
    # all the value on that axis, not just one.
    for i in range(len(planarIndices)):
        for j in range(len(planarDimArr)):
            fullIndices[i][planarDimArr[j]] = planarIndices[i][j]

    # Determine the directional field, which gives the direction a point should
    # move to perform the contraction as a function of its current position.
    # This is calculated based on the derivative of the density field
    directionalField = np.zeros_like(densityField)

    for i in range(len(fullIndices)):
        # Grab the 1D slice
        oneDimSliceDensityField = densityField[tuple(fullIndices[i])]

        # Take a derivative (central difference scheme)
        directionalField[tuple(fullIndices[i])][1:-1] = (oneDimSliceDensityField[2:] - oneDimSliceDensityField[:-2]) / (2 * fieldSpacing[dim])

    # Rescale the field such that the maximum shift would move a point p times
    # the average nearest neighbor distance from its initial position
    # Compute average NN distance
    # kdTree = KDTree(points)
    # nnDistances, nnIndices = kdTree.query(points, 2)
    # avgNNDistance = np.mean(nnDistances[:,1])

    #plt.plot(densityField[150,150,:])
    #plt.show()

    directionalField = directionalField / np.max(np.abs(directionalField)) * p

    # plt.hist(np.abs(directionalField.flatten()), bins=30)
    # plt.yscale('log')
    # plt.show()

    newPoints = np.copy(points)
    # Determine which points as associated with which lattice points for the
    # course grained field.
    normalizedPoints = ((points - fieldCorner) / fieldSpacing).astype(np.int64)

    # Now we can add the directional field component to the desired axis for each
    # point
    for i in range(len(points)):
        newPoints[i,dim] += directionalField[tuple(normalizedPoints[i])]

    return newPoints

    # The unique indices of cells (or lattice points on our course grained field)
    # that contain points
    occupiedCells = np.unique(normalizedPoints, axis=0)

    # TODO: This part of the function is the most computationally expensive
    # Maybe there is a better way to get this info?
    # partitionedPoints = np.zeros_like(densityField, dtype=list)
    # for ind in tqdm(occupiedCells):
    #     partitionedPoints[tuple(ind)] = np.where([np.sum((arr-ind)**2) == 0 for arr in normalizedPoints])[0]

    #print(fieldSpacing)

    # Now iterate over each of the lines we just identified, and perform the contraction
    for i in range(len(fullIndices)):
        oneDimSliceDensityField = densityField[tuple(fullIndices[i])][:,0]

        #print(oneDimSliceDensityField)
        # We will move points according to the derivative of the density field
        # nearby their location.
        directionalField = np.zeros_like(oneDimSliceDensityField)
        directionalField[1:-1] = (oneDimSliceDensityField[2:] - oneDimSliceDensityField[:-2]) / (2 * fieldSpacing[dim])

        # Now we have to decide which points are related to the values on this particular line
        associatedPointIndices = partitionedPoints[tuple(fullIndices[i])]

        # Instead of being empty, associatedPointIndices will have a value of 0 if
        # there are not points associated with this area... not really sure why...

        # Now adjust those points that we found in the larger field
        for j in range(len(directionalField)):
            if hasattr(associatedPointIndices[j][0], '__iter__'):
                newPoints[associatedPointIndices[j][0].astype(np.int64),dim] += directionalField[j]

    return newPoints
