import numpy as np
import matplotlib.pyplot as plt

from .octree import AdaptiveOctree

import robust_laplacian
import warnings
from tqdm import tqdm

from scipy.spatial import KDTree
import scipy.sparse.linalg as sla
from scipy import sparse

# Filter by neighbors
def calculateNumNeighbors(scatterPoints, neighborThreshold, maxNeighbors=None):
    """
    Calculate the number of neighbors (points within a certain distance) each
    point has.

    This can also be achieved by summing the rows of the adjacency matrix:

    ```
    adjMat = generateAdjMat(points, distance)
    numNeighbors = np.sum(adjMat, axis=0)
    ```

    but this requires few enough points that a full adjacency matrix can
    feasibly be computed.

    Parameters
    ----------
    scatterPoints : numpy.ndarray[N, d]
        Positions of N points in d-dimensional space.

    neighborThreshold : float
        The maximum distance between two points for which they will
        not be considered to be neighbors.

    maxNeighbors : int or None
        The upper limit of neighbors for points that we care about. If
        provided, points with more neighbors than this value will be
        ignored as the calculation is performed, providing a speed-up.
    """

    kdTree = KDTree(scatterPoints)
    numNeighbors = np.array([len(n) for n in kdTree.query_ball_point(scatterPoints, neighborThreshold)])

    return numNeighbors


def contractPoints(points,
                   referencePoints=None,
                   pointMasses=None,
                   attraction=1.0,
                   contraction=0.5,
                   repulsion=1.0,
                   iterations=1,
                   axisWeights=None,
                   tetherDistance=None,
                   tetherPoints=None,
                   subdivide=False,
                   maxPointsPerSubdivision=50000,
                   verbose=False,
                   debug=False):
    """
    Perform Laplacian contraction on a set of points, potentially in relation to
    a reference set of points (points that should attract other points but not
    move themselves).

    Parameters
    ----------
    points : numpy.ndarray[N,d]
        Collection of points in d-dimensions to be contracted.

    referencePoints : numpy.ndarray[M,d], optional
        Set of points that should be included in the contraction but not
        be allowed to move.

    pointMasses : numpy.ndarray[N], optional
        The mass of each point in the collection `points`, where a higher
        value means it moves less and affects others more, and vice
        versa. By default, all points are equal.

    attraction : float
        Coefficient for attraction strength, controlling how strongly
        points are attracted to their original position.

    contraction : float
        Coefficient for contraction strength, controlling how strongly
        points are attracted to other points.

    repulsion : float
        Coefficient for repulsion strength, controlling how strongly points
        are repulsed from other points, preventing clumping. Multiplicative
        with attraction.

        Scales non-linearly, as the inverse the values.

    iterations : int
        The number of times to repeat the contraction.

    axisWeights : numpy.ndarray[d], optional
        The weighting of the different axes for contraction. A higher value
        means that the dimension is contracted more.

        Not fully tested yet, but should work.

    tetherDistance : float, optional
        The maximum allowed distance from a point in the original set for the
        contracted points. If a point ends up being further away than this distance
        after contraction, the point will be projected towards the closest point until
        it is within this distance.

    tetherPoints : numpy.ndarray[N,d], optional
        Points to perform tethering process with respect to. If not provided,
        the original points are used.

        Useful if running contraction in multiple iterations, but you want
        the tethering points to remain the same throughout.

    subdivide : bool
        Whether to divide up the point cloud into separate regions and compute each
        contraction separately, to reduce memory/time cost.

        Subdivision is performed using an adaptive octree structure, which partitions
        the space into boxes and then splits boxes if there are too many points.
        For more information, see `AdaptiveOctree`.

    maxPointsPerSubdivision : int
        The maximum number of points in a subdivided region if splitting up the point
        cloud.

    verbose : bool
        Whether to print status information about contraction process.

    debug : bool
        Whether to plot debug information about contraction process.

    Returns
    -------
    contractedPoints : numpy.ndarray[N,d]

    """
    dim = np.shape(points)[-1]

    # 1e5 is arbtirary, but it really starts to slow down as you
    # get into the hundreds of thousands, so we show a warning
    if (len(points) > 1e5) and not subdivide:
        warnings.warn('Laplacian contraction called with more than 100000 points! It is recommended to run contraction on large datasets in subdivided batches. For automatic subdivision, use `subdivide=True` option.')

    # If requested, we split up the point cloud into boxes to reduce the
    # number of points we contract at one time
    if subdivide:
        # Create an octree structure that automatically splits
        # boxes if they have too many points
        octree = AdaptiveOctree(points, maxPointsPerBox=maxPointsPerSubdivision, debug=verbose)

        # Now apply the contraction individually to each box
        contractedPoints = np.zeros((0, dim))
        for i in tqdm(range(len(octree.boxes))) if verbose else range(len(octree.boxes)):
            boxPoints = octree.boxes[i].points
            # Arbitrary cutoff, but we can't have too low a value otherwise
            # we will get an error calculating the laplacian
            if len(boxPoints) < 50:
                contractedPoints = np.append(contractedPoints, boxPoints, axis=0)
                continue

            boxPointsContracted =  contractPoints(boxPoints, referencePoints, pointMasses,
                                                  attraction, contraction, repulsion,
                                                  iterations, axisWeights, tetherDistance, tetherPoints,
                                                  False, None, debug)

            contractedPoints = np.append(contractedPoints, boxPointsContracted, axis=0)

        # TODO: probably a good idea to try and mend the seems
        # between boxes a bit, but not sure a good way to do that
        # just yet
        return contractedPoints

    if hasattr(referencePoints, '__iter__'):
        allPoints = np.concatenate((points, referencePoints))

        # Apply the axis weighting if supplied
        if hasattr(axisWeights, '__iter__'):
            # Add a small epislon in case we set one weight to zero, ie.
            # don't want to contract that dimension at all.
            allPoints = allPoints / (1e-3 + axisWeights)

        # Compute the laplacian and mass matrix
        L, M = robust_laplacian.point_cloud_laplacian(allPoints)

        # We should only have positive attraction towards reference
        # points, and we should have slight negative attraction towards
        # regular points (to avoid clumping)
        if hasattr(pointMasses, '__iter__'):
            pointRepulsion = attraction * pointMasses
        else:
            pointRepulsion = attraction * np.ones(len(points)) * repulsion

        # Multiply the attraction of the reference points by a very large number so
        # they don't move from their original positions much
        referencePointAttraction = attraction * np.ones(len(referencePoints))*1e6
        pointContraction = contraction * 1e3 * np.sqrt(np.mean(M.diagonal())) * np.ones(len(points))
        referencePointContraction = contraction * 1e3 * np.sqrt(np.mean(M.diagonal())) * np.ones(len(referencePoints))

        # Define weight matrices
        WH = sparse.diags(np.concatenate((pointRepulsion, referencePointAttraction)))
        WL = sparse.diags(np.concatenate((pointContraction, referencePointContraction)))  # I * laplacian_weighting

    else:
        allPoints = points

        # Apply the axis weighting if supplied
        if hasattr(axisWeights, '__iter__'):
            # Add a small epislon in case we set one weight to zero, ie.
            # don't want to contract that dimension at all.
            allPoints = allPoints / (1e-3 + axisWeights)

        # Compute the laplacian and mass matrix
        L, M = robust_laplacian.point_cloud_laplacian(allPoints)

        attractionWeights = attraction * np.ones(M.shape[0])
        # This is weighted by the sqrt of the mean of the mass matrix, not really sure why, but :/
        contractionWeights = contraction * 1e3 * np.sqrt(np.mean(M.diagonal())) * np.ones(M.shape[0])

        # Define weight matrices
        WH = sparse.diags(attractionWeights)
        WL = sparse.diags(contractionWeights)  # I * laplacian_weighting

    A = sparse.vstack([L.dot(WL), WH]).tocsc()
    b = np.vstack([np.zeros((allPoints.shape[0], 3)), WH.dot(allPoints)])

    A_new = A.T @ A

    # Solve each dimension separately
    solvedAxes = [sla.spsolve(A_new, A.T @ b[:,i], permc_spec='COLAMD') for i in range(dim)]
    # If we are in 2D, just add back in the previous z dimension (no need to solve it since
    # we will throw it away eventually)
    if dim == 2:
        solvedAxes += [list(points[:,2])]
    ret = np.vstack(solvedAxes).T

    # Remove the reference points (if they are added)
    contractedPoints = ret[:len(points)]

    # Scale back, if we had axis weights
    if hasattr(axisWeights, '__iter__'):
        contractedPoints = contractedPoints * (axisWeights + 1e-3)

    if (np.isnan(contractedPoints)).all():
        #logging.warn('Matrix is exactly singular. Stopping Contraction.')
        return points

    # Now apply the tethering if desired.
    if tetherDistance is not None:
        # First, calculated the closest point in the old set
        # for each of the new points
        if not hasattr(tetherPoints, '__iter__'):
            tetherPoints = points

        oldKDTree = KDTree(tetherPoints)
        nnDistanceArr, nnIndexArr = oldKDTree.query(contractedPoints, k=1)

        # Find which points need to be moved closer
        badIndices = np.where(nnDistanceArr > tetherDistance)[0]

        # Now for each point that is too far away, we move it to be
        # the tetherDistance away from it's nearest neighbor.
        for i in badIndices:
            # Index of the closest original point
            j = nnIndexArr[i]

            # The distance we need to move is the nearest neighbor
            # distance minus the tether distance
            distanceToMove = nnDistanceArr[i] - tetherDistance

            # The direction to move is along the vector between the
            # two points
            dirVector = contractedPoints[i] - tetherPoints[j]
            dirVector = dirVector / np.sqrt(np.sum(dirVector**2))

            contractedPoints[i] = contractedPoints[i] - dirVector*distanceToMove

        if debug:
            bins = np.linspace(0, np.max(nnDistanceArr), 31)
            plt.hist(nnDistanceArr, bins=bins, alpha=0.7, label='Before tethering')

            nnDistanceArr, nnIndexArr = oldKDTree.query(contractedPoints, k=1)

            plt.hist(nnDistanceArr, bins=bins, alpha=0.7, label='After tethering')
            plt.axvline(tetherDistance, linestyle='--', c='black')
            plt.yscale('log')
            plt.xlabel('Distance to nearest original point')
            plt.ylabel('PDF')
            plt.legend()
            plt.show()

    # Recursive call if requested
    if iterations > 1:
        return contractPoints(contractedPoints, referencePoints, pointMasses,
                              attraction, contraction, repulsion,
                              iterations - 1, # One less iteration
                              axisWeights, tetherDistance, tetherPoints,
                              subdivide, maxPointsPerSubdivision, debug)

    return contractedPoints

def centerOfMassContract(points, neighborRadius=None, numNeighbors=None, strength=1., steps=1, distanceWeights=True, verbose=False, scaleRadius=False):
    """
    Contract a point cloud by moving each point towards the center of mass
    of it's nearest neighbors.

    Parameters
    ----------
    points : numpy.ndarray[N,d]
        The points to contract.

    neighborRadius : float
        The distance to look around each point to locate neighbors.

        By default is given in absolute units (what units the point
        cloud is given in) but can be given as a factor of the average
        nearest neighbor distance; see `scaleRadius` argument.

        Alternatively, you can provide a fixed number of neighbors for
        each point using the `numNeighbors` argument. If both are
        provided, `neighborRadius` will override `numNeighbors`.

    numNeighbors : int
        The number of neighbors to consider for each point.

        Alternatively, you can provide a distance within which points will be
        considered neighbors using the `neighborRadius` argument.
        If both are provided, `neighborRadius` will override `numNeighbors`.

    strength : float between 0 and 1
        The strength of the contraction at each step. A value of 0 means
        the points don't move at all, and a value of 1 means that each point
        becomes exactly the center of mass of its neighbors. Otherwise, scaling
        is linear between the original point and the CoM.

    steps : int
        The number of contraction steps to perform (ie. how many times to
        repeat the contraction process).

        Note that generally the computation time will increase at each step if you are
        finding neighbors through distance (ie. using `neighborRadius`), since
        the points will become more contracted and therefore there will be more
        neighbors to reference for each point.

    distanceWeights : bool
        Whether to use the distance from a neighbor to the current point
        as a weight when calculating the center of mass.

    scaleRadius : bool
        Whether to scale the provided value for `neighborRadius` by the average
        nearest neighbor distance of the point cloud.

    verbose : bool
        Whether to print debug information and use progress bars throughout
        the process.

    Returns
    -------
    contractedPoints : numpy.ndarray[N,d]
        The contracted point cloud (in the same order as the original points).
    """
    meanPoints = np.copy(points)

    # Make sure we have one of the two ways to decide neighbors
    if neighborRadius is None and numNeighbors is None:
        raise Exception('Either `neighborRadius` or `numNeighbors` must be provided!')

    # Note that we don't recompute the average nearest neighbor distance
    # after each contraction step; I think it is more intuitive to compute
    # it for the original cloud, and then use that value consistently
    if scaleRadius:
        # Compute average NN distance (of the *original* point cloud)
        kdTree = KDTree(points)
        nnDistances, nnIndices = kdTree.query(points, 2)
        avgNNDistance = np.mean(nnDistances[:,1])
        scaleFactor = avgNNDistance
    else:
        # Otherwise, we don't scale the distance at all
        scaleFactor = 1

    if verbose:
        print(f'Starting contraction of {len(meanPoints)} points...')

    for i in range(steps):
        kdTree = KDTree(meanPoints)
        if verbose:
            print(f'Constructed KD-Tree for iteration {i}')

        # This is the step that usually takes the longest, especially if your
        # neighbor radius is relatively large. Using a set number of neigbors
        # is usually much faster.
        if neighborRadius is not None:
            neighborsArr = kdTree.query_ball_tree(kdTree, neighborRadius*scaleFactor)
            # Compute the distance to each point if necessary
            if distanceWeights:
                neighborsDistances = [np.sqrt(np.sum((meanPoints[j] - meanPoints[neighborsArr[j]])**2, axis=-1)) for j in range(len(meanPoints))]
        else:
            neighborsDistances, neighborsArr = kdTree.query(meanPoints, numNeighbors)

        newPoints = np.zeros_like(meanPoints)

        if verbose:
            print(f'Identified neighboring points for iteration {i}')

        for j in tqdm(range(len(meanPoints))) if verbose else range(len(meanPoints)):
            # 1 / (1 + d) form of the weights
            # We have to add an epsilon to the max since if we have no surrounding
            # points, that value will be zero.
            weights = (1 / (1 + neighborsDistances[j] / (np.max(neighborsDistances[j]) + 1e-5))) if distanceWeights else None
            nearbyCOM = np.average(meanPoints[neighborsArr[j]], axis=0, weights=weights)
            newPoints[j] = meanPoints[j] + (nearbyCOM - meanPoints[j])*strength

        meanPoints = newPoints

    if verbose:
        print(f'Completed all iterations!\n')

    return meanPoints
