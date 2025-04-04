import numpy as np
from scipy.spatial import KDTree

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
