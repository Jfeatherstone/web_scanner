import matplotlib.pyplot as plt
import numpy as np

import open3d as o3d

import colour
import time
import itertools
from anytree import Node

"""
Most of the code in this class is copied from my skeletonization library,
so there might be extra features that seem unnecessary/overengineered.
"""

def isInsideBox(points, boxCorner, boxSize):
    """
    Find which points (from an array of points)
    are located inside of a box defined by the corner
    and size.

    Parameters
    ----------
    points : numpy.ndarray[N,d]

    boxCorner : nump.ndarray[d]

    boxSize : numpy.ndarray[d] or float

    Returns
    -------

    indicesInBox : numpy.ndarray[M]
        The indices of points that are located within the box.
    """
    if not hasattr(boxSize, '__iter__'):
        boxSize = np.repeat(boxSize, points.shape[-1])
        
    inDim = [np.array((points[:,i] >= boxCorner[i]) & (points[:,i] < boxCorner[i] + boxSize[i]), dtype=int) for i in range(points.shape[-1])]
    inBox = np.sum(inDim, axis=0) == points.shape[-1]

    return np.where(inBox)[0]
    

def partitionIntoBoxes(points, nBoxes, cubes=False, returnIndices=False):
    """
    Partition a set of points into boxes of equal size.

    Parameters
    ----------
    points : numpy.ndarray[N,d]
        Array of N points in d dimensions

    nBoxes : int
        Number of boxes to partition the space into; not necessarily the
        number of unique box identities returned, since only non-empty
        boxes will be returned.

    cubes : bool
        Whether to partition the space into isotropic volumes (True), or to
        allow the dimensions of the boxes to vary between dimensions (False).

    returnIndices : bool
        Whether to also return the indices (i,j,k...) of each box (True)
        or not (False).

    Returns
    -------
    boxSize : numpy.ndarray[d]
        Dimensions of the subdivided spaces.

    boxIdentities : numpy.ndarray[N]
        Identities of the box to which each point belongs to.
        Guaranteed to be continuous interger labels, ie. the
        total number of occupied boxes, M, is:

            `np.max(np.unique(boxIdentities)) + 1`

        and the existence of box `i` implies the existence
        of box `i-1` for i > 0.

    boxIndices : numpy.ndarray[M,d]
        Indices of each box; note that M != N in most
        cases.

        Only returned if `returnIndices=True`.

    """

    occupiedVolumeBounds = np.array(list(zip(np.min(points, axis=0), np.max(points, axis=0))))

    # Pad very slightly
    volumeSize = (occupiedVolumeBounds[:, 1] - occupiedVolumeBounds[:, 0])*1.01
    boxSize = volumeSize / nBoxes**(1/points.shape[-1])  # [x, y, z, ...]

    if cubes:
        # If we are partitioning into cubes, then we have to choose the dimension of the
        # side; we choose the finest dimension, because that seems reasonable.
        boxSize = np.repeat(np.min(boxSize), points.shape[-1])

    boxIdentities = np.floor((points - occupiedVolumeBounds[:, 0]) / boxSize).astype(np.int64)

    # Now change box identities from (i,j,k) to just i
    boxLabels = [tuple(t) for t in np.unique(boxIdentities, axis=0)]  # (i,j,k)
    # dictionary: {(i,j,k) : l}
    boxLabelConversion = dict(zip(boxLabels, np.arange(len(boxLabels))))
    linearBoxIdentities = np.array([boxLabelConversion[tuple(label)] for label in boxIdentities])  # l

    if returnIndices:
        # Upper left corner of the boxes
        # boxCorners = [tuple(occupiedVolumeBounds[:,0] + t*boxSize) for t in np.unique(boxIdentities, axis=0)]
        boxIndices = [tuple(t) for t in np.unique(boxIdentities, axis=0)]
        # Note that this conversion is slightly different than before since we
        # don't want the corner for each point, but for each box; see docstring
        boxCornersConversion = dict(zip(boxLabels, boxIndices))
        inverseLabelConversion = {v: k for k, v in boxLabelConversion.items()}
        linearBoxCorners = np.array([
                           boxCornersConversion[inverseLabelConversion[label]] for label in np.unique(linearBoxIdentities)
                           ])*boxSize + occupiedVolumeBounds[:, 0]

        return boxSize, linearBoxIdentities, linearBoxCorners

    return boxSize, linearBoxIdentities

def getBoxLines(corner, boxSize, basis=None):
    """
    Get the set of lines representing the edges of a box in 3D.

    Parameters
    ----------
    corner : numpy.ndarray[3]
        Position of the corner closest to the origin.

    boxSize : numpy.ndarray[3]
        The size of the box in each direction.

    basis : numpy.ndarray[3,3] or None
        Basis along which the box is aligned, or None for default
        Cartesian alignment.

    Returns
    -------
    lines : numpy.ndarray[12,2,3]
        Start and end points of each of the 12 lines
        that comprise the box edges.
    """
    dim = len(corner)

    if not hasattr(basis, '__iter__') and basis is None:
        # Cartesian basis (rows of the identity)
        basis = np.eye(dim)
    else:
        assert np.shape(basis)[0] == np.shape(basis)[1], f'Invalid basis provided (shape={np.shape(basis)}); should have shape ({dim},{dim})'

    # Unit cube (sorta, side lengths are actually 2)
    r = [-1, 1]
    directions = np.array(list(itertools.product(*[r for _ in range(dim)])))

    # Transform to given basis
    directions = np.array([np.dot(d, basis) for d in directions])

    # Choose only lines that have a magnitude of 2 (since we have a sorta unit cube),
    # removing diagonal lines.
    # For some godforsaken reason, using 64 bit floats will
    # identify two side lengths as different even though they are
    # the same (no idea why that's an issue here, it's not like I'm
    # using super tiny side lengths...) so we have to cast to 32 bit
    # floats.
    lines = np.array([c for c in itertools.combinations(directions, 2) if np.sqrt(np.sum((c[1]-c[0])**2)).astype(np.float32) == r[1]-r[0]])

    # Now account for corner and boxsize
    lines = [((c[0]+1)*boxSize/2 + corner, (c[1]+1)*boxSize/2 + corner) for c in lines]

    return np.array(lines)


class AdaptiveBox(Node):

    def __init__(self, boxCorner=None, boxSize=None, points=None, pointIndices=None, neighbors=None, parent=None, boxName=None):
        """
        A box that may contain points as a part of an octree.

        Parameters
        ---------
        boxCorner : numpy.ndarray[d]
            Coordinates of the "bottom left" corner of the
            box (however that is defined in your space).

        boxSize : numpy.ndarray[d]
            Extents of the box in each spatial direction.
            Does not necessarily have to be uniform.

        points : numpy.ndarray[N,d] or None
            Array of points that belong within this box.

            Will only add points that are properly contained
            within this box, meaning you can pass a full list
            of points and only the ones inside the box (as
            defined by boxCorner and boxSize) will be added.

        neighbors : list(Box) or None
            A list of boxes to be considered neighbors.
        """
        if boxName:
            self.boxName = boxName
        else:
            self.boxName = time.perf_counter()

        Node.__init__(self, self.boxName, parent)

        if hasattr(points, '__iter__'):
            self.points = np.array(points)
        else:
            self.points = np.array([], dtype=np.float64)

        if hasattr(pointIndices, '__iter__'):
            self.pointIndices = np.array(pointIndices, dtype=np.int64)
        else:
            self.pointIndices = None

        if hasattr(neighbors, '__iter__'):
            self.neighbors = list(neighbors)
        else:
            self.neighbors = []

        # If we are given a specific box corner, set that
        if hasattr(boxCorner, '__iter__'):
            self.boxCorner = boxCorner
        else:
            # Otherwise, we can calculate it from the data
            # (add a bit of padding)
            self.boxCorner = np.min(points, axis=0)

        self.dim = np.shape(self.points)[-1] if len(self.points) > 0 else len(self.boxCorner)

        # If we are given a specific size, set that
        if hasattr(boxSize, '__iter__'):
            self.boxSize = boxSize
        else:
            # Otherwise, calculate it from data
            self.boxSize = np.array([np.max(points[:,i]) - np.min(points[:,i]) for i in range(self.dim)])


    def __repr__(self):
        return f'Box: {self.boxName}\nCorner: {self.getBoxCorner()}\nPoints: {len(self.points)}'#\nDominant directions: {self.dominantDirections}'

    def getBoxCenter(self):
        """
        Return the geometric center of the box.
        """
        return self.boxCorner + self.boxSize/2

    def getBoxCorner(self):
        """
        Return the geometric corner of the box.
        """
        return self.boxCorner

    def getBoxSize(self):
        """
        Return the geometric size of the box.
        """
        return self.boxSize

    def getBoxDiagonal(self):
        """
        Return the diagonal length of the box.
        """
        return np.sqrt(np.sum((self.boxSize**2)))

    def getBoxCentroid(self):
        """
        Return the center of mass of all points included
        in the box.
        """
        if self.containsPoints():
            return np.mean(self.points, axis=0)

        return None

    def getBoxFaceCenters(self):
        r"""
        Return the center points for all
        \( 2 d \) faces of the box.
        """
        # Vectors normal to each face (with magnitude
        # equal to half of the box extent in that direction)
        faceDirections = np.concatenate([(self.boxSize[i]*np.eye(self.dim)[i]/2, -self.boxSize[i]*np.eye(self.dim)[i]/2) for i in range(self.dim)], axis=0)
        # Now add directions to the box center
        faceCenters = self.getBoxCenter() + faceDirections

        return faceCenters

    def containsPoints(self):
        """
        Whether or not the box contains points.
        """
        return len(self.points) > 0

    def getPoints(self):
        """
        """
        return self.points

    def getNumPoints(self):
        """
        """
        return len(self.points)

    def addPoints(self, points):
        """
        """
        self.points = np.concatenate((self.points, points), axis=0)

    def addNeighbors(self, neighbors):
        """

        """
        if hasattr(neighbors, '__iter__'):
            self.neighbors += [n for n in neighbors if n not in self.neighbors]
        else:
            self.neighbors += [neighbors]


    def shrink(self):
        """
        """
        newBounds = np.array([(np.min(self.points[:,i]), np.max(self.points[:,i])) for i in range(self.dim)])

        # Small padding
        self.boxSize = (newBounds[:,1] - newBounds[:,0])*(1 + 1e-3)
        self.boxCorner = newBounds[:,0] - self.boxSize*1e-3


    def divide(self, numBoxes):
        """

        """
        # Tiny amount of padding
        newBoxSize = (self.boxSize / 2)*(1+1e-3)

        # Compute the new corners of the boxes
        newCornerPoints = [self.getBoxCorner()[i] + np.arange(2)*newBoxSize[i] for i in range(self.dim)]
        newCorners = np.array(list(itertools.product(*newCornerPoints)))

        # Partition the points into each new box
        # First compute tuples like (x,y,z)
        newBoxMembership = np.int64(np.floor((self.points - self.getBoxCorner()) / newBoxSize))
        # Then flatten to integer indexing like i
        conversionDict = dict(zip([tuple(np.int64(t)) for t in np.round((newCorners - self.getBoxCorner())/newBoxSize)], np.arange(len(newCorners))))

        #try:
        newBoxMembership = np.array([conversionDict[tuple(m)] for m in newBoxMembership])
        #except Exception as e:
        #    print(conversionDict)
        #    print(newBoxMembership)
        #    raise Exception()

        # Now create the new boxes
        newBoxes = []
        for i in range(numBoxes):
            if len(newBoxMembership[newBoxMembership == i]) > 0:
                newBoxes.append(AdaptiveBox(newCorners[i], newBoxSize, self.points[newBoxMembership == i], self.pointIndices[newBoxMembership ==i],
                                            neighbors=self.neighbors, parent=self.parent, boxName=f'{self.boxName}_{i}'))

        return newBoxes


    def plot(self, ax=None, drawBounds=True, drawPoints=True, drawCentroid=True, drawMoments=False, drawFaceCenters=False, **kwargs):
        """
        """
        if not 'c' in kwargs:
            kwargs["c"] = 'tab:blue'

        if not ax:
            fig = plt.figure()
            ax = fig.add_subplot(projection='3d' if self.dim == 3 else None)

        if drawBounds:
            fig = plotBox(self.getBoxCorner(), self.getBoxSize(), ax=ax, alpha=.3, **kwargs)

        if drawPoints:
            plt.gca().scatter(*self.points.T, label=self.boxName, alpha=.15, **kwargs)

        if drawCentroid:
            plt.gca().scatter(*self.getBoxCentroid().T, c='tab:red', s=20)

        if drawFaceCenters:
            plt.gca().scatter(*self.getBoxFaceCenters().T, s=30)

        return plt.gcf()


class AdaptiveOctree():

    def __init__(self, points, nBoxes=1, minPointsPerBox=1, maxPointsPerBox=.05, equalBoxes=False, verbose=False, debug=False):
        """
        """
        self.points = points
        self.dim = np.shape(points)[-1]
        self.debug = debug

        if maxPointsPerBox < 1:
            maxPointsPerBox = int(len(points)*maxPointsPerBox)

        ################################
        # Partition Points Into Boxes
        ################################
        boxSize, boxMembership, boxCorners = partitionIntoBoxes(self.points, nBoxes, returnIndices=True)

        numFilledBoxes = int(np.max(boxMembership)) + 1

        self.boxes = []
        #rootBox = Box(np.zeros(np.shape(points)[-1]), )

        # Create the boxes
        for i in range(numFilledBoxes):
            pointIndices = np.where(boxMembership == i)[0]
            self.boxes.append(AdaptiveBox(boxCorners[i], boxSize, points[pointIndices], pointIndices, boxName=i))

        # Split any boxes with a large amount of points
        while True:

            # If we want equal-sized boxes, the splitting is quite easy.
            if equalBoxes:
                maxPoints = np.max([b.getNumPoints() for b in self.boxes])

                if maxPoints > maxPointsPerBox:
                    numSplitBoxes = 2**self.dim

                    newBoxes = []
                    for b in self.boxes:
                        newBoxes += b.divide(numSplitBoxes)

                    self.boxes = newBoxes
                    continue

                else:
                    break

            # Check if any box can be reduced without splitting
            # By setting the divide to 2^(d-1), this forces anisotropy along
            # the axis of the strongest moment of the set of points.
            # eg. split into 4 in 3D, or 2 in 2D
            #for i in range(len(self.boxes)):
            #    while True:
            #        dividedBoxes = self.boxes[i].divide(2**(self.dim-1))
            #        # If, after dividing the box, we only get one new box (with enough
            #        # points in it to be relevant), we just directly replace the old box.
            #        if len([b for b in dividedBoxes if b.getNumPoints() > minPointsPerBox]) == 1:
            #            self.boxes[i] = dividedBoxes[np.argmax([b.getNumPoints() for b in dividedBoxes])]
            #        else:
            #            break
            # Shrink every box
            for i in range(len(self.boxes)):
                self.boxes[i].shrink()

            # Find which boxes have too many points in them
            boxesToSplit = [i for i in range(len(self.boxes)) if self.boxes[i].getNumPoints() > maxPointsPerBox]
            if len(boxesToSplit) == 0:
                break

            # Add all of the boxes that don't need to be split to the new list
            newBoxes = [self.boxes[i] for i in range(len(self.boxes)) if i not in boxesToSplit]

            for i in boxesToSplit:
                # How many boxes to split into; 2^d is the most basic choice,
                # since it will result in 8 equal subvolumes in 3D or 4 equal
                # subareas in 2D
                # (otherwise, any choice here should be a power of 2)
                numSplitBoxes = 2**self.dim
                newBoxes += self.boxes[i].divide(numSplitBoxes)

            self.boxes = newBoxes

        # Get rid of empty boxes (or boxes with too few points)
        self.boxes = [b for b in self.boxes if b.getNumPoints() > minPointsPerBox]

        if self.debug:
            print(f'Partioned space into {len(self.boxes)} boxes, all of which contain points.')


    def plot(self,
             plotPoints: bool = True,
             plotBoxes: bool = True,
             backend: str = 'o3d',
             ax=None):
        """
        Plot the point cloud, skeleton, or other information.

        Parameters
        ----------
        plotPoints : bool
            Whether to plot the point cloud.

        backend : {'mpl', 'o3d'}
            Which plotting library to use: matplotlib (`'mpl'`) or
            Open3D (`'o3d'`).

            Open3D is recommended for larger point clouds, as it renders
            much faster than matplotlib.

        ax : matplotlib.pyplot.axis, optional
            The axis on which to plot the requested information, if
            using the matplotlib backend. If not provided, a new axis
            will be created.

        kwargs : kwargs
            Other keyword arguments specific to a given skeletonization
            subclass. See individual documentation on
            `_o3d_extra_plot_geometries()` or `_mpl_extra_plot_geometries()`
            for each subclass for more information.

        Returns
        -------
        fig : matplotlib.pyplot.figure
            Figure object, if using matplotlib backend.

        If using open3d, nothing will be returned.
        """
        # 2D plotting always uses matplotlib
        if self.dim == 2:

            if ax is None:
                fig = plt.figure()
                ax = fig.add_subplot()
            else:
                fig = plt.gcf()

            if plotPoints:
                ax.scatter(*self.points.T, alpha=0.05, c='tab:purple')

            return fig

        # For 3D we can choose between mpl and o3d
        elif self.dim == 3:

            if backend == 'mpl':
                if ax is None:
                    fig = plt.figure()
                    ax = fig.add_subplot(projection='3d')
                else:
                    fig = plt.gcf()

                if plotPoints:
                    ax.scatter(*self.points.T, alpha=0.05, c='tab:purple')

                return fig

            elif backend == 'o3d':
                geometry = []

                boxPoints = []

                if plotPoints:
                    for i in range(len(self.boxes)):
                        boxPointCloud = o3d.geometry.PointCloud()
                        boxPointCloud.points = o3d.utility.Vector3dVector(self.boxes[i].points)
                        boxPointCloud.paint_uniform_color(colour.Color(pick_for=i).rgb)

                        boxPoints.append(boxPointCloud)

                boxOutlines = []

                if plotBoxes:

                    for i in range(len(self.boxes)):
                        # 12 edges to a box in 3d, so 24 points needed to define them
                        # This isn't efficient in the sense it doesn't reuse corners as you
                        # could, but its such a small number of edges it shouldn't matter
                        allCornerPoints = getBoxLines(self.boxes[i].getBoxCorner(), self.boxes[i].getBoxSize()).reshape(24,3)

                        boxEdges = o3d.geometry.LineSet()
                        boxEdges.points = o3d.utility.Vector3dVector(allCornerPoints)
                        boxEdges.lines = o3d.utility.Vector2iVector([[i,i+1] for i in range(len(allCornerPoints))[::2]])
                        boxEdges.paint_uniform_color(colour.Color(pick_for=i).rgb)

                        boxOutlines.append(boxEdges)


                geometry = geometry + boxPoints + boxOutlines

                o3d.visualization.draw_geometries(geometry)

            else:
                print(f'Unrecognized backend ({backend}), please use either \'mpl\' or \'o3d\'.')


    def plotBox(self,
                index,
                plotPoints: bool = True,
                plotBoxes: bool = True,
                backend: str = 'o3d',
                ax=None):
        """
        Plot a single box or selection of boxes.

        Parameters
        ----------
        index : int or numpy.ndarray(int)
            Index or indices of box(es) to plot.

        plotPoints : bool
            Whether to plot the point cloud.

        backend : {'mpl', 'o3d'}
            Which plotting library to use: matplotlib (`'mpl'`) or
            Open3D (`'o3d'`).

            Open3D is recommended for larger point clouds, as it renders
            much faster than matplotlib.

        ax : matplotlib.pyplot.axis, optional
            The axis on which to plot the requested information, if
            using the matplotlib backend. If not provided, a new axis
            will be created.

        kwargs : kwargs
            Other keyword arguments specific to a given skeletonization
            subclass. See individual documentation on
            `_o3d_extra_plot_geometries()` or `_mpl_extra_plot_geometries()`
            for each subclass for more information.

        Returns
        -------
        fig : matplotlib.pyplot.figure
            Figure object, if using matplotlib backend.

        If using open3d, nothing will be returned.
        """
        # 2D plotting always uses matplotlib
        if self.dim == 2:
            raise Exception('Not implemented')

        # For 3D we can choose between mpl and o3d
        elif self.dim == 3:

            if backend == 'mpl':
                raise Exception('Not implemented')

            elif backend == 'o3d':
                geometry = []

                boxPoints = []

                if plotPoints:
                    for i in index if hasattr(index, '__iter__') else [index]:
                        boxPointCloud = o3d.geometry.PointCloud()
                        boxPointCloud.points = o3d.utility.Vector3dVector(self.boxes[i].points)
                        boxPointCloud.paint_uniform_color(colour.Color(pick_for=i).rgb)

                        boxPoints.append(boxPointCloud)

                boxOutlines = []

                if plotBoxes:

                    for i in index if hasattr(index, '__iter__') else [index]:
                        # 12 edges to a box in 3d, so 24 points needed to define them
                        # This isn't efficient in the sense it doesn't reuse corners as you
                        # could, but its such a small number of edges it shouldn't matter
                        allCornerPoints = getBoxLines(self.boxes[i].getBoxCorner(), self.boxes[i].getBoxSize()).reshape(24,3)

                        boxEdges = o3d.geometry.LineSet()
                        boxEdges.points = o3d.utility.Vector3dVector(allCornerPoints)
                        boxEdges.lines = o3d.utility.Vector2iVector([[i,i+1] for i in range(len(allCornerPoints))[::2]])
                        boxEdges.paint_uniform_color(colour.Color(pick_for=i).rgb)

                        boxOutlines.append(boxEdges)


                geometry = geometry + boxPoints + boxOutlines

                o3d.visualization.draw_geometries(geometry)

            else:
                print(f'Unrecognized backend ({backend}), please use either \'mpl\' or \'o3d\'.')


    def pairedOctree(self, otherPoints):
        """
        Generate an octree for another set of points with the exact same
        boxes as this one.
        """
        # Create the other octree with only a single box
        otherOctree = AdaptiveOctree(otherPoints, maxPointsPerBox=len(otherPoints)) 

        # Now copy the box information from this octree to the new one
        otherBoxes = []
        for i in range(len(self.boxes)):
            pointsInBox = isInsideBox(otherPoints, self.boxes[i].boxCorner, self.boxes[i].boxSize)
            otherBoxes.append(AdaptiveBox(self.boxes[i].boxCorner,
                                          self.boxes[i].boxSize,
                                          otherPoints[pointsInBox],
                                          pointsInBox,
                                          boxName=i))

        otherOctree.boxes = otherBoxes

        return otherOctree
