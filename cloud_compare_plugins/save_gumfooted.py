#!/bin/python3
# -*- coding: utf-8 -*-

import pycc
import cccorelib

from PyQt5 import QtCore, QtWidgets, QtGui

import numpy as np
from scipy.spatial import KDTree
from sklearn.cluster import DBSCAN

from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg

from pathlib import Path
import os
import sys

import h5py

H5_EXTENSIONS = ['h5', 'hdf5']

# This values pertain to the geometry of the experimental arena, used
# to find the absolute positions of the traps, as opposed to them being
# relative to the edge of the point cloud. If you do this experiment
# in a different geometry, you will need to change these.

# x direction is the direction where there are two posts (the short axis)
# y direction is the direction where there are three posts (the long axis)
postXSpacing = 105. # [mm]
postYSpacing = 81.64 # [mm]

postXOffset = 17.475 # [mm]
postYOffset = 18.365 # [mm]

postXSize = 5. # [mm]
postYSize = 8.2 # [mm]

arenaXSize = 140. # [mm]
arenaYSize = 200. # [mm]

arenaCenter = np.array([arenaXSize, arenaYSize]) / 2

# Based on the above values, we can calculate the center of each post in
# coordinates relative to the true corner of the arena.
postCenters = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]], dtype=np.float64) * np.array([postXSpacing, postYSpacing])
postCenters += np.array([postXOffset, postYOffset])

pycc.InitQApplication()
cc = pycc.GetInstance()


def linePlaneIntersection(lp1, lp2, pp, pn):
    """
    Parameters
    ---------
    lp1, lp2 : numpy.ndarray[3]
        Endpoints of the line segment

    pp : numpy.ndarray[3]
        Point on the plane.

    pn : numpy.ndarray[3]
        Normal vector for the plane.
    """
    # Direction of the line
    ln = lp2 - lp1
    dotProd = np.dot(pn, ln)

    # If the dot product is zero (approximately)
    # then they don't intersect.
    if np.abs(dotProd) <= 1e-6:
        return None

    w = lp1 - pp
    si = np.dot(-pn, w) / dotProd

    intersectionPoint = w + si * ln + pp

    return intersectionPoint


def extractGumfootedThreadIntersections(linePointsArr, minZ=0, zAxis=0):
    # Compute the point and normal for the plane of the floor
    planePoint = np.zeros(3)
    planePoint[zAxis] = minZ

    planeNormal = np.zeros(3)
    planeNormal[zAxis] = 1

    finalPoints = []

    for i in range(len(linePointsArr)):
        intersectionPoint = linePlaneIntersection(linePointsArr[i][0],
                                                  linePointsArr[i][1],
                                                  planePoint, planeNormal)

        if hasattr(intersectionPoint, '__iter__'):
            planarPoint = intersectionPoint[[i for i in range(3) if i != zAxis]]

            finalPoints.append(planarPoint)

    finalPoints = np.array(finalPoints)

    return finalPoints

    #return np.array(finalPoints) if len(finalPoints) > 0 else np.zeros((0,2))


class MplCanvas(FigureCanvasQTAgg):

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = fig.add_subplot(111)
        super().__init__(fig)


class GumfootedSaveDialog(QtWidgets.QDialog):

    def __init__(self, linePointsArr, pointCloudBounds, pointCloudObjects):
        super(GumfootedSaveDialog, self).__init__()
        self.setWindowTitle('Gumfooted thread options')

        self.linePointsArr = linePointsArr
        self.pointCloudBounds = pointCloudBounds
        self.pointCloudObjects = pointCloudObjects

        self.mainLayout = QtWidgets.QVBoxLayout() 
        self.headerLayout = QtWidgets.QHBoxLayout()
        self.footerLayout = QtWidgets.QHBoxLayout()

        self.fileLabel = QtWidgets.QLabel(f'Z-axis index:')
        self.headerLayout.addWidget(self.fileLabel)

        axisLabels = ['0', '1', '2']
        self.axisButtons = [QtWidgets.QRadioButton(axisLabels[i]) for i in range(len(axisLabels))]
        for i in range(len(axisLabels)):
            self.axisButtons[i].toggled.connect(self.updateVerticalAxis)
            self.headerLayout.addWidget(self.axisButtons[i])

        self.supportCloudLayout = QtWidgets.QHBoxLayout()
        
        self.supportCloudLabel = QtWidgets.QLabel('Supports point cloud (optional):')
        self.supportCloudLayout.addWidget(self.supportCloudLabel)

        # Set up the combo box for selecting the supports point cloud
        # (if desired)
        pointCloudNames = ['None'] + [pc.getName() for pc in self.pointCloudObjects]
        self.supportCloudMenu = QtWidgets.QComboBox()
        self.supportCloudMenu.addItems(pointCloudNames)

        self.supportCloudMenu.currentIndexChanged.connect(self.updateSupport)
        self.supportCloudLayout.addWidget(self.supportCloudMenu)
        self.supportCloudStatus = QtWidgets.QLabel('')

        self.plot = MplCanvas(self)

        self.metadataPathLayout = QtWidgets.QHBoxLayout()

        self.metadataPathLabel = QtWidgets.QLabel('Metadata file (optional):')
        self.metadataPathTextBox = QtWidgets.QLineEdit('')
        self.metadataBrowseButton = QtWidgets.QPushButton('Browse')
        self.metadataBrowseButton.clicked.connect(self.browse)

        self.metadataPathLayout.addWidget(self.metadataPathLabel)
        self.metadataPathLayout.addWidget(self.metadataPathTextBox)
        self.metadataPathLayout.addWidget(self.metadataBrowseButton)

        #self.headerLayout.addLayout(self.datasetNameLayout)

        self.cancelButton = QtWidgets.QPushButton(text='Cancel')
        self.cancelButton.clicked.connect(self.cancel)
        self.loadButton = QtWidgets.QPushButton(text='Save')
        self.loadButton.clicked.connect(self.save)

        self.footerLayout.addWidget(self.cancelButton)
        self.footerLayout.addWidget(self.loadButton)

        self.mainLayout.addLayout(self.headerLayout)
        self.mainLayout.addLayout(self.supportCloudLayout)
        self.mainLayout.addWidget(self.supportCloudStatus)
        self.mainLayout.addWidget(self.plot)
        self.mainLayout.addLayout(self.metadataPathLayout)
        self.mainLayout.addLayout(self.footerLayout)

        self.statusMessage = QtWidgets.QLabel('')
        self.mainLayout.addWidget(self.statusMessage)
        
        self.setLayout(self.mainLayout)

        # These are quantities we will need to create the plot and return
        # after we have finalized all of the settings.
        self.points = []
        self.finalPoints = []
        self.supportPoints = []
        self.metadataPath = None
        self.outputPath = None
        self.verticalAxis = 1
        self.offset = np.zeros(2)
        self.aligned = False
        self.scale = 1

        self.axisButtons[1].toggle()


    def updateSupport(self, index):
        """
        This function is called when we indicate that a point cloud represents
        the supports in the arena. We can use this information to orient the
        gumfooted threads relative to the entire arena, as opposed to the
        (somewhat arbitrary) edges of the point clouds
        """
        # index is the index of the option in the combo box.
        # An index of 0 means no support cloud was selected, so we are
        # done.
        if index == 0:
            self.supportPoints = []
            self.scale = 1
            self.aligned = False
            self.supportCloudStatus.setText('')
            self.updatePlot()
            return

        # Otherwise, we get the point cloud
        # the -1 comes from the fact that 'None' is added to the combo
        # box options
        supportPointCloud = self.pointCloudObjects[index-1]
        supportPoints = supportPointCloud.points()

        # We will only take points from the supports in a small window
        # towards the bottom, since the supports themselves could be slightly
        # askew or tilted. This fraction is chosen empirically.
        bottomFraction = 0.05

        zRange = [self.pointCloudBounds[0][self.verticalAxis], self.pointCloudBounds[1][self.verticalAxis]]
        maxZ = (zRange[1] - zRange[0]) * bottomFraction + zRange[0]

        bottomPointIndices = np.where(supportPoints[:,self.verticalAxis] <= maxZ)[0]

        # This is called "full" support points since we will eventually
        # take the average of each cluster, which we will call just support
        # points.
        fullSupportPoints = supportPoints[bottomPointIndices][:,[i for i in range(3) if i != self.verticalAxis]]

        #self.aligned = True
        #self.updatePlot()
        #return

        # Downsample if we have too many points, since otherwise we won't
        # be able to run the clustering algorithm
        MAX_POINTS = 10000
        if len(fullSupportPoints) > MAX_POINTS:
            fullSupportPoints = fullSupportPoints[np.random.choice(len(fullSupportPoints), size=MAX_POINTS, replace=False)]

        # Identify clusters so we can find the center of each support
        clustering = DBSCAN(eps=30, # Max distance in cluster in [mm]
                            min_samples=50).fit(fullSupportPoints)

        uniqueLabels = np.unique(clustering.labels_)

        self.supportPoints = np.array([np.mean(fullSupportPoints[clustering.labels_ == l], axis=0) for l in uniqueLabels])

        # As an initial guess, translate the center of the point cloud to
        # the center of the arena. This is useful because if we miss a set of
        # posts somehow, it should still lead us to fitting the correct
        # posts.

        planarBounds = self.pointCloudBounds[:,[i for i in range(3) if i != self.verticalAxis]]

        print(planarBounds)
        # Set the center of the point cloud to the origin
        self.offset = -planarBounds[0] - (planarBounds[1] - planarBounds[0]) / 2
        # Move the center of the point cloud to where the center of the
        # arena should be
        self.offset += arenaCenter

        self.supportPoints += self.offset

        # Now that we've adjusted the points relatively close to the 
        # geometrical placement of the posts, we use a KDTree to identify
        # which post corresponds to which position.
        supportKDTree = KDTree(postCenters)

        # Query the tree for the geometrically defined post centers
        _, nearestIndices = supportKDTree.query(self.supportPoints, 1)

        # If there are repeat indices, that means the posts are way off
        # from where we expect them, so we have to give an error.
        if len(np.unique(nearestIndices)) != len(nearestIndices):
            self.supportCloudStatus.setText('Error in aligning support posts')
            # Set the full point cloud here so it will show on the plot for
            # debugging
            self.supportPoints = fullSupportPoints + self.offset
            self.aligned = False
            self.updatePlot()
            return

        # Find the mean displacement and add it to the offset
        alignmentOffset = -np.mean(self.supportPoints - postCenters[nearestIndices], axis=0)

        self.supportPoints += alignmentOffset
        self.offset += alignmentOffset

        # Now, we can check for scale issues, ie. if the we need to scale
        # up or down the size of the point cloud to better fit the expected
        # post positions.
        # For this scaling, we have to make sure to only using the post
        # centers that we actually find.
        xScaleFactor = (np.max(postCenters[nearestIndices,0]) - np.min(postCenters[nearestIndices,0])) / (np.max(self.supportPoints[:,0]) - np.min(self.supportPoints[:,0]))
        yScaleFactor = (np.max(postCenters[nearestIndices,1]) - np.min(postCenters[nearestIndices,1])) / (np.max(self.supportPoints[:,1]) - np.min(self.supportPoints[:,1]))

        # Take the average of the two scale factors
        self.scale = (xScaleFactor + yScaleFactor) / 2
        print(f'Found scale factor {self.scale}.')

        # Apply the scale factor to the true support points

        self.supportPoints = (self.supportPoints - arenaCenter) * self.scale + arenaCenter

        self.supportCloudStatus.setText('Successfully aligned support posts')
        self.aligned = True
        self.updatePlot()


    def updateVerticalAxis(self):
        """
        Update the stored vertical axis because one of the radio buttons
        was pressed. Afterwards, we update the plot.
        """
        selectedAxis = int(self.sender().text())
        self.verticalAxis = selectedAxis

        self.updatePlot()


    def updatePlot(self):
        minZ = self.pointCloudBounds[0][self.verticalAxis]

        self.points = extractGumfootedThreadIntersections(self.linePointsArr, minZ, self.verticalAxis)

        self.plot.axes.cla()

        # Draw the point cloud boundary
        xyIndices = [i for i in range(3) if i != self.verticalAxis]
        boundaryPoints = np.array([[self.pointCloudBounds[0][xyIndices[0]], self.pointCloudBounds[0][xyIndices[1]]],
                                   [self.pointCloudBounds[1][xyIndices[0]], self.pointCloudBounds[0][xyIndices[1]]],
                                   [self.pointCloudBounds[1][xyIndices[0]], self.pointCloudBounds[1][xyIndices[1]]],
                                   [self.pointCloudBounds[0][xyIndices[0]], self.pointCloudBounds[1][xyIndices[1]]],
                                   ])

        # Draw the arena boundary if we have aligned the point cloud
        if self.aligned:
            xyIndices = [i for i in range(3) if i != self.verticalAxis]
            arenaBoundaryPoints = np.array([[0, 0],
                                           [arenaXSize, 0],
                                           [arenaXSize, arenaYSize],
                                           [0, arenaYSize],
                                           ])

            for i in range(4):
                self.plot.axes.plot([arenaBoundaryPoints[i][0], arenaBoundaryPoints[(i+1) % 4][0]],
                                    [arenaBoundaryPoints[i][1], arenaBoundaryPoints[(i+1) % 4][1]], c='black')

            self.plot.axes.scatter(*postCenters.T, label='Expected support positions')

            self.plot.axes.scatter(*self.supportPoints.T, label='True support positions')

            # Translate and scale
            self.points += self.offset
            self.points = (self.points - arenaCenter) * self.scale + arenaCenter

            # Translate and scale
            boundaryPoints += self.offset
            boundaryPoints = (boundaryPoints - arenaCenter) * self.scale + arenaCenter

        elif len(self.supportPoints) > 0:
            self.plot.axes.scatter(*postCenters.T, label='Expected support positions')
            self.plot.axes.scatter(*self.supportPoints.T, label='Debug support positions')

        for i in range(4):
            self.plot.axes.plot([boundaryPoints[i][0], boundaryPoints[(i+1) % 4][0]],
                                [boundaryPoints[i][1], boundaryPoints[(i+1) % 4][1]], '--', c='black')

        self.plot.axes.scatter(*self.points.T, label='Traps')

        self.plot.axes.set_xlabel('x')
        self.plot.axes.set_ylabel('y')
        self.plot.axes.set_aspect(1)
        self.plot.axes.set_title('Extracted gumfooted threads')
        self.plot.axes.legend(bbox_to_anchor=(1.0, 0.5))

        self.plot.draw()


    def browse(self):
        filePath, selFilter = QtWidgets.QFileDialog.getOpenFileName()
        print(Path(filePath).absolute())
        self.metadataPathTextBox.setText(str(Path(filePath).absolute()))


    def cancel(self):
        self.finalPoints = []
        self.supportPoints = []
        self.metadataPath = None
        self.outputPath = None
        self.verticalAxis = None
        self.aligned = False
        self.close()
        # TODO This causes the whole program to crash


    def save(self):
        self.finalPoints = self.points
        self.metadataPath = self.metadataPathTextBox.text()

        print(self.metadataPath)

        # Look into the metadata file to get the dataset name as a proposed
        # output file name
        if len(self.metadataPath) > 0 and self.metadataPath.split('.')[-1] not in H5_EXTENSIONS:
            self.statusMessage.setText('Selected metadata file is not an hdf5 file.')
            return

        if len(self.metadataPath) == 0:
            proposedName = 'gumfooted_threads.h5'

        else:
            with h5py.File(self.metadataPath) as f:
                # Find all datasets in the file
                keyList = list(f.keys())
                datasets = []

                while len(keyList) > 0:
                    # If we are in a group, add the subitems to the list
                    if type(f[keyList[0]]) == h5py._hl.group.Group:
                        keyList += [keyList[0] + '/' + newKey for newKey in f[keyList[0]].keys()]
                        keyList = keyList[1:]
                        continue

                    # Otherwise save the dataset name
                    datasets += [keyList[0]]
                    keyList = keyList[1:]

                metadata = dict(f[datasets[0]].attrs)

                proposedName = metadata["dataset"] + '_gumfooted_threads.h5'


        # Open a dialog to get the output file path
        # Even though the proposed name already has the extension, we have
        # to add it again for some reason...
        filePath, filters = QtWidgets.QFileDialog.getSaveFileName(self, 'Gumfooted threads output file', f'./{proposedName}.h5')

        if len(filePath) == 0:
            return

        self.outputPath = filePath

        self.close()


if __name__ == '__main__':
    print('Saving gumfooted threads to hdf5 file')

    dbRoot = cc.dbRootObject()

    numObjects = dbRoot.getChildCountRecursive()
    print(f'Found {numObjects} objects in DB tree...')

    # We need to create a list of all objects recursively, since otherwise
    # we won't find point clouds in groups (which happens when you load
    # a project).
    dbObjects = []
    keyList = [[i] for i in range(dbRoot.getChildrenNumber())]

    while len(keyList) > 0:
        currentObject = dbRoot.getChild(keyList[0][0])
        for i in range(len(keyList[0])-1):
            currentObject = currentObject.getChild(keyList[0][i+1])
       
        if type(currentObject) not in [pycc.ccPointCloud, pycc.ccPolyline]:
            keyList += [[*keyList[0], i] for i in range(currentObject.getChildrenNumber())]

        else:
            dbObjects += [currentObject]

        keyList = keyList[1:]

    print(dbObjects)

    # Grab all of the polylines, which will be the gumfooted threads.
    polylineIndices = [i for i in range(len(dbObjects)) if type(dbObjects[i]) is pycc.ccPolyline]

    print(f'... of which {len(polylineIndices)} are poly lines...')

    if len(polylineIndices) == 0:
        raise ValueError('No polylines in DB tree')

    polylines = [dbObjects[i] for i in polylineIndices]

    linePointsArr = [(l.getPoint(0), l.getPoint(1)) for l in polylines]
    # Convert from pycc type to numpy
    linePointsArr = np.array([[[p[0], p[1], p[2]] for p in pair] for pair in linePointsArr])

    # Grab all of the point clouds, to infer the size of the enclosure
    pointCloudIndices = [i for i in range(len(dbObjects)) if type(dbObjects[i]) is pycc.ccPointCloud]
    print(f'... and {len(pointCloudIndices)} are point clouds.')

    allBoundsArr = np.zeros((len(pointCloudIndices), 2, 3))

    for i in range(len(pointCloudIndices)):
        points = dbObjects[pointCloudIndices[i]].points()

        allBoundsArr[i,0] = np.min(points, axis=0)
        allBoundsArr[i,1] = np.max(points, axis=0)

    # Now get the absolute bounds
    boundsArr = np.zeros((2, 3))

    boundsArr[0] = np.min(allBoundsArr[:,0], axis=0)
    boundsArr[1] = np.max(allBoundsArr[:,1], axis=0)

    # We also will pass the actual point cloud objects to the dialog as
    # well so that we can select the supports point cloud if desired. This
    # allows us to find the absolute position of the traps, since the
    # supports have a fixed geometry.
    pointCloudObjects = [dbObjects[i] for i in pointCloudIndices]

    dialog = GumfootedSaveDialog(linePointsArr, boundsArr, pointCloudObjects)
    dialog.exec()

    outputPath = dialog.outputPath
    metadataPath = dialog.metadataPath
    pointsArr = dialog.finalPoints
    verticalAxis = dialog.verticalAxis
    aligned = dialog.aligned
    supportPoints = dialog.supportPoints
    offset = dialog.offset
    scale = dialog.scale

    if hasattr(outputPath, '__iter__'):

        # Grab metadata from the old file if present
        if hasattr(metadataPath, '__iter__'):
            with h5py.File(metadataPath) as f:
                # Find all datasets in the file
                keyList = list(f.keys())
                datasets = []

                while len(keyList) > 0:
                    # If we are in a group, add the subitems to the list
                    if type(f[keyList[0]]) == h5py._hl.group.Group:
                        keyList += [keyList[0] + '/' + newKey for newKey in f[keyList[0]].keys()]
                        keyList = keyList[1:]
                        continue

                    # Otherwise save the dataset name
                    datasets += [keyList[0]]
                    keyList = keyList[1:]

                metadata = dict(f[datasets[0]].attrs)

        else:
            metadata = {}

        metadata["point_cloud_region"] = boundsArr
        metadata["arena_region"] = np.array([[0, arenaXSize], [0, arenaYSize]])
        metadata["vertical_axis"] = verticalAxis
        metadata["aligned"] = aligned
        metadata["support_points"] = supportPoints
        metadata["offset"] = offset
        metadata["scale"] = scale

        # Create the new file and write the data
        with h5py.File(outputPath, 'w') as f:
            ds = f.create_dataset('gumfooted_threads', data=pointsArr)

            ds.attrs.update(metadata)

    cc.updateUI()
