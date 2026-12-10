#!/bin/python3
# -*- coding: utf-8 -*-

import pycc
import cccorelib

from PyQt5 import QtCore, QtWidgets, QtGui

import numpy as np
from scipy.spatial import KDTree

from pathlib import Path
import os
import sys

import h5py

H5_EXTENSIONS = ['h5', 'hdf5']

pycc.InitQApplication()
cc = pycc.GetInstance()

class SaveOptionsDialog(QtWidgets.QDialog):

    def __init__(self, outputPath, existingDatasets, pointCloudObjects):
        super(SaveOptionsDialog, self).__init__()
        self.setWindowTitle('Spiderweb options')

        self.existingDatasets = existingDatasets
        self.pointCloudObjects = pointCloudObjects

        self.mainLayout = QtWidgets.QVBoxLayout() 
        self.headerLayout = QtWidgets.QVBoxLayout()
        self.footerLayout = QtWidgets.QHBoxLayout()

        self.fileLabel = QtWidgets.QLabel(f'Save file path: {outputPath}')
        self.headerLayout.addWidget(self.fileLabel)

        #self.datasetNameLayout = QtWidgets.QHBoxLayout()

        #self.datasetNameLabel = QtWidgets.QLabel('Base dataset name:')
        #self.datasetNameTextBox = QtWidgets.QLineEdit(self.dataName)

        #self.datasetNameLayout.addWidget(self.datasetNameLabel)
        #self.datasetNameLayout.addWidget(self.datasetNameTextBox)

        #self.headerLayout.addLayout(self.datasetNameLayout)

        self.mainOptionsLayout = QtWidgets.QHBoxLayout()

        self.tableLayout = QtWidgets.QVBoxLayout()

        self.dataLabel = QtWidgets.QLabel('Select the dataset(s) you would like to save to file:')

        self.dataTable = QtWidgets.QTableWidget()
        self.dataTable.setColumnCount(4)
        self.dataTable.setRowCount(len(self.pointCloudObjects) + len(self.existingDatasets))
        self.dataTable.setHorizontalHeaderLabels(["Save", "Point Cloud", "Points", "Saved Name"])

        self.dataTable.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustToContents)

        self.dataTable.setColumnWidth(0, 40)
        self.dataTable.setColumnWidth(2, 80)

        # Flag that only the third column (save name) is editable
        def flag(table, index):
            if index == 2:
                return QtCore.Qt.ItemIsEditable

        self.checkBoxes = []
        self.saveNameItems = []

        # None of the existing fields are editable
        for i in range(len(self.existingDatasets)):
            chkBoxItem = QtWidgets.QTableWidgetItem()
            chkBoxItem.setFlags(QtCore.Qt.ItemIsUserCheckable)# | QtCore.Qt.ItemIsEnabled)
            chkBoxItem.setCheckState(QtCore.Qt.Checked)
            self.dataTable.setItem(i, 0, chkBoxItem)

            fullNameItem = QtWidgets.QTableWidgetItem(f'{self.existingDatasets[i][0]} (existing)')
            fullNameItem.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            self.dataTable.setItem(i, 1, fullNameItem)

            pointsItem = QtWidgets.QTableWidgetItem(str(self.existingDatasets[i][1]))
            pointsItem.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            self.dataTable.setItem(i, 2, pointsItem)

            nameItem = QtWidgets.QTableWidgetItem(self.existingDatasets[i][0])
            nameItem.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            self.dataTable.setItem(i, 3, nameItem)

        # Add the dataset information, which the user can select from
        for i in range(len(self.pointCloudObjects)):
            index = i + len(self.existingDatasets)

            chkBoxItem = QtWidgets.QTableWidgetItem()
            chkBoxItem.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            chkBoxItem.setCheckState(QtCore.Qt.Unchecked)
            self.checkBoxes.append(chkBoxItem)
            self.dataTable.setItem(index, 0, chkBoxItem)

            # These two items are not editable
            fullNameItem = QtWidgets.QTableWidgetItem(self.pointCloudObjects[i].getName())
            fullNameItem.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            self.dataTable.setItem(index, 1, fullNameItem)

            pointsItem = QtWidgets.QTableWidgetItem(str(len(self.pointCloudObjects[i].points())))
            pointsItem.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            self.dataTable.setItem(index, 2, pointsItem)

            nameItem = QtWidgets.QTableWidgetItem(self.pointCloudObjects[i].getName().split('/')[-1])
            nameItem.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsEditable)
            self.saveNameItems.append(nameItem)
            self.dataTable.setItem(index, 3, nameItem)

        self.tableLayout.addWidget(self.dataLabel)
        self.tableLayout.addWidget(self.dataTable)

        self.mainOptionsLayout.addLayout(self.tableLayout)

        self.cancelButton = QtWidgets.QPushButton(text='Cancel')
        self.cancelButton.clicked.connect(self.cancel)
        self.loadButton = QtWidgets.QPushButton(text='Save')
        self.loadButton.clicked.connect(self.save)

        self.footerLayout.addWidget(self.cancelButton)
        self.footerLayout.addWidget(self.loadButton)

        self.mainLayout.addLayout(self.headerLayout)
        self.mainLayout.addLayout(self.mainOptionsLayout)
        self.mainLayout.addLayout(self.footerLayout)

        self.statusMessage = QtWidgets.QLabel('')
        self.mainLayout.addWidget(self.statusMessage)
        
        self.setLayout(self.mainLayout)

        self.selectedDatasets = []
        self.saveNames = []


    def cancel(self):
        self.selectedDatasets = []
        self.saveNames = []
        self.close()


    def save(self):
        # Get all of the selected datasets
        selectedRows = [i for i in range(len(self.checkBoxes)) if self.checkBoxes[i].checkState() == QtCore.Qt.CheckState.Checked]

        if len(selectedRows) == 0:
            self.statusMessage.setText('Please select at least one dataset')
            return

        self.saveNames = [self.saveNameItems[i].text() for i in selectedRows]
        self.selectedDatasets = [self.pointCloudObjects[i].getIndex() for i in selectedRows]

        #print(self.saveNames, self.selectedDatasets)

        if len(np.unique(self.saveNames)) != len(self.saveNames):
            self.statusMessage.setText('Please give a unique name to each dataset')
            return

        if 'raw' in self.saveNames:
            dialog = QtWidgets.QMessageBox()
            dialog.setText('Not allowed to overwrite the \'raw\' dataset!')
            dialog.exec()
            return

        # Give a warning if we are going to overwrite a dataset within
        # the file (except for the raw dataset, which we don't allow).
        existingNames = [ds[0] for ds in self.existingDatasets]
        duplicateNames = [newSaveName for newSaveName in self.saveNames if newSaveName in existingNames]

        if len(duplicateNames) > 0:
            dialog = QtWidgets.QMessageBox()
            dialog.setWindowTitle("Confirm overwrite")
            dialog.setText(f"New datasets have the same names as old ones; are you sure you would like to overwrite the following datasets:\n {duplicateNames}")
            dialog.setStandardButtons(QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
            dialog.setIcon(QtWidgets.QMessageBox.Question)
            button = dialog.exec()

            if button == QtWidgets.QMessageBox.No:
                return

        self.close()


if __name__ == '__main__':
    print('Saving point cloud(s) to hdf5 file')

    dbRoot = cc.dbRootObject()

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

    numObjects = len(dbObjects)
    print(f'Found {numObjects} objects in DB tree...')

    pointCloudObjects = [dbObjects[i] for i in range(numObjects) if type(dbObjects[i]) is pycc.ccPointCloud]

    print(f'... of which {len(pointCloudObjects)} are point clouds.')

    # Open a dialog to load the file
    filePath, selFilter = QtWidgets.QFileDialog.getSaveFileName(options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite)
    #filePath = 'test.h5'

    if len(filePath) > 0 and numObjects > 0:
        # Work with absolute path just in case
        filePath = os.path.abspath(filePath)

        if filePath.split('.')[-1] not in H5_EXTENSIONS:
            raise ValueError(f'File is not an hdf5 file!')

        # If the file doesn't exist, we don't have any existing datasets
        if not os.path.exists(filePath):
            existingDatasets = []
            numPoints = []

        else:
            # Otherwise we get basic information about them
            with h5py.File(filePath) as f:
                existingDatasets = list(f.keys())
                #f.visit(available_datasets.append)

                numPoints = [f[f'{k}/points'].shape[0] for k in existingDatasets]


        existingDatasets = list(zip(existingDatasets, numPoints))

        # Get the user to input which point clouds they want to save and
        # how to name them.
        saveOptionsDialog = SaveOptionsDialog(filePath, existingDatasets, pointCloudObjects)
        saveOptionsDialog.exec()

        saveNames = saveOptionsDialog.saveNames
        # This is a list of indices that index pointCloudObjects
        selectedDatasets = saveOptionsDialog.selectedDatasets

        selectedObjects = [pointCloudObjects[i] for i in selectedDatasets]

        # If the file doesn't exist, we simply create it.
        # Note that it will be missing the intensity data
        if not os.path.exists(filePath):
            with h5py.File(filePath) as f:
                for i in range(len(selectedDatasets)):
                    f.create_dataset(f'{saveNames[i]}/points', data=selectedObjects[i].points())

        else:
            # If the file does exist already, then we want to add the new
            # point clouds but copy over metadata from existing datasets
            # that are there.
            with h5py.File(filePath, 'a') as f:
                # Take metadata from the 'raw' dataset; in theory,
                # all datasets in the same file should be different versions
                # of the same point cloud, so they should have the same metadata.
                # And the 'raw' one should always be present.
                if 'raw' not in f.keys():
                    raise ValueError(f'Existing h5 file does not have expected structure. Aborting!')

                metadata = dict(f['raw/points'].attrs)

                # In order to copy the intensity values over from the raw
                # dataset, we need to match up points with their version
                # in the raw array. This is most efficiently done using
                # a KD-Tree.
                rawPoints = f['raw/points'][:]
                rawIntensities = f['raw/intensity'][:]

                rawKDTree = KDTree(rawPoints)

                for i in range(len(selectedDatasets)):
                    points = selectedObjects[i].points()

                    distances, indices = rawKDTree.query(points, 1)

                    # Only take exact matches
                    intensity = np.array([rawIntensities[indices[j]] if distances[j] < 1e-12 else np.nan for j in range(len(indices))], dtype=np.uint8)

                    # If any of the datasets exist already, we overwrite them
                    # (since we already showed a confirmation window about
                    # this).
                    keys = [f'{saveNames[i]}/points', f'{saveNames[i]}/intensity']
                    for key in keys:
                        if key in f.keys():
                            del f[key]

                    ds = f.create_dataset(f'{saveNames[i]}/points', data=np.float32(points))
                    ds.attrs.update(metadata)
                    ds = f.create_dataset(f'{saveNames[i]}/intensity', data=np.float32(intensity))
                    ds.attrs.update(metadata)

    cc.updateUI()
