#!/bin/python3
# -*- coding: utf-8 -*-

import pycc
import cccorelib

from PyQt5 import QtCore, QtWidgets, QtGui

import numpy as np

from pathlib import Path
import matplotlib as mpl
import os
import sys

import h5py

H5_EXTENSIONS = ['h5', 'hdf5']

AVAILABLE_CMAPS = list(mpl.colormaps.keys())

pycc.InitQApplication()
cc = pycc.GetInstance()

class OptionsDialog(QtWidgets.QDialog):

    def __init__(self, file, datasets):
        super(OptionsDialog, self).__init__()
        self.setWindowTitle('Spiderweb options')

        self.datasets = datasets
        # Get the name of the file
        self.file = file
        self.dataName = Path(self.file).stem

        self.mainLayout = QtWidgets.QVBoxLayout() 
        self.headerLayout = QtWidgets.QVBoxLayout()
        self.footerLayout = QtWidgets.QHBoxLayout()

        self.fileLabel = QtWidgets.QLabel(f'Loaded file: {self.file}')
        self.headerLayout.addWidget(self.fileLabel)

        self.datasetNameLayout = QtWidgets.QHBoxLayout()

        self.datasetNameLabel = QtWidgets.QLabel('Base dataset name:')
        self.datasetNameTextBox = QtWidgets.QLineEdit(self.dataName)

        self.datasetNameLayout.addWidget(self.datasetNameLabel)
        self.datasetNameLayout.addWidget(self.datasetNameTextBox)

        self.headerLayout.addLayout(self.datasetNameLayout)

        self.mainOptionsLayout = QtWidgets.QHBoxLayout()

        self.tableLayout = QtWidgets.QVBoxLayout()

        self.dataLabel = QtWidgets.QLabel('Select the dataset(s) you would like to load:')

        self.dataTable = QtWidgets.QTableWidget()
        self.dataTable.setColumnCount(5)
        self.dataTable.setRowCount(len(datasets))
        self.dataTable.setHorizontalHeaderLabels(["Load", "Dataset", "Points", "Colormap", "Downsample"])

        self.dataTable.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustToContents)

        self.dataTable.setColumnWidth(0, 40)
        self.dataTable.setColumnWidth(2, 80)
        self.dataTable.setColumnWidth(3, 120)
        self.dataTable.setColumnWidth(4, 100)

        self.checkBoxes = []
        self.colorComboBoxes = []
        self.downsampleFactorBoxes = []

        # Add the dataset information
        for i in range(len(datasets)):
            #self.dataTable.setItem(i, 0, QtWidgets.QTableWidgetItem(datasets[i][0]))
            #self.dataTable.setItem(i, 1, QtWidgets.QTableWidgetItem(str(datasets[i][1])))

            chkBoxItem = QtWidgets.QTableWidgetItem()
            chkBoxItem.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            chkBoxItem.setCheckState(QtCore.Qt.Unchecked)
            self.checkBoxes.append(chkBoxItem)
            self.dataTable.setItem(i, 0, chkBoxItem)

            # These two items are not editable
            fullNameItem = QtWidgets.QTableWidgetItem(datasets[i][0])
            fullNameItem.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            self.dataTable.setItem(i, 1, fullNameItem)

            pointsItem = QtWidgets.QTableWidgetItem(str(datasets[i][1]))
            pointsItem.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            self.dataTable.setItem(i, 2, pointsItem)

            colorItem = QtWidgets.QTableWidgetItem()
            colorItem.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsEditable)
            self.dataTable.setItem(i, 3, colorItem)

            colorComboBox = QtWidgets.QComboBox()
            colorComboBox.addItem('None')
            for cmap in AVAILABLE_CMAPS:
                colorComboBox.addItem(cmap)

            self.colorComboBoxes.append(colorComboBox)
            self.dataTable.setCellWidget(i, 3, colorComboBox)

            downsampleBox = QtWidgets.QTableWidgetItem('1')
            downsampleBox.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsEditable)
            self.dataTable.setItem(i, 4, downsampleBox)
            self.downsampleFactorBoxes.append(downsampleBox)


        self.tableLayout.addWidget(self.dataLabel)
        self.tableLayout.addWidget(self.dataTable)

        #self.downsampleLabel = QtWidgets.QLabel('Downsample:')
        #self.downsampleTextBox = QtWidgets.QLineEdit('')
        #self.downsampleTextBox.setMaxLength(5)

        #self.tableLayout.addWidget(self.downsampleLabel)
        #self.tableLayout.addWidget(self.downsampleTextBox)

        self.mainOptionsLayout.addLayout(self.tableLayout)

        self.cancelButton = QtWidgets.QPushButton(text='Cancel')
        self.cancelButton.clicked.connect(self.cancel)
        self.loadButton = QtWidgets.QPushButton(text='Load')
        self.loadButton.clicked.connect(self.load)

        self.footerLayout.addWidget(self.cancelButton)
        self.footerLayout.addWidget(self.loadButton)

        self.mainLayout.addLayout(self.headerLayout)
        self.mainLayout.addLayout(self.mainOptionsLayout)
        self.mainLayout.addLayout(self.footerLayout)

        self.statusMessage = QtWidgets.QLabel('')
        self.mainLayout.addWidget(self.statusMessage)
        
        self.setLayout(self.mainLayout)

        self.selectedDatasets = []
        self.colormaps = []
        self.dataName = []


    def cancel(self):
        self.selectedDatasets = []
        self.close()


    def load(self):
        # Get all of the selected datasets
        selectedRows = [i for i in range(len(self.checkBoxes)) if self.checkBoxes[i].checkState() == QtCore.Qt.CheckState.Checked]

        if len(selectedRows) == 0:
            self.statusMessage.setText('Please select at least one dataset')
            return

        self.selectedDatasets = [self.datasets[i][0] for i in selectedRows]
        self.dataName = self.datasetNameTextBox.text()
        self.colormaps = [self.colorComboBoxes[i].currentText() for i in selectedRows]

        self.dsFactors = [self.downsampleFactorBoxes[i].text() for i in selectedRows]

        try:
            self.dsFactors = [float(ds) for ds in self.dsFactors]
        except:
            self.statusMessage.setText('Invalid downsample factors entered')
            return
            

        self.close()


if __name__ == '__main__':
    print('Loading point from hdf5 file')

    # Open a dialog to load the file
    filePath, selFilter = QtWidgets.QFileDialog.getOpenFileName()

    # Work with absolute path just in case
    filePath = os.path.abspath(filePath)

    if filePath.split('.')[-1] not in H5_EXTENSIONS:
        raise ValueError(f'File is not an hdf5 file!')

    if not os.path.exists(filePath):
        raise ValueError(f'File does not exist!')

    print(f'Found file: {filePath}')

    # Before loading in the datasets, we just want their names and number
    # of points. We only care about top-level datasets.
    with h5py.File(filePath) as f:
        availableDatasets = list(f.keys())
        #f.visit(available_datasets.append)

        numPoints = [f[f'{k}/points'].shape[0] for k in availableDatasets]

    print(f'Found {len(availableDatasets)} datasets in file: {availableDatasets}')

    datasets = list(zip(availableDatasets, numPoints))

    optionsDialog = OptionsDialog(filePath, datasets)
    # This will wait until the dialog is closed
    optionsDialog.exec()

    selectedDatasets = optionsDialog.selectedDatasets
    name = optionsDialog.dataName
    colormaps = optionsDialog.colormaps
    dsFactors = optionsDialog.dsFactors

    if len(selectedDatasets) > 0:
        print(f'Loading {len(selectedDatasets)} datasets: {selectedDatasets}')

        with h5py.File(filePath) as f:
            pointArr = []
            intensityArr = []
            nameArr = []
            metadataArr = []

            for i in range(len(selectedDatasets)):
                points = f[f'{selectedDatasets[i]}/points'][:]
                intensity = f[f'{selectedDatasets[i]}/intensity'][:]
                metadata = dict(f[f'{selectedDatasets[i]}/points'].attrs)

                if dsFactors[i] > 1:
                    indices = np.random.choice(np.arange(len(points)), int(len(points) / dsFactors[i]), replace=False)

                    points = points[indices]
                    intensity = intensity[indices]

                # Points are stored as 32 bit floats so we don't need to
                # worry so much about shifting or anything
                pointArr.append(points)
                intensityArr.append(intensity)
                nameArr.append(f'{name}/{selectedDatasets[i]}')
                metadataArr.append(metadata)
    
    
        # Now we can create the CloudCompare PointCloud objects
        for i in range(len(pointArr)):
            pc = pycc.ccPointCloud(*pointArr[i].T)

            pc.setName(nameArr[i])

            if colormaps[i] != 'None':
                colormap = mpl.colormaps.get_cmap(colormaps[i])
                norm = mpl.colors.Normalize(vmin=np.nanmin(intensityArr[i]), vmax=np.nanmax(intensityArr[i]))

                colors = (colormap(norm(intensityArr[i])) * 255).astype(np.uint8)
                pc.setColors(colors)
                pc.showColors(True)

            else:
                pc.showColors(False)

            cc.addToDB(pc)

    cc.updateUI()
