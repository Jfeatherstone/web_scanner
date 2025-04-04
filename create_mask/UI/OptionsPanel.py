import sys
import os

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

class OptionsPane(QtWidgets.QWidget):

    currentDirectory = None

    def __init__(self, parent=None):
        super(OptionsPane, self).__init__(parent)

        self.layout = QtWidgets.QHBoxLayout()
        
        self.imageEditContainer = QtWidgets.QLabel("Image Edit Options")
        self.imageEditContainer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.imageEditContainer.setStyleSheet("""
                                           border: 1px solid black;
                                           background-color: #AAAAAA;
                                           """)
        self.layout.addWidget(self.imageEditContainer)
       
        # Add the various image manipulating items in a little visual container
        self.imageEffectContainer = QtWidgets.QLabel("Image effects")
        self.imageEffectContainer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.imageEffectContainer.setStyleSheet("""
                                           border: 1px solid black;
                                           background-color: #CCAAAA;
                                           """)
        

        self.layout.addWidget(self.imageEffectContainer)


        # Add the various image manipulating items in a little visual container
        self.imageMaskContainer = QtWidgets.QVBoxLayout()
        #self.imageMaskContainer.setStyleSheet("""
        #                                   border: 1px solid black;
        #                                   background-color: blue;
        #                                   """)

        self.imageMaskTitle = QtWidgets.QLabel("Mask Information")
        self.imageMaskTitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.imageMaskContainer.addWidget(self.imageMaskTitle)

        self.imageMaskPathHLayout = QtWidgets.QHBoxLayout()

        self.maskPathLnEdt = QtWidgets.QLineEdit("Mask path...")
        self.imageMaskPathHLayout.addWidget(self.maskPathLnEdt)

        # Button to change the default mask path
        self.pathSelectBtn = QtWidgets.QPushButton()
        self.pathSelectBtn.setIcon(QtGui.QIcon(':folder'))
        self.pathSelectBtn.clicked.connect(self.selectMaskPath)
        self.imageMaskPathHLayout.addWidget(self.pathSelectBtn)

        self.imageMaskContainer.addLayout(self.imageMaskPathHLayout)

        self.saveMaskBtn = QtWidgets.QPushButton("Save mask")
        self.saveMaskBtn.clicked.connect(self.saveMask)
        self.saveMaskBtn.setMaximumWidth(120)
        self.imageMaskContainer.addWidget(self.saveMaskBtn)

        self.layout.addLayout(self.imageMaskContainer)

        self.setLayout(self.layout)

    def saveMask(self):
        """
        """

    @QtCore.Slot(str)
    def setActiveFile(self, filePath):
        """
        This is the signal that will come from the file pane
        setting the default save location of the mask.
        """
        self.currentDirectory = '~/'

    def selectMaskPath(self):
        """
        """
        # Let the user select a save path
        saveFileName = QtWidgets.QFileDialog.getSaveFileName(self, 'Mask save file', self.currentDirectory)

