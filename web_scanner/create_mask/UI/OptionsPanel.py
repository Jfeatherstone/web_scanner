import sys
import os

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

class OptionsPane(QtWidgets.QWidget):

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

        self.imageMaskTitle = QtWidgets.QLabel("Feature Locator")
        self.imageMaskTitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.imageMaskContainer.addWidget(self.imageMaskTitle)

        self.layout.addLayout(self.imageMaskContainer)

        self.setLayout(self.layout)
