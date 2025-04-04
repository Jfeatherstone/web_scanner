#!/usr/bin/env python3
"""
WIP!
"""
import numpy as np

import argparse
import os
import pandas as pd


POINT_CLOUD_FORMATS = ['npy', 'csv', 'pcd']

if __name__ == '__main__':  
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='dataPath', type=str)

    args = parser.parse_args()

    files = os.listdir(args.dataPath)
    dataFolders = np.sort([f for f in files if os.path.isdir(os.path.join(args.dataPath, f))])
    dataFiles = np.sort([f for f in files if f.split('.')[-1] in POINT_CLOUD_FORMATS])

    #print(f'Found {len(dataFolders)} directories in {args.dataPath}')

    # Try to find the dataset name from the point cloud file name
    # Assuming the point cloud is named something like:
    # <datset_name>_T<temp>.<extension>

    originalDatasetNames = ['_T'.join(f.split('_T')[:-1]) for f in dataFiles]
    temperatures = ['.'.join(f.split('_T')[-1].split('.')[:-1]) for f in dataFiles]

    uniqueDatasets = np.unique(originalDatasetNames)

    datasetGroups = {}
    for u in uniqueDatasets:
        if len(u) == 0:
            continue

        datasetGroups[u] = dataFiles[np.array([d == u for d in originalDatasetNames], dtype=bool)]
        
    for k,v in datasetGroups.items():
        print(f'|---{k}')

        for f in v:
            print(f'|    |---{f}')

#    for k,v in datasetGroups.items():
#        groupFolder = os.path.join(args.dataPath, k)
#
#        if os.path.exists(groupFolder):
#            os.makedirs(groupFolder)

#    fileTypes = []
#    numFiles = []
#    directoryTypes = []
#    # For each folder, find what type of files are inside
#    for f in dataFolders:
#        dirFiles = os.listdir(os.path.join(args.dataPath, f))
#
#        extensions = np.unique([f.split('.')[-1].lower() if '.' in f else 'dir' for f in dirFiles])
#
#        fileTypes.append(extensions)
#        numFiles.append(len(dirFiles))
#
#
#        # If we find .nef images, it is a raw directory
#        if 'nef' in extensions:
#            directoryTypes.append('raw')
#
#        # If we find .png/.jpg/.tiff images, it is a processed dir
#        elif 'png' in extensions or 'jpg' in extensions or 'tif' in extensions:
#            directoryTypes.append('processed')
#
#        else:
#            directoryTypes.append('unknown')
#
#    # List out the processed directories that don't have mask images
#    maskPresent = ['']*len(directoryTypes)
#    for i in range(len(dataFolders)):
#        fullPath = os.path.join(args.dataPath, dataFolders[i])
#
#        if directoryTypes[i] == 'processed':
#            fileList = os.listdir(fullPath)
#            fileNames = [''.join(f.split('.')[:-1]).lower() for f in fileList]
#            maskPresent[i] = 'mask' in fileNames
#
#
#    # Print summary
#    print('Dataset summary:')
#    print(f'Path: {args.dataPath}')
#    print(f'Raw datasets: {int(np.sum([1 for t in directoryTypes if t == "raw"]))}')
#    print(f'Processed datasets: {int(np.sum([1 for t in directoryTypes if t == "processed"]))}')
#    print('')
#
#
#    data = {'Dataset': folderNames,
#            'Type': directoryTypes,
#            'File types': fileTypes,
#            'Number of files': numFiles,
#            'Mask?': maskPresent}
#
#    df = pd.DataFrame(data=data)
#
#    print(df.to_string())

