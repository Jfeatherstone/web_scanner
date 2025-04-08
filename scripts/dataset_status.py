#!/usr/bin/env python3
import numpy as np

import argparse
import os
import pandas as pd

PROCESSED_EXTENSIONS = ['png', 'jpeg', 'jpg', 'tif', 'tiff']
RAW_EXTENSIONS = ['nef']

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='dataPath', type=str)
    parser.add_argument('--list-good', dest='listGood', action='store_true', default=False)
    parser.add_argument('--list-unprocessed', dest='listUnprocessed', action='store_true', default=False)

    args = parser.parse_args()

    assert not (args.listGood and args.listUnprocessed), \
            'Can\'t use both \'--list-good\' and \'--list-unprocessed\'!'

    # All files in the data path
    files = os.listdir(args.dataPath)
    # All directories in the data path
    dataFolders = np.sort([f for f in files if os.path.isdir(os.path.join(args.dataPath, f))])
    # The names of the datasets, ... (TODO: not sure why I actually need this)
    folderNames = [''.join(f.split('.')[:-1]).lower() if '.' in f else f for f in dataFolders]

    if not (args.listGood or args.listUnprocessed):
        print(f'Found {len(dataFolders)} directories in {args.dataPath}')


    fileTypes = []
    numFiles = []
    directoryTypes = []
    # For each folder, find what type of files are inside
    for f in dataFolders:
        dirFiles = os.listdir(os.path.join(args.dataPath, f))

        # Pretty simple file extension recognition, but...
        extensions = np.unique([f.split('.')[-1].lower() if '.' in f else 'dir' for f in dirFiles])

        fileTypes.append(extensions)
        numFiles.append(len(dirFiles))

        foundType = False
        # If we find .nef images, it is a raw directory
        for ext in RAW_EXTENSIONS:
            if ext in extensions:
                directoryTypes.append('raw')
                foundType = True
                break

        if foundType:
            continue

        # If we find .png/.jpg/.tiff images, it is a processed dir
        for ext in PROCESSED_EXTENSIONS:
            if ext in extensions:
                directoryTypes.append('processed')
                foundType = True
                break

        if foundType:
            continue

        # Otherwise, it is unknown
        directoryTypes.append('unknown')

    # List out the processed directories that don't have mask images
    maskPresent = ['']*len(directoryTypes)
    for i in range(len(dataFolders)):
        fullPath = os.path.join(args.dataPath, dataFolders[i])

        if directoryTypes[i] == 'processed':
            fileList = os.listdir(fullPath)
            fileNames = [''.join(f.split('.')[:-1]).lower() for f in fileList]
            maskPresent[i] = 'mask' in fileNames


    # If we just want the list of good datasets, we return that
    if args.listGood:
        goodFiles = [os.path.join(args.dataPath, d) for d in dataFolders[np.where(maskPresent)]]
        for f in goodFiles:
            print(f)

    elif args.listUnprocessed:
        # Find raw datasets that don't have a corresponding processed dataset
        rawFileNames = [dataFolders[i] for i in range(len(dataFolders)) if directoryTypes[i] == 'raw']
        processedFileNames = [dataFolders[i] for i in range(len(dataFolders)) if directoryTypes[i] == 'processed']

        processedExists = [False]*len(rawFileNames)

        for i in range(len(rawFileNames)):
            processedMatches = [rawFileNames[i] in p for p in processedFileNames]
            processedExists[i] = True in processedMatches

        needProcessingFiles = [os.path.join(args.dataPath, rawFileNames[i]) for i in range(len(rawFileNames)) if not processedExists[i]]

        for f in needProcessingFiles:
            print(f)
    else:

        # Print summary
        print('Dataset summary:')
        print(f'Path: {args.dataPath}')
        print(f'Raw datasets: {int(np.sum([1 for t in directoryTypes if t == "raw"]))}')
        print(f'Processed datasets: {int(np.sum([1 for t in directoryTypes if t == "processed"]))}')
        print('')


        data = {'Dataset': folderNames,
                'Type': directoryTypes,
                'File types': fileTypes,
                'Number of files': numFiles,
                'Mask?': maskPresent}

        df = pd.DataFrame(data=data)

        print(df.to_string())

