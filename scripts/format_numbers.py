#!/usr/bin/env python3
"""
Script to batch rename files from some format like:
    XXX_0351.ext
    XXX_0353.ext
    XXX_0355.ext
    XXX_0360.ext
to:
    XXX_0001.ext
    XXX_0002.ext
    XXX_0003.ext
    XXX_0004.ext

The indexing can be adjusted (starting value and
number of digits) using command line arguments.
"""
import os
import numpy as np

import time

import argparse

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='directory', type=str, help='Path to directory to rename files in')
    parser.add_argument('-o', dest='offset', type=int, help='Offset to start the numbering with', default=0)
    parser.add_argument('-e', dest='extension', type=str, help='Extension (excluding \'.\') of files to rename', default='JPG')
    parser.add_argument('-z', dest='zeros', type=int, help='The number of zeros to format all of the numbers to', default=4)
    parser.add_argument('--dry', dest='dry', action='store_true', help='Whether to simply print the the files and the names they would be renamed to. No actual renaming will be done', default=False)
    parser.add_argument('--temp', dest='temp', type=str, help='The temporary directory to move the files to first.', default='/tmp/')


    args = parser.parse_args()

    directory = args.directory
    extension = args.extension
    delimiter = '_'
    offset = args.offset
    zeros = args.zeros

    files = np.sort([f for f in os.listdir(directory) if f[-len(extension):] == extension])
    numbers = [int(''.join(f.split('.')[:-1]).split(delimiter)[-1]) for f in files]
    newNumbers = dict(zip(numbers, np.arange(offset, offset+len(numbers))))

    #maxDigits = np.max([len(str(n)) for n in numbers])

    formattedNumbers = ['0'*(zeros - len(str(newNumbers[n]))) + str(newNumbers[n]) for n in numbers]
    formattedNames = [''.join(''.join(files[i].split('.')[:-1]).split(delimiter)[:-1]) + delimiter + formattedNumbers[i] + '.' + ''.join(files[i].split('.')[-1]) for i in range(len(files))]
   
    oldFullPathArr = [os.path.join(directory, f) for f in files]
    newFullPathArr = [os.path.join(directory, f) for f in formattedNames]

    assert len(oldFullPathArr) == len(newFullPathArr), f"Error: Number of names for old and new files is not equal! Files would be deleted if operation continues."

    assert len(np.unique(oldFullPathArr)) == len(np.unique(newFullPathArr)), f"Error: Number of unique names for old and new files is not equal! Files would be deleted if operation continues."

    # If any of the new names happen to overlap with the old ones
    # you will delete files. To avoid this, we first move all the
    # files to /tmp under names that are guaranteed to be unique, and
    # then move things back with their new names
    runTime = time.perf_counter()
    tempFileFullPathArr = [os.path.join(args.temp, f'{runTime}_{i}') for i in range(len(newFullPathArr))]
    
    if args.dry:
        print(f'Will rename {len(oldFullPathArr)} files.')

        for i in range(len(oldFullPathArr)):
            print(f'{oldFullPathArr[i]} -> {tempFileFullPathArr[i]} -> {newFullPathArr[i]}')

    else:
        # Move to temporary dir
        for i in range(len(oldFullPathArr)):
            os.rename(oldFullPathArr[i], tempFileFullPathArr[i])

        for i in range(len(oldFullPathArr)):
            os.rename(tempFileFullPathArr[i], newFullPathArr[i])
