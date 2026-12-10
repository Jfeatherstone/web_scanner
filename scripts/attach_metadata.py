import numpy as np
import pandas as pd

import argparse
import h5py
import sys

# These are the names of the attrs key or excel column header which should
# be matched up to each other to find the correct metadata entries.
H5_MATCHING_KEY = 'dataset'
METADATA_MATCHING_KEY = 'Dataset Name'

# Convert from description of size to the actual size. Of course this is
# specific to the camera I am using (Nikon D800E).
cameraSizes = {"Small": [3680, 2456],
              "Medium": [5520, 3680],
              "Large": [7360, 4912]}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='metadataPath', help='The path to the metadata spreadsheet from which information should \
                        be extracted.')
    
    parser.add_argument(dest='dataPath', help='The path to the h5 data file(s) to which information should be attached.', nargs='*')

    args = parser.parse_args()
    
    print(args.dataPath)

    # Load in the metadata
    try:
        dataframe = pd.read_excel(args.metadataPath)

    except:
        print(f'Error: Not able to load metadata file: {args.metadataPath}. \
              \nMake sure that this is a valid excel table with information about each trial')
        print('\n\n\n')
        sys.exit(0)

    print(f'Found metadata file with {len(dataframe)} rows.')

    # Load the h5 file
    for dataFile in args.dataPath:
        with h5py.File(dataFile, 'a') as f:
            # Find all datasets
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

            # Now datasets can be used to index f to get all available datasets
            # in this file.
            foundKey = False
            for d in datasets:
                if H5_MATCHING_KEY in dict(f[d].attrs).keys():
                    foundKey = True
                    h5Dataset = d
                    break

            if not foundKey:
                print(f'Error: provided data file has no attribute with which to match to metadata file! \
                      \nh5 file should have some dataset with the attribute \'{H5_MATCHING_KEY}\'.')
                print('\n\n\n')
                sys.exit(0)

            # Now we've found the value to match up
            h5Key = str(f[h5Dataset].attrs[H5_MATCHING_KEY])

            # See if we have matches either: h5Key found in part of an entry
            # for the metadata, or vice versa
            h5InMetadata = [h5Key in str(mKey) for mKey in dataframe[METADATA_MATCHING_KEY]]
            metadataInH5 = [str(mKey) in h5Key for mKey in dataframe[METADATA_MATCHING_KEY]]

            # Now take the OR of these two lists
            matchArr = np.array(metadataInH5, dtype=bool) | np.array(h5InMetadata, dtype=bool)

            matchIndices = np.where(matchArr)[0]

            # If we have no matches, then we raise an error
            if len(matchIndices) == 0:
                print(f'Error: No match for h5 key \'{h5Key}\' in metadata file {args.metadataPath}.')
                print('\n\n\n')
                sys.exit(0)

            # If we have more than 1 match, we don't know which one to take, so
            # we raise an error
            elif len(matchIndices) >= 2:
                print(f'Error: Multiple matches for h5 key \'{h5Key}\' in metadata file {args.metadataPath}:')
                for i in matchIndices:
                    print('     {dataframe[METADATA_MATCHING_KEY].iloc[i]}')
                print('\n\n\n')
                sys.exit(0)

            # At this point it can be assumed that we have found a single match

            # Now we create a dictionary from the columns and values

            # We use lowercase on all the keys
            metadataKeys = [str(h).lower() for h in dataframe.columns]

            # We also convert everything to strings, for example for the date,
            # which otherwise will be a date object from pandas

            # This removes any formatting from strings
            metadataValues = dataframe.iloc[matchIndices[0]].apply(lambda x : x.encode('ascii', errors='ignore').decode().strip() if type(x) is str else x)

            metadataDict = dict(zip(metadataKeys, metadataValues))

            # There are a few particular items that we want to edit a bit.

            # First, the information in the metadata column METADATA_MATCHING_KEY
            # and the information in the h5 attribute H5_MATCHING_KEY are the
            # same, so we should overwrite that
            metadataDict[H5_MATCHING_KEY] = metadataDict[METADATA_MATCHING_KEY.lower()] 
            del metadataDict[METADATA_MATCHING_KEY.lower()]

            # Sometimes an emtpy cell can get read as nan, whereas we want
            # just an empty string '' instead.
            for k in metadataDict.keys():
                metadataDict[k] = metadataDict[k] if metadataDict[k] != 'nan' else ''

            # Replace the name of the camera size (eg. "large") with the actual
            # resolution.
            metadataDict["image size"] = cameraSizes.get(metadataDict["image size"], [np.nan, np.nan])

            # Fix the date
            metadataDict["date"] = str(metadataDict["date"].date())

            print('\n')
            print('Found metadata for dataset! Attaching the following entries to all attributes in h5 file:')
            for k,v in metadataDict.items():
                print(f'{k}: {v}')

            # Now we update the attrs for each dataset in the h5 file with
            # this information.
            for d in datasets:
                f[d].attrs.update(metadataDict)
            print()

    print(f'Completed all {len(args.dataPath)} file(s)!')
    print('\n\n')

