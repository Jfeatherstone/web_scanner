Loading spiderweb data
----------------------

This page covers how you can load the spiderweb data generated from the previously-described experiment and subsequent analysis.

HDF5 Format
===========

By default, the data is stored in hdf5 files, since this allows for the inclusion of all metadata within the file itself, as well as compressing the point data.

TODO Describe the hdf5 formatting

Converting data format
======================

Tools are also provided to convert the hdf5-formatted data into more general types, for example, a `Point Cloud Data file (.pcd) <https://pointclouds.org/documentation/tutorials/pcd_file_format.html>`_ or a plain-text file (.txt, .csv, etc.). Note that these other formats can't easily include arbitrary metadata, so only the point cloud data will be included in the new file.

TODO
