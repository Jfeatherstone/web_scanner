import setuptools

with open('README.md') as file:
        long_description = file.read()

setuptools.setup(
    name='web_scanner',
    packages=setuptools.find_packages(),
    description='Code and analysis for three-dimensional spiderweb scanning.',
    long_description=long_description,
    author='Jack Featherstone',
    author_email='jack.featherstone@proton.me',
    url='http://www.github.com/jfeatherstone/web_scanner',
    install_requires=['scipy', 'numpy', 'matplotlib', 'scikit-image', 'Pillow', 'open3d', 'colour', 'opencv-python', 'numba', 'robust_laplacian', 'anytree', 'tqdm'],
    license='MIT',
    classifiers=[
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Operating System :: OS Independent',
        'Topic :: Scientific/Engineering :: Mathematics',
        'Intended Audience :: Science/Research'
    ]
)
