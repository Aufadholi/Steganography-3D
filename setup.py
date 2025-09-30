from setuptools import setup, find_packages

setup(
    name="stegano-3d-model",
    version="1.0.0",
    description="Advanced 3D Steganography System for mesh models",
    author="TA1 Project",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0", 
        "trimesh>=3.15.0",
        "meshio>=5.3.0",
        "cryptography>=3.4.0",
        "reedsolo>=1.5.4",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.5.0",
        "tqdm>=4.62.0",
        "click>=8.0.0"
    ],
    entry_points={
        'console_scripts': [
            'stegano3d=src.cli:main',
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ]
)