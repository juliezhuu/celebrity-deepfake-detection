"""Setup script for our celebrity-deepfake-detection."""

from setuptools import setup, find_packages

setup(
    name="celebrity-deepfake-detection",
    version="1.0.0",
    description="Celebrity deepfake detection using transfer learning with Vision Transformers",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Julie Zhu, Chris Breton, Julian Lu, Keenan J Hui, Sarvesh Miskin",
    url="https://github.com/juliezhuu/celebrity-deepfake-detection",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "transformers>=4.30.0",
        "accelerate>=0.20.0",
        "opencv-python>=4.8.0",
        "scikit-learn>=1.3.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.65.0",
        "Pillow>=9.5.0",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
)
