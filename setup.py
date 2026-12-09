"""Map the single src directory to the stable public plate_recognition package."""

from setuptools import find_namespace_packages, setup

setup(
    packages=["plate_recognition"]
    + [
        f"plate_recognition.{name}"
        for name in find_namespace_packages("src", exclude=["*__pycache__*"])
    ],
    package_dir={"plate_recognition": "src"},
)
