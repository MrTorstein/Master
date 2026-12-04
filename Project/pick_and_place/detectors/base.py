#!/usr/bin/env python3

"""
Module containing abstract base class for detection methods
"""

from abc import ABC, abstractmethod


class ObjectDetector(ABC):
    """
    Common base for object detectors

    A detector should take a RGB-image and return:
        {"bbox": (x, y, w, h), "center": (cx, cy), ...}
        or None if object could not be found.
    """

    @abstractmethod
    def define_roi(self, image):
        """Set up region of interest in image"""
        raise NotImplementedError

    @abstractmethod
    def detect(self, image):
        """
        Detect object in image.

        Args:
            image: OpenCV RGB image

        Returns:
            dict or None
        """
        raise NotImplementedError
