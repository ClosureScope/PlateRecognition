"""Ordinary plate vocabulary and hashing shared by final OCR rendering."""

import hashlib
from pathlib import Path

PROVINCES = "皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新"

LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
