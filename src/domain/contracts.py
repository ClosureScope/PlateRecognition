"""Only the box validator needed by YOLO dataset records."""

CONTRACT_VERSION = "1.0.0"
Box = tuple[int, int, int, int]


def validate_box(box: Box, width: int | None = None, height: int | None = None):
    """Validate integer half-open boxes; upper edges may equal image dimensions."""
    if len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError("Box must contain four Python integers")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 and 0 <= y1 < y2):
        raise ValueError("Box must be nonempty and nonnegative")
    if (width is not None and x2 > width) or (height is not None and y2 > height):
        raise ValueError("Box exceeds image bounds")
