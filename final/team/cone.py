"""Final v4 teammate cone-braking geometry on normalized image boxes."""


def cone_in_path(box):
    left, _, right, bottom = box
    overlap = min(right, .60) - max(left, .40)
    if overlap <= 0:
        return False
    if overlap < .20 * min(right - left, .20) and bottom < .64:
        return False
    return bottom >= .54 or (right - left >= .23 and bottom >= .44)
