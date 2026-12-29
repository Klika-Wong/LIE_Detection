"""Bounded fallback for unreadable samples, independent of ML libraries."""

import warnings


def load_sample(read, index, size, skip_error):
    if not -size <= index < size:
        raise IndexError(index)
    if not skip_error:
        return read(index)

    for offset in range(size):
        candidate = (index + offset) % size
        try:
            sample = read(candidate)
        except MemoryError:
            raise
        except Exception as error:
            if offset + 1 == size:
                raise RuntimeError(f"None of the {size} samples could be loaded") from error
            continue
        if offset:
            warnings.warn(f"Skipped {offset} unreadable sample(s) starting at index {index}",
                          RuntimeWarning, stacklevel=2)
        return sample
