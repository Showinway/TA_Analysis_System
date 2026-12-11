"""Binary format regression tests; run with python -B test_ufs.py."""
import struct

import numpy as np

from ta_desktop.core.analysis import matrix_csv, read_matrix, read_ufs


def make_ufs(unit="ps", extra=None, times=(0., 1., 10.)):
    def text(value):
        value = value.encode()
        return struct.pack(">I", len(value)) + value
    def axis(label, unit, values):
        return text(label) + text(unit) + struct.pack(">I", len(values)) + np.asarray(values, dtype=">f8").tobytes()
    signal = np.array([[1., 2., 3.], [4., 5., 6.]])
    if extra is not None:
        signal = np.column_stack([signal, np.full(2, extra)])
    return (text("Version2") + axis("Wavelength", "nm", [500., 600.])
            + axis("Time", unit, times) + text("DA")
            + struct.pack(">III", 0, 2, signal.shape[1])
            + signal.astype(">f8").tobytes() + text("File info:"))


def run_check():
    data = read_ufs(make_ufs(), "test.UFS")
    np.testing.assert_array_equal(data.signal, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(data.time, [0, 1, 10])
    np.testing.assert_array_equal(read_matrix(matrix_csv(data)).signal, data.signal)
    padded = read_ufs(make_ufs("us", np.nan))
    assert padded.time_unit == "μs" and padded.signal.shape == (2, 3)
    np.testing.assert_array_equal(padded.time, data.time)
    invalid_pixel = make_ufs().replace(struct.pack(">d", 6.), struct.pack(">d", float("inf")), 1)
    assert np.isnan(read_ufs(invalid_pixel).signal[1, 2])
    reverse = read_ufs(make_ufs(times=(10., 1., 0.)))
    np.testing.assert_array_equal(reverse.signal[0], [3, 2, 1])
    for bad in (b"", make_ufs()[:-1], make_ufs(extra=5),
                make_ufs(unit="minutes"), make_ufs(times=(0., 0., 1.)),
                make_ufs().replace(b"Version2", b"Version9", 1)):
        try:
            read_ufs(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid UFS was accepted")
    print("UFS regression checks passed")


if __name__ == "__main__":
    run_check()
