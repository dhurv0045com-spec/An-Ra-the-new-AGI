from experiments.v94 import scaling


def test_arm_contracts():
    assert scaling.ARMS == ("base", "balance", "digits", "combo", "cosine", "init")
    assert scaling._base_arm("base") == "byte_value"
    assert scaling._base_arm("cosine") == "byte_value"


def test_exposure_shape():
    a, b = scaling.exposure(1, 0, "base")
    assert a > b > 0
