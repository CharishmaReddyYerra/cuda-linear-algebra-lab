from cuda_linear_algebra_lab.linear_algebra import gauss_jordan_inverse, max_identity_error


def test_gauss_jordan_inverse_recovers_identity():
    matrix = [[4.0, 7.0], [2.0, 6.0]]
    inverse = gauss_jordan_inverse(matrix)
    assert max_identity_error(matrix, inverse) < 1e-9

