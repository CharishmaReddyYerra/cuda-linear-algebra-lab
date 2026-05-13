from __future__ import annotations


def identity(size: int) -> list[list[float]]:
    return [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]


def matmul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    right_t = [list(column) for column in zip(*right)]
    return [[sum(a * b for a, b in zip(row, column)) for column in right_t] for row in left]


def gauss_jordan_inverse(matrix: list[list[float]]) -> list[list[float]]:
    size = len(matrix)
    augmented = [row[:] + unit for row, unit in zip(matrix, identity(size))]

    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("matrix is singular or numerically unstable")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [value - factor * base for value, base in zip(augmented[row], augmented[column])]

    return [row[size:] for row in augmented]


def max_identity_error(matrix: list[list[float]], inverse: list[list[float]]) -> float:
    product = matmul(matrix, inverse)
    error = 0.0
    for i, row in enumerate(product):
        for j, value in enumerate(row):
            expected = 1.0 if i == j else 0.0
            error = max(error, abs(value - expected))
    return error


def covariance_matrix(rows: list[list[float]], size: int) -> list[list[float]]:
    selected = [row[:size] for row in rows]
    means = [sum(column) / len(column) for column in zip(*selected)]
    centered = [[value - mean for value, mean in zip(row, means)] for row in selected]
    denominator = max(1, len(centered) - 1)
    matrix = []
    for i in range(size):
        matrix.append([])
        for j in range(size):
            matrix[i].append(sum(row[i] * row[j] for row in centered) / denominator)
        matrix[i][i] += 1e-6
    return matrix

