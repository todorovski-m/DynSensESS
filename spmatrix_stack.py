from kvxopt import matrix, spmatrix


def hstack(A, B):
    ma, na = A.size
    mb, nb = B.size
    if ma != mb:
        raise ValueError("hstack error: row dimensions do not match")
    v = matrix([A.V, B.V])
    i = matrix([A.I, B.I])
    j = matrix([A.J, B.J + na])
    return spmatrix(v, i, j, (ma, na + nb))


def vstack(A, B):
    ma, na = A.size
    mb, nb = B.size
    if na != nb:
        raise ValueError("vstack error: column dimensions do not match")
    v = matrix([A.V, B.V])
    i = matrix([A.I, B.I + ma])
    j = matrix([A.J, B.J])
    return spmatrix(v, i, j, (ma + mb, na))


if __name__ == "__main__":
    A = spmatrix([1.0, 2.0, 3.0, 4.0], [0, 1, 0, 1], [0, 0, 1, 1], (2, 2))
    B = spmatrix([5.0, 6.0], [0, 1], [0, 0], (2, 1))
    C = spmatrix([7.0, 8.0], [0, 0], [0, 1], (1, 2))
    D = spmatrix([9.0], [0], [0], (1, 1))

    Z = vstack(hstack(A, B), hstack(C, D))

    print(f"A = \n{A}")
    print(f"B = \n{B}")
    print(f"C = \n{C}")
    print(f"D = \n{D}")

    print(f"Z = \n{Z}")
