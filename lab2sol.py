import numpy as np
from matplotlib.image import imread
import matplotlib.pyplot as plt

# Task 1
def compute_eigen(A):
    vals, vecs = np.linalg.eig(A)
    return np.real(vals), np.real(vecs)

def verify_eigen(A, vals, vecs):
    err = 0
    for i in range(len(vals)):
        v = vecs[:, i]
        left = A @ v
        right = vals[i] * v
        cur = np.linalg.norm(left - right)
        if cur > err:
            err = cur
    print(f"[Task 1] Max verification error = {err:.3e}")
    return err < 1e-6

def demo_task1():
    print("Task 1")
    A = np.array([[4, 1, 2],
                  [1, 3, 0],
                  [2, 0, 1]], float)

    print("Matrix A:")
    print(A)

    vals, vecs = compute_eigen(A)
    print("\nEigenvalues:")
    print(vals)
    print("\nEigenvectors:")
    print(vecs)

    ok = verify_eigen(A, vals, vecs)
    print("Verification passed:", ok)
    print()


# Task 2
def load_image_gray(path):
    img = imread(path)
    print("Task 2")
    print("Original shape:", img.shape)

    if img.dtype != np.float32 and img.dtype != np.float64:
        img = img.astype(np.float64) / 255.0

    bw = img.mean(axis=2)
    print("Grayscale shape:", bw.shape)
    return img, bw

def pca_svd(bw):
    X = bw
    h, w = X.shape
    m = X.mean(axis=0)
    Xc = X - m

    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)

    var = (S**2) / (h - 1)
    var_total = var.sum()
    ratio = var / var_total
    cum = np.cumsum(ratio) * 100
    return U, S, Vt, m, ratio, cum

def reconstruct(U, S, Vt, m, k):
    Uk = U[:, :k]
    Sk = S[:k]
    Vtk = Vt[:k]
    Xc = (Uk * Sk) @ Vtk
    return Xc + m

def demo_task2(path="photo.jpg"):
    try:
        img, bw = load_image_gray(path)
    except:
        print("Image not found.")
        return

    plt.figure()
    plt.title("Grayscale")
    plt.imshow(bw, cmap="gray")
    plt.axis("off")

    U, S, Vt, m, ratio, cum = pca_svd(bw)
    k95 = np.argmax(cum >= 95) + 1
    print("Components for 95% variance:", k95)

    plt.figure()
    plt.plot(cum)
    plt.axhline(95, linestyle="--")
    plt.axvline(k95, linestyle="--")
    plt.title("Cumulative variance")
    plt.xlabel("Components")
    plt.ylabel("%")
    plt.grid(True)

    ks = [5, 15, 25, 75, 100, k95]

    plt.figure(figsize=(10, 6))
    for i, k in enumerate(ks, 1):
        R = reconstruct(U, S, Vt, m, k)
        R = np.clip(R, 0, 1)
        plt.subplot(2, 3, i)
        plt.imshow(R, cmap="gray")
        plt.title(f"{k} comps")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

# Task 3
def key_gen(n, seed=None):
    if seed is not None:
        np.random.seed(seed)
    K = np.random.randint(1, 256, (n, n)).astype(float)
    return K

def encrypt(msg, K):
    x = np.array([ord(c) for c in msg], float)
    vals, vecs = np.linalg.eig(K)
    D = np.diag(vals)
    Kd = vecs @ D @ np.linalg.inv(vecs)
    y = Kd @ x
    return y, vals, vecs

def decrypt(y, K):
    vals, vecs = np.linalg.eig(K)
    D_inv = np.diag(1 / vals)
    K_inv = vecs @ D_inv @ np.linalg.inv(vecs)
    x = K_inv @ y
    chars = [chr(int(round(a.real))) for a in x]
    return "".join(chars)

def demo_task3():
    print("Task 3")
    msg = "Hello, World!"
    print("Original:", msg)

    K = key_gen(len(msg), seed=7)
    enc, vals, vecs = encrypt(msg, K)

    print("\nEncrypted vector:")
    print(enc)

    dec = decrypt(enc, K)
    print("\nDecrypted:", dec)
    print("Success:", dec == msg)
    print()
# Main
if __name__ == "__main__":
    demo_task1()
    demo_task2("photo.jpg")
    demo_task3()
