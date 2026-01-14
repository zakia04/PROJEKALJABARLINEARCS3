import numpy as np
from PIL import Image
import os
import time
import math

# Global parameters
ALPHA = 0.005
print(f"Global parameter ALPHA = {ALPHA}")

def load_image(given_image):
    print("load_image start---")
    image_path = given_image
    print(f"Input image path: {image_path}")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"ERROR: {image_path} not found!")
    
    print(f"Loading {image_path}...")
    img = Image.open(image_path)
    print(f"Original image mode: {img.mode}")
    print(f"Original image size: {img.size}")
    print(f"Original image format: {img.format}")
    
    if img.mode != 'RGB':
        print(f"Converting from {img.mode} to RGB")
        img2 = img.convert('RGB')
    else:
        img2 = img
    
    img_array = np.array(img2)
    print(f"Successfully loaded {given_image}!")
    print(f"Image array shape: {img_array.shape}")
    print(f"Image array dtype: {img_array.dtype}")
    print(f"Image array min value: {np.min(img_array)}")
    print(f"Image array max value: {np.max(img_array)}")
    print(f"Image array sample (top-left 3x3):\n{img_array[:3, :3]}")
    return img_array

def text_to_binary(text):
    """Convert text to binary"""
    print(f"text_to_binary input: '{text}'")
    print(f"Text length: {len(text)}")
    
    binary_str = format(len(text), '016b')
    print(f"Length binary (16 bits): {binary_str}")
    
    for i, char in enumerate(text):
        char_binary = format(ord(char), '08b')
        binary_str += char_binary
        print(f"Character {i}: '{char}' -> ASCII {ord(char)} -> binary {char_binary}")
    
    print(f"Final binary string: {binary_str}")
    print(f"Final binary string length: {len(binary_str)}")
    return binary_str

def binary_to_text(given_binary_str):
    """Convert binary back to text"""
    print(f"binary_to_text input binary: {given_binary_str}")
    print(f"binary_to_text input binary length: {len(given_binary_str)}")
    
    try:
        if len(given_binary_str) < 16:
            print("ERROR: Binary string too short")
            return "ERROR: Too short"
        
        length_bits = given_binary_str[:16]
        length = int(length_bits, 2)
        print(f"Length bits: {length_bits} -> length: {length}")
        
        text_bits = given_binary_str[16:16 + length * 8]
        print(f"Text bits: {text_bits}")
        print(f"Expected text bits length: {length * 8}, Actual: {len(text_bits)}")
        
        if len(text_bits) < length * 8:
            print("ERROR: Incomplete message")
            return "ERROR: Incomplete message"
        
        text = ''
        for i in range(0, length * 8, 8):
            byte = text_bits[i:i+8]
            char_code = int(byte, 2)
            char = chr(char_code)
            text += char
            print(f"Byte {i//8}: {byte} -> ASCII {char_code} -> character '{char}'")
        
        print(f"Final extracted text: '{text}'")
        return text
    except Exception as e:
        print(f"EXTRACTION_ERROR: {e}")
        return f"EXTRACTION_ERROR: {e}"

def embed_lsb(image, binary_data, channel=0):
    """Embed binary data using LSB"""
    print(f"embed_lsb - Channel: {channel}, Binary data length: {len(binary_data)}")
    print(f"Binary data: {binary_data}")
    print(f"Image shape: {image.shape}")
    print(f"Selected channel shape: {image[:, :, channel].shape}")
    
    flat_image = image[:, :, channel].flatten()
    print(f"Flat image shape: {flat_image.shape}")
    print(f"First 10 pixels before embedding: {flat_image[:10]}")
    
    for i in range(len(binary_data)):
        if i < len(flat_image):
            old_pixel = flat_image[i]
            new_pixel = (old_pixel & 0xFE) | int(binary_data[i])
            flat_image[i] = new_pixel
            if i < 5:  # Print first few modifications
                print(f"Pixel {i}: {old_pixel} -> {new_pixel} (bit {binary_data[i]})")
    
    print(f"First 10 pixels after embedding: {flat_image[:10]}")
    image[:, :, channel] = flat_image.reshape(image.shape[:2])
    return image

def extract_lsb(image, num_bits, channel=0):
    """Extract binary data from LSB"""
    print(f"extract_lsb - Channel: {channel}, Number of bits to extract: {num_bits}")
    print(f"Image shape: {image.shape}")
    
    flat_image = image[:, :, channel].flatten()
    print(f"Flat image shape: {flat_image.shape}")
    print(f"First 10 pixels for extraction: {flat_image[:10]}")
    
    binary_data = []
    
    for i in range(min(num_bits, len(flat_image))):
        bit = str(flat_image[i] & 1)
        binary_data.append(bit)
        if i < 5:  # Print first few extractions
            print(f"Pixel {i}: {flat_image[i]} -> LSB bit {bit}")
    
    result = ''.join(binary_data)
    print(f"Total extracted bits: {len(result)}")
    print(f"First 20 extracted bits: {result[:20]}")
    return result

# ====== PURE MATHEMATICAL FOUNDATIONS ======

def factorial(n):
    """Pure factorial implementation"""
    print(f"factorial({n})")
    result = 1
    for i in range(1, n + 1):
        result *= i
        print(f"  Step {i}: result = {result}")
    print(f"  Final factorial: {result}")
    return result

def binomial(n, k):
    """Binomial coefficient"""
    print(f"binomial(n={n}, k={k})")
    if k < 0 or k > n:
        print(f"  Invalid: k out of range, returning 0")
        return 0
    result = factorial(n) // (factorial(k) * factorial(n - k))
    print(f"  binomial({n}, {k}) = {result}")
    return result

def matrix_multiply(A, B):
    """Pure matrix multiplication"""
    print(f"matrix_multiply:")
    print(f"  A: {A}")
    print(f"  B: {B}")
    
    m, n = len(A), len(A[0])
    p = len(B[0])
    print(f"  Dimensions: A[{m}x{n}] * B[{len(B)}x{p}]")
    
    result = [[0.0] * p for _ in range(m)]
    
    for i in range(m):
        for j in range(p):
            total = 0.0
            for k in range(n):
                total += A[i][k] * B[k][j]
                print(f"result[{i}][{j}] += A[{i}][{k}] * B[{k}][{j}] = {A[i][k]} * {B[k][j]} = {A[i][k] * B[k][j]}")
            result[i][j] = total
            print(f"  result[{i}][{j}] = {total}")
    
    print(f"  Final result: {result}")
    return result

def matrix_transpose(A):
    """Pure matrix transpose"""
    print(f"matrix_transpose:")
    print(f"  Input: {A}")
    m, n = len(A), len(A[0])
    result = [[A[j][i] for j in range(m)] for i in range(n)]
    print(f"  Output: {result}")
    return result

def matrix_trace(A):
    """Matrix trace"""
    print(f"matrix_trace:")
    print(f"  Input: {A}")
    trace = sum(A[i][i] for i in range(len(A)))
    print(f"  Trace: {trace}")
    return trace

def matrix_determinant_2x2(A):
    """Determinant of 2x2 matrix"""
    print(f"matrix_determinant_2x2:")
    print(f"  Matrix: {A}")
    det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    print(f"  Determinant: {A[0][0]}*{A[1][1]} - {A[0][1]}*{A[1][0]} = {det}")
    return det

def matrix_determinant_3x3(A):
    """Determinant of 3x3 matrix using Sarrus rule"""
    print(f"matrix_determinant_3x3:")
    print(f"  Matrix: {A}")
    
    det = (A[0][0] * A[1][1] * A[2][2] +
           A[0][1] * A[1][2] * A[2][0] +
           A[0][2] * A[1][0] * A[2][1] -
           A[0][2] * A[1][1] * A[2][0] -
           A[0][1] * A[1][0] * A[2][2] -
           A[0][0] * A[1][2] * A[2][1])
    
    print(f"  Sarrus rule:")
    print(f"    Positive terms: {A[0][0]}*{A[1][1]}*{A[2][2]} + {A[0][1]}*{A[1][2]}*{A[2][0]} + {A[0][2]}*{A[1][0]}*{A[2][1]}")
    print(f"    Negative terms: {A[0][2]}*{A[1][1]}*{A[2][0]} + {A[0][1]}*{A[1][0]}*{A[2][2]} + {A[0][0]}*{A[1][2]}*{A[2][1]}")
    print(f"  Determinant: {det}")
    return det

def matrix_minor(A, i, j):
    """Get minor matrix by removing row i and column j"""
    print(f"matrix_minor(A, i={i}, j={j}):")
    print(f"  Original matrix: {A}")
    n = len(A)
    result = [[A[x][y] for y in range(n) if y != j] for x in range(n) if x != i]
    print(f"  Minor matrix: {result}")
    return result

def matrix_determinant_nxn(A):
    """Pure determinant using Laplace expansion - O(n!) complexity"""
    print(f"matrix_determinant_nxn:")
    print(f"  Input matrix: {A}")
    n = len(A)
    print(f"  Matrix size: {n}x{n}")
    
    if n == 1:
        result = A[0][0]
        print(f"  1x1 determinant: {result}")
        return result
    elif n == 2:
        return matrix_determinant_2x2(A)
    elif n == 3:
        return matrix_determinant_3x3(A)
    else:
        print(f"  Laplace expansion along first row:")
        det = 0.0
        for j in range(n):
            minor = matrix_minor(A, 0, j)
            sign = 1 if j % 2 == 0 else -1
            cofactor = sign * A[0][j] * matrix_determinant_nxn(minor)
            det += cofactor
            print(f"    j={j}: sign={sign}, A[0][{j}]={A[0][j]}, cofactor={cofactor}, cumulative det={det}")
        print(f"  Final determinant: {det}")
        return det

def identity_matrix(n):
    """Create n x n identity matrix"""
    print(f"identity_matrix({n})")
    result = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    print(f"  Identity matrix: {result}")
    return result

def matrix_subtract(A, B):
    """Element-wise matrix subtraction"""
    print(f"matrix_subtract:")
    print(f"  A: {A}")
    print(f"  B: {B}")
    m, n = len(A), len(A[0])
    result = [[A[i][j] - B[i][j] for j in range(n)] for i in range(m)]
    print(f"  Result: {result}")
    return result

def matrix_scale(A, scalar):
    """Scale matrix by scalar"""
    print(f"matrix_scale:")
    print(f"  A: {A}")
    print(f"  Scalar: {scalar}")
    result = [[A[i][j] * scalar for j in range(len(A[0]))] for i in range(len(A))]
    print(f"  Result: {result}")
    return result

def vector_dot(u, v):
    """Dot product of two vectors"""
    print(f"vector_dot:")
    print(f"  u: {u}")
    print(f"  v: {v}")
    result = sum(u_i * v_i for u_i, v_i in zip(u, v))
    print(f"  Dot product: {result}")
    return result

def vector_norm(v):
    """Euclidean norm of a vector"""
    print(f"vector_norm:")
    print(f"  v: {v}")
    result = math.sqrt(sum(x * x for x in v))
    print(f"  Norm: {result}")
    return result

def vector_normalize(v):
    """Normalize a vector"""
    print(f"vector_normalize:")
    print(f"  v: {v}")
    norm = vector_norm(v)
    if norm < 1e-15:
        print(f"  Norm too small, returning original vector")
        return v
    result = [x / norm for x in v]
    print(f"  Normalized vector: {result}")
    return result

def vector_cross(u, v):
    """Cross product of two 3D vectors"""
    print(f"vector_cross:")
    print(f"  u: {u}")
    print(f"  v: {v}")
    result = [u[1]*v[2] - u[2]*v[1],
              u[2]*v[0] - u[0]*v[2],
              u[0]*v[1] - u[1]*v[0]]
    print(f"  Cross product: {result}")
    return result

def matrix_cofactor(A, i, j):
    """Cofactor of matrix at position (i,j)"""
    print(f"matrix_cofactor(A, i={i}, j={j}):")
    print(f"  Matrix: {A}")
    minor = matrix_minor(A, i, j)
    sign = 1 if (i + j) % 2 == 0 else -1
    cofactor = sign * matrix_determinant_nxn(minor)
    print(f"  Sign: {sign}, Minor determinant: {matrix_determinant_nxn(minor)}, Cofactor: {cofactor}")
    return cofactor

def matrix_adjugate(A):
    """Adjugate matrix (transpose of cofactor matrix)"""
    print(f"matrix_adjugate:")
    print(f"  Input: {A}")
    n = len(A)
    adj = [[0.0] * n for _ in range(n)]
    
    for i in range(n):
        for j in range(n):
            adj[j][i] = matrix_cofactor(A, i, j)
            print(f"  adj[{j}][{i}] = cofactor(A, {i}, {j}) = {adj[j][i]}")
    
    print(f"  Adjugate matrix: {adj}")
    return adj

def matrix_inverse_2x2(A):
    """Inverse of 2x2 matrix using explicit formula"""
    print(f"matrix_inverse_2x2:")
    print(f"  Input: {A}")
    det = matrix_determinant_2x2(A)
    print(f"  Determinant: {det}")
    
    if abs(det) < 1e-15:
        print("  Matrix is singular, no inverse exists")
        return None
    
    result = [[A[1][1]/det, -A[0][1]/det],
              [-A[1][0]/det, A[0][0]/det]]
    print(f"  Inverse: {result}")
    return result

def matrix_inverse_3x3(A):
    """Inverse of 3x3 matrix using explicit formula"""
    print(f"matrix_inverse_3x3:")
    print(f"  Input: {A}")
    det = matrix_determinant_3x3(A)
    print(f"  Determinant: {det}")
    
    if abs(det) < 1e-15:
        print("  Matrix is singular, no inverse exists")
        return None
    
    a, b, c = A[0]
    d, e, f = A[1]
    g, h, i = A[2]
    
    print(f"  Elements: a={a}, b={b}, c={c}, d={d}, e={e}, f={f}, g={g}, h={h}, i={i}")
    
    inv = [[0.0] * 3 for _ in range(3)]
    
    inv[0][0] = (e*i - f*h) / det
    inv[0][1] = (c*h - b*i) / det
    inv[0][2] = (b*f - c*e) / det
    inv[1][0] = (f*g - d*i) / det
    inv[1][1] = (a*i - c*g) / det
    inv[1][2] = (c*d - a*f) / det
    inv[2][0] = (d*h - e*g) / det
    inv[2][1] = (b*g - a*h) / det
    inv[2][2] = (a*e - b*d) / det
    
    print(f"  Inverse matrix: {inv}")
    return inv

# ====== PURE CHARACTERISTIC POLYNOMIAL ======

def elementary_symmetric_polynomials(eigenvalues, k):
    """k-th elementary symmetric polynomial of eigenvalues"""
    print(f"elementary_symmetric_polynomials:")
    print(f"  Eigenvalues: {eigenvalues}")
    print(f"  k: {k}")
    n = len(eigenvalues)
    if k == 0:
        print("  k=0, returning 1")
        return 1
    if k > n:
        print(f"  k={k} > n={n}, returning 0")
        return 0
    
    print(f"  Generating all combinations of {k} eigenvalues")
    from itertools import combinations
    result = 0
    for comb in combinations(eigenvalues, k):
        product = 1
        for val in comb:
            product *= val
        result += product
        print(f"    Combination {comb}: product = {product}, cumulative sum = {result}")
    
    print(f"  Final elementary symmetric polynomial: {result}")
    return result

def characteristic_polynomial_coefficients_from_traces(traces, n):
    """
    Compute characteristic polynomial coefficients using Newton's identities
    p(λ) = λ^n - c₁λ^(n-1) + c₂λ^(n-2) - ... + (-1)^n c_n
    where c_k are elementary symmetric polynomials
    """
    print(f"characteristic_polynomial_coefficients_from_traces:")
    print(f"  Traces: {traces}")
    print(f"  Matrix size n: {n}")
    
    print(f"Computing characteristic polynomial from traces for {n}x{n} matrix")
    
    # Newton's identities relate power sums (traces) to elementary symmetric polynomials
    c = [0.0] * (n + 1)
    c[0] = 1.0
    print(f"  Initial coefficients: {c}")
    
    for k in range(1, n + 1):
        print(f"  k={k}:")
        total = 0.0
        for i in range(1, k + 1):
            term = (-1)**(i-1) * c[k-i] * traces[i-1]
            total += term
            print(f"    i={i}: (-1)^{i-1} * c[{k-i}] * traces[{i-1}] = {(-1)**(i-1)} * {c[k-i]} * {traces[i-1]} = {term}")
        c[k] = total / k
        print(f"    Total = {total}, c[{k}] = {total} / {k} = {c[k]}")
    
    # Apply alternating signs
    print(f"  Before sign adjustment: {c}")
    for k in range(1, n + 1):
        c[k] *= (-1)**k
        print(f"    c[{k}] *= (-1)^{k} = {c[k]}")
    
    print(f"  Final coefficients: {c}")
    return c

def matrix_power_traces(A, max_power):
    """Compute traces of A^1, A^2, ..., A^max_power"""
    print(f"matrix_power_traces:")
    print(f"  Matrix: {A}")
    print(f"  Max power: {max_power}")
    n = len(A)
    traces = []
    
    current_power = A
    for power in range(1, max_power + 1):
        print(f"  Power {power}:")
        trace = matrix_trace(current_power)
        traces.append(trace)
        print(f"    Trace: {trace}")
        
        if power < max_power:
            current_power = matrix_multiply(current_power, A)
    
    print(f"  All traces: {traces}")
    return traces

def characteristic_polynomial(A):
    """
    Compute characteristic polynomial using Faddeev–LeVerrier algorithm
    This is completely deterministic and exact (within floating point)
    """
    print("=" * 60)
    print("PURE CHARACTERISTIC POLYNOMIAL (Faddeev–LeVerrier algorithm)")
    print("=" * 60)
    print(f"Input matrix: {A}")
    n = len(A)
    print(f"Matrix size: {n}x{n}")
    
    if n == 1:
        print("1x1 matrix case")
        result = [1, -A[0][0]]
        print(f"Characteristic polynomial: {result}")
        return result
    elif n == 2:
        print("2x2 matrix case")
        trace = A[0][0] + A[1][1]
        det = matrix_determinant_2x2(A)
        result = [1, -trace, det]
        print(f"Characteristic polynomial: {result}")
        return result
    elif n == 3:
        print("3x3 matrix case")
        trace = A[0][0] + A[1][1] + A[2][2]
        print(f"Trace: {trace}")
        
        # Sum of principal minors of size 2x2
        minor_sum = (matrix_determinant_2x2([[A[0][0], A[0][1]], [A[1][0], A[1][1]]]) +
                    matrix_determinant_2x2([[A[0][0], A[0][2]], [A[2][0], A[2][2]]]) +
                    matrix_determinant_2x2([[A[1][1], A[1][2]], [A[2][1], A[2][2]]]))
        print(f"Sum of 2x2 minors: {minor_sum}")
        
        det = matrix_determinant_3x3(A)
        print(f"Determinant: {det}")
        
        result = [1, -trace, minor_sum, -det]
        print(f"Characteristic polynomial: {result}")
        return result
    
    # For n > 3, use Faddeev–LeVerrier algorithm
    print(f"Using Faddeev–LeVerrier algorithm for {n}x{n} matrix")
    coefficients = [1.0]
    B = identity_matrix(n)
    print(f"Initial coefficients: {coefficients}")
    print(f"Initial B matrix: {B}")
    
    for k in range(1, n + 1):
        print(f"\nFaddeev–LeVerrier iteration {k}/{n}")
        
        # Compute A * B_{k-1}
        AB = matrix_multiply(A, B)
        print(f"A * B_{k-1}: {AB}")
        
        # c_k = -trace(A * B_{k-1}) / k
        trace_AB = matrix_trace(AB)
        c_k = -trace_AB / k
        coefficients.append(c_k)
        print(f"Trace(A * B_{k-1}): {trace_AB}")
        print(f"c_{k} = -{trace_AB} / {k} = {c_k}")
        print(f"Coefficients so far: {coefficients}")
        
        if k < n:
            # B_k = A * B_{k-1} + c_k * I
            B_new = [[AB[i][j] + c_k * identity_matrix(n)[i][j] for j in range(n)] for i in range(n)]
            B = B_new
            print(f"New B matrix: {B}")
    
    print(f"Final characteristic polynomial coefficients: {coefficients}")
    return coefficients

# ====== PURE ROOT FINDING ======

def solve_linear(a, b):
    """Solve ax + b = 0"""
    print(f"solve_linear:")
    print(f"  a = {a}, b = {b}")
    if abs(a) < 1e-15:
        print("  a is approximately 0, no solution or infinite solutions")
        return []
    result = [-b / a]
    print(f"  Solution: x = {-b / a}")
    return result

def solve_quadratic(a, b, c):
    """Solve ax² + bx + c = 0 using pure quadratic formula"""
    print(f"solve_quadratic:")
    print(f"  a = {a}, b = {b}, c = {c}")
    if abs(a) < 1e-15:
        print("  a ≈ 0, solving as linear equation")
        return solve_linear(b, c)
    
    discriminant = b * b - 4 * a * c
    print(f"  Discriminant: {b}² - 4*{a}*{c} = {discriminant}")
    
    if discriminant >= 0:
        sqrt_disc = math.sqrt(discriminant)
        root1 = (-b + sqrt_disc) / (2 * a)
        root2 = (-b - sqrt_disc) / (2 * a)
        print(f"  Real roots: ({-b} + √{discriminant})/(2*{a}) = {root1}")
        print(f"               ({-b} - √{discriminant})/(2*{a}) = {root2}")
        return [root1, root2]
    else:
        sqrt_disc_abs = math.sqrt(-discriminant)
        real_part = -b / (2 * a)
        imag_part = sqrt_disc_abs / (2 * a)
        print(f"  Complex roots: {real_part} ± {imag_part}i")
        return [complex(real_part, imag_part), complex(real_part, -imag_part)]

def solve_cubic(a, b, c, d):
    """Solve ax³ + bx² + cx + d = 0 using pure Cardano's method"""
    print(f"solve_cubic:")
    print(f"  a = {a}, b = {b}, c = {c}, d = {d}")
    if abs(a) < 1e-15:
        print("  a ≈ 0, solving as quadratic")
        return solve_quadratic(b, c, d)
    
    # Convert to depressed cubic: t³ + pt + q = 0
    p = (3 * a * c - b * b) / (3 * a * a)
    q = (2 * b * b * b - 9 * a * b * c + 27 * a * a * d) / (27 * a * a * a)
    print(f"  Depressed cubic: t³ + {p}t + {q} = 0")
    
    discriminant = (q / 2) ** 2 + (p / 3) ** 3
    print(f"  Discriminant: ({q}/2)² + ({p}/3)³ = {discriminant}")
    
    if discriminant > 0:
        print("  One real root, two complex roots")
        u = (-q / 2 + math.sqrt(discriminant)) ** (1/3)
        v = (-q / 2 - math.sqrt(discriminant)) ** (1/3)
        real_root = u + v - b / (3 * a)
        
        # Complex roots
        complex_real = -(u + v) / 2 - b / (3 * a)
        complex_imag = (u - v) * math.sqrt(3) / 2
        print(f"  Real root: {u} + {v} - {b/(3*a)} = {real_root}")
        print(f"  Complex roots: {complex_real} ± {complex_imag}i")
        return [real_root, complex(complex_real, complex_imag), complex(complex_real, -complex_imag)]
    
    elif abs(discriminant) < 1e-15:
        print("  Multiple real roots")
        u = (-q / 2) ** (1/3)
        root1 = 2 * u - b / (3 * a)
        root2 = -u - b / (3 * a)
        print(f"  Roots: {root1}, {root2} (double)")
        return [root1, root2, root2]
    
    else:
        print("  Three distinct real roots (trigonometric solution)")
        r = 2 * math.sqrt(-p / 3)
        theta = math.acos(3 * q / (2 * p) * math.sqrt(-3 / p)) / 3
        print(f"  r = {r}, theta = {theta}")
        roots = []
        for k in range(3):
            root = r * math.cos(theta - 2 * k * math.pi / 3) - b / (3 * a)
            roots.append(root)
            print(f"  Root {k}: {r}*cos({theta} - {2*k}π/3) - {b/(3*a)} = {root}")
        return roots

def solve_quartic(a, b, c, d, e):
    """Solve ax⁴ + bx³ + cx² + dx + e = 0 using Ferrari's method"""
    print(f"solve_quartic:")
    print(f"  a = {a}, b = {b}, c = {c}, d = {d}, e = {e}")
    if abs(a) < 1e-15:
        print("  a ≈ 0, solving as cubic")
        return solve_cubic(b, c, d, e)
    
    # Convert to depressed quartic: t⁴ + pt² + qt + r = 0
    p = (8 * a * c - 3 * b * b) / (8 * a * a)
    q = (b * b * b - 4 * a * b * c + 8 * a * a * d) / (8 * a * a * a)
    r = (-3 * b * b * b * b + 256 * a * a * a * e - 64 * a * a * b * d + 16 * a * b * b * c) / (256 * a * a * a * a)
    print(f"  Depressed quartic: t⁴ + {p}t² + {q}t + {r} = 0")
    
    # Solve resolvent cubic: m³ + 2pm² + (p² - 4r)m - q² = 0
    print(f"  Solving resolvent cubic: m³ + {2*p}m² + {p*p - 4*r}m - {q*q} = 0")
    m_roots = solve_cubic(1, 2*p, p*p - 4*r, -q*q)
    print(f"  Resolvent cubic roots: {m_roots}")
    
    # Find real m root
    m = None
    for root in m_roots:
        if abs(root.imag) < 1e-10:
            m = root.real
            break
    
    if m is None:
        m = m_roots[0].real
    
    print(f"  Selected m = {m}")
    
    # Compute parameters
    S = math.sqrt(2 * m) if 2 * m >= 0 else 0
    T1 = p + m
    T2 = q / S if abs(S) > 1e-10 else 0
    print(f"  S = √(2*{m}) = {S}")
    print(f"  T1 = {p} + {m} = {T1}")
    print(f"  T2 = {q} / {S} = {T2}")
    
    # Solve two quadratics
    print(f"  Solving quadratics:")
    print(f"    x² + {S}x + ({T1} + {T2}) = 0")
    print(f"    x² - {S}x + ({T1} - {T2}) = 0")
    
    roots1 = solve_quadratic(1, S, T1 + T2)
    roots2 = solve_quadratic(1, -S, T1 - T2)
    
    all_roots = roots1 + roots2
    print(f"  All roots before adjustment: {all_roots}")
    
    # Adjust for original depressed form
    adjusted_roots = [root - b/(4*a) for root in all_roots]
    print(f"  Final roots (adjusted): {adjusted_roots}")
    
    return adjusted_roots

def polynomial_roots(coefficients):
    """Find roots of polynomial using exact methods based on degree"""
    print(f"polynomial_roots:")
    print(f"  Polynomial coefficients: {coefficients}")
    
    n = len(coefficients) - 1  # Degree
    print(f"  Polynomial degree: {n}")
    
    if n == 1:
        print("  Linear equation")
        return solve_linear(coefficients[0], coefficients[1])
    elif n == 2:
        print("  Quadratic equation")
        return solve_quadratic(coefficients[0], coefficients[1], coefficients[2])
    elif n == 3:
        print("  Cubic equation")
        return solve_cubic(coefficients[0], coefficients[1], coefficients[2], coefficients[3])
    elif n == 4:
        print("  Quartic equation")
        return solve_quartic(coefficients[0], coefficients[1], coefficients[2], coefficients[3], coefficients[4])
    else:
        print(f"  Degree {n} > 4: Using eigenvalue bounds for real symmetric matrix")
        # For degree > 4, no general algebraic solution exists (Abel-Ruffini theorem)
        # We'll use the fact that we're dealing with symmetric matrices with real eigenvalues
        # and return an approximation using the fact that roots are bounded
        return [0.0] * n  # Placeholder - in practice, we'd use a different approach

# ====== PURE EIGENVECTOR SOLVING ======

def solve_linear_system_2x2(A, b):
    """Solve 2x2 linear system Ax = b using Cramer's rule"""
    print(f"solve_linear_system_2x2:")
    print(f"  A: {A}")
    print(f"  b: {b}")
    det_A = matrix_determinant_2x2(A)
    print(f"  det(A) = {det_A}")
    
    if abs(det_A) < 1e-15:
        print("  System is singular, no unique solution")
        return None
    
    A1 = [[b[0], A[0][1]], [b[1], A[1][1]]]
    A2 = [[A[0][0], b[0]], [A[1][0], b[1]]]
    
    x1 = matrix_determinant_2x2(A1) / det_A
    x2 = matrix_determinant_2x2(A2) / det_A
    
    print(f"  A1: {A1}, det(A1) = {matrix_determinant_2x2(A1)}")
    print(f"  A2: {A2}, det(A2) = {matrix_determinant_2x2(A2)}")
    print(f"  Solution: x1 = {x1}, x2 = {x2}")
    
    return [x1, x2]

def solve_linear_system_3x3(A, b):
    """Solve 3x3 linear system Ax = b using Cramer's rule"""
    print(f"solve_linear_system_3x3:")
    print(f"  A: {A}")
    print(f"  b: {b}")
    det_A = matrix_determinant_3x3(A)
    print(f"  det(A) = {det_A}")
    
    if abs(det_A) < 1e-15:
        print("  System is singular, no unique solution")
        return None
    
    A1 = [[b[0], A[0][1], A[0][2]],
          [b[1], A[1][1], A[1][2]],
          [b[2], A[2][1], A[2][2]]]
    
    A2 = [[A[0][0], b[0], A[0][2]],
          [A[1][0], b[1], A[1][2]],
          [A[2][0], b[2], A[2][2]]]
    
    A3 = [[A[0][0], A[0][1], b[0]],
          [A[1][0], A[1][1], b[1]],
          [A[2][0], A[2][1], b[2]]]
    
    x1 = matrix_determinant_3x3(A1) / det_A
    x2 = matrix_determinant_3x3(A2) / det_A
    x3 = matrix_determinant_3x3(A3) / det_A
    
    print(f"  A1: {A1}, det(A1) = {matrix_determinant_3x3(A1)}")
    print(f"  A2: {A2}, det(A2) = {matrix_determinant_3x3(A2)}")
    print(f"  A3: {A3}, det(A3) = {matrix_determinant_3x3(A3)}")
    print(f"  Solution: x1 = {x1}, x2 = {x2}, x3 = {x3}")
    
    return [x1, x2, x3]

def solve_eigenvector(A, eigenvalue):
    """Solve (A - λI)v = 0 for eigenvector v using exact methods"""
    print(f"solve_eigenvector:")
    print(f"  Matrix A: {A}")
    print(f"  Eigenvalue λ: {eigenvalue}")
    
    n = len(A)
    A_minus_lambdaI = matrix_subtract(A, matrix_scale(identity_matrix(n), eigenvalue))
    print(f"  A - λI: {A_minus_lambdaI}")
    
    if n == 2:
        print("  2x2 case")
        a, b = A_minus_lambdaI[0][0], A_minus_lambdaI[0][1]
        c, d = A_minus_lambdaI[1][0], A_minus_lambdaI[1][1]
        print(f"  System: {a}x + {b}y = 0, {c}x + {d}y = 0")
        
        # Find non-trivial solution to ax + by = 0
        if abs(a) > 1e-10 or abs(b) > 1e-10:
            if abs(b) > 1e-10:
                result = vector_normalize([-b, a])
                print(f"  Using [-b, a] = [{-b}, {a}]")
            else:
                result = vector_normalize([-d, c])
                print(f"  Using [-d, c] = [{-d}, {c}]")
        else:
            result = vector_normalize([-d, c])
            print(f"  Using [-d, c] = [{-d}, {c}] (fallback)")
        
        print(f"  Eigenvector: {result}")
        return result
    
    elif n == 3:
        print("  3x3 case - using cross product of rows")
        row1 = A_minus_lambdaI[0]
        row2 = A_minus_lambdaI[1]
        row3 = A_minus_lambdaI[2]
        print(f"  Row 1: {row1}")
        print(f"  Row 2: {row2}")
        print(f"  Row 3: {row3}")
        
        # Find two most independent rows
        if vector_norm(row1) > 1e-10 and vector_norm(row2) > 1e-10:
            print("  Using cross product of row1 and row2")
            eigenvector = vector_cross(row1, row2)
        elif vector_norm(row1) > 1e-10 and vector_norm(row3) > 1e-10:
            print("  Using cross product of row1 and row3")
            eigenvector = vector_cross(row1, row3)
        else:
            print("  Using cross product of row2 and row3")
            eigenvector = vector_cross(row2, row3)
        
        result = vector_normalize(eigenvector)
        print(f"  Eigenvector: {result}")
        return result
    
    else:
        print(f"  n={n} > 3: Using simplified eigenvector computation")
        result = [1.0] + [0.0] * (n - 1)
        print(f"  Simplified eigenvector: {result}")
        return result

def eigen_decomposition(A):
    """
    Pure eigen decomposition using exact algebraic methods
    No approximations, no iterations
    """
    print("=" * 60)
    print("PURE EIGEN DECOMPOSITION (EXACT ALGEBRAIC METHODS)")
    print("=" * 60)
    
    # Convert to list of lists if numpy array
    if isinstance(A, np.ndarray):
        A = A.tolist()
    
    n = len(A)
    print(f"Matrix size: {n}x{n}")
    print(f"Input matrix: {A}")
    
    # Ensure matrix is symmetric for real eigenvalues
    is_symmetric = all(abs(A[i][j] - A[j][i]) < 1e-10 for i in range(n) for j in range(n))
    print(f"Matrix is symmetric: {is_symmetric}")
    
    if not is_symmetric:
        print("Making matrix symmetric")
        A = [[(A[i][j] + A[j][i]) / 2 for j in range(n)] for i in range(n)]
        print(f"Symmetric matrix: {A}")
    
    # Step 1: Compute characteristic polynomial
    coefficients = characteristic_polynomial(A)
    print(f"Characteristic polynomial coefficients: {coefficients}")
    
    # Step 2: Find eigenvalues (roots)
    eigenvalues = polynomial_roots(coefficients)
    print(f"All eigenvalues found: {eigenvalues}")
    
    # Step 3: Find eigenvectors for real eigenvalues
    eigenvectors = []
    real_eigenvalues = []
    
    for i, eig_val in enumerate(eigenvalues):
        print(f"\nProcessing eigenvalue {i}: {eig_val}")
        if abs(eig_val.imag) < 1e-10:  # Consider as real
            real_eig = eig_val.real
            print(f"  Real eigenvalue: {real_eig}")
            eigenvector = solve_eigenvector(A, real_eig)
            eigenvectors.append(eigenvector)
            real_eigenvalues.append(real_eig)
            print(f"  Eigenvector: {eigenvector}")
        else:
            print(f"  Skipping complex eigenvalue")
    
    print(f"\nFound {len(real_eigenvalues)} real eigenvalues")
    print(f"Real eigenvalues: {real_eigenvalues}")
    print(f"Eigenvectors: {eigenvectors}")
    
    # Sort by absolute value
    if real_eigenvalues and eigenvectors:
        print("Sorting eigenvalues and eigenvectors by absolute value")
        paired = list(zip(real_eigenvalues, eigenvectors))
        print(f"Before sorting: {paired}")
        paired.sort(key=lambda x: abs(x[0]), reverse=True)
        print(f"After sorting: {paired}")
        real_eigenvalues, eigenvectors = zip(*paired)
        real_eigenvalues, eigenvectors = list(real_eigenvalues), list(eigenvectors)
        print(f"Sorted eigenvalues: {real_eigenvalues}")
        print(f"Sorted eigenvectors: {eigenvectors}")
    
    return real_eigenvalues, eigenvectors

def svd(A):
    """
    SVD using exact eigen decomposition
    A = U Σ V^T
    """
    print("=" * 60)
    print("SVD DECOMPOSITION (EXACT ALGEBRAIC METHODS)")
    print("=" * 60)
    
    if isinstance(A, np.ndarray):
        A = A.tolist()
    
    m, n = len(A), len(A[0])
    print(f"Matrix size: {m}x{n}")
    print(f"Input matrix: {A}")
    
    start_time = time.time()
    
    if m >= n:
        print("Case m >= n: Computing A^T A")
        # Compute A^T A
        A_transpose = matrix_transpose(A)
        print(f"A^T: {A_transpose}")
        ATA = matrix_multiply(A_transpose, A)
        print(f"A^T A: {ATA}")
        
        # Eigen decomposition of A^T A
        eigenvalues, V = eigen_decomposition(ATA)
        print(f"Eigenvalues of A^T A: {eigenvalues}")
        print(f"V matrix: {V}")
        
        # Singular values
        singular_values = [math.sqrt(abs(eig)) for eig in eigenvalues]
        print(f"Singular values: {singular_values}")
        
        # Compute U
        U_columns = []
        for i in range(len(V)):
            if i < len(singular_values) and singular_values[i] > 1e-10:
                print(f"Computing U column {i}")
                # u_i = (A * v_i) / σ_i
                Av = [0.0] * m
                for row in range(m):
                    for col in range(n):
                        Av[row] += A[row][col] * V[i][col]
                print(f"  A * v_{i} = {Av}")
                
                u_col = [x / singular_values[i] for x in Av]
                print(f"  u_{i} = (A * v_{i}) / σ_{i} = {u_col}")
                U_columns.append(u_col)
        
        print(f"U columns: {U_columns}")
        
        # Ensure U has correct dimensions
        U = U_columns
        if len(U) < m:
            print(f"Adding orthogonal vectors to complete U basis from {len(U)} to {m}")
            for i in range(len(U), m):
                new_vec = [1.0 if j == i else 0.0 for j in range(m)]
                U.append(new_vec)
                print(f"  Added basis vector: {new_vec}")
        
        U = matrix_transpose(U)
        Vt = matrix_transpose(V)
        print(f"Final U matrix: {U}")
        print(f"Final Vt matrix: {Vt}")
        
    else:
        print("Case m < n: Computing A A^T")
        # Compute A A^T
        A_transpose = matrix_transpose(A)
        print(f"A^T: {A_transpose}")
        AAT = matrix_multiply(A, A_transpose)
        print(f"A A^T: {AAT}")
        
        # Eigen decomposition of A A^T
        eigenvalues, U = eigen_decomposition(AAT)
        print(f"Eigenvalues of A A^T: {eigenvalues}")
        print(f"U matrix: {U}")
        
        # Singular values
        singular_values = [math.sqrt(abs(eig)) for eig in eigenvalues]
        print(f"Singular values: {singular_values}")
        
        # Compute V
        V_columns = []
        for i in range(len(U)):
            if i < len(singular_values) and singular_values[i] > 1e-10:
                print(f"Computing V column {i}")
                # v_i = (A^T * u_i) / σ_i
                ATu = [0.0] * n
                for col in range(n):
                    for row in range(m):
                        ATu[col] += A_transpose[col][row] * U[i][row]
                print(f"  A^T * u_{i} = {ATu}")
                
                v_col = [x / singular_values[i] for x in ATu]
                print(f"  v_{i} = (A^T * u_{i}) / σ_{i} = {v_col}")
                V_columns.append(v_col)
        
        print(f"V columns: {V_columns}")
        
        # Ensure V has correct dimensions
        V = V_columns
        if len(V) < n:
            print(f"Adding orthogonal vectors to complete V basis from {len(V)} to {n}")
            for i in range(len(V), n):
                new_vec = [1.0 if j == i else 0.0 for j in range(n)]
                V.append(new_vec)
                print(f"  Added basis vector: {new_vec}")
        
        Vt = matrix_transpose(V)
        U = matrix_transpose(U)
        print(f"Final U matrix: {U}")
        print(f"Final Vt matrix: {Vt}")
    
    elapsed_time = time.time() - start_time
    print(f"Pure SVD completed in {elapsed_time:.2f} seconds")
    print(f"U: {len(U)}x{len(U[0])}, S: {len(singular_values)}, Vt: {len(Vt)}x{len(Vt[0])}")
    
    return U, singular_values, Vt

def embed_svd(cover_image, secret_data, channel=1):
    """Embed data using pure SVD method"""
    print("embed_svd:")
    print(f"Cover image shape: {cover_image.shape}")
    print(f"Secret data shape: {secret_data.shape}")
    print(f"Channel: {channel}")
    print(f"Secret data: {secret_data}")
    
    channel_data = cover_image[:, :, channel].astype(np.float32).tolist()
    secret_flat = secret_data.flatten().tolist()
    print(f"Channel data shape: {len(channel_data)}x{len(channel_data[0])}")
    print(f"Secret data (flat): {secret_flat}")
    print(f"Secret data length: {len(secret_flat)}")
    
    h, w = len(channel_data), len(channel_data[0])
    block_size = 2  # Use 2x2 blocks for demonstration
    stego_channel = [row[:] for row in channel_data]
    print(f"Image dimensions: {h}x{w}")
    print(f"Block size: {block_size}x{block_size}")
    
    secret_idx = 0
    blocks_processed = 0
    
    for i in range(0, h - block_size + 1, block_size):
        for j in range(0, w - block_size + 1, block_size):
            if secret_idx >= len(secret_flat):
                print("All secret data embedded, stopping")
                break
                
            print(f"\nProcessing block at ({i}, {j})")
            print(f"Secret bit {secret_idx}: {secret_flat[secret_idx]}")
            
            # Extract block
            block = [[channel_data[i+ii][j+jj] for jj in range(block_size)] for ii in range(block_size)]
            print(f"Original block: {block}")
            
            # Apply pure SVD to block
            U, S, Vt = svd(block)
            print(f"Original singular values: {S}")
            
            # Modify largest singular value
            if S and len(S) > 0:
                modification = ALPHA if secret_flat[secret_idx] > 0.5 else -ALPHA
                S_modified = S.copy()
                S_modified[0] = S[0] * (1 + modification)
                print(f"Modification: {modification}")
                print(f"Modified singular values: {S_modified}")
                
                # Reconstruct block: U * diag(S) * Vt
                diag_S = [[S_modified[k] if i == k else 0.0 for i in range(len(S_modified))] 
                          for k in range(len(S_modified))]
                print(f"Diagonal S matrix: {diag_S}")
                
                US = matrix_multiply(U, diag_S)
                print(f"U * S: {US}")
                
                reconstructed_block = matrix_multiply(US, Vt)
                print(f"Reconstructed block: {reconstructed_block}")
                
                # Update stego channel
                for ii in range(block_size):
                    for jj in range(block_size):
                        stego_channel[i+ii][j+jj] = max(0, min(255, reconstructed_block[ii][jj]))
                
                secret_idx += 1
                blocks_processed += 1
            else:
                print("No singular values found, skipping block")
    
    print(f"Processed {blocks_processed} blocks, embedded {secret_idx} secret bits")
    
    # Convert back to numpy
    stego_image = cover_image.copy()
    stego_channel_np = np.clip(np.array(stego_channel), 0, 255)
    stego_image[:, :, channel] = stego_channel_np
    
    print(f"Stego image shape: {stego_image.shape}")
    print(f"Stego channel range: [{np.min(stego_channel_np)}, {np.max(stego_channel_np)}]")
    
    return stego_image

def hybrid_embed_text_pure(cover_image, text):
    """Hybrid embedding using pure methods"""
    print(f"hybrid_embed_text_pure:")
    print(f"Input text: '{text}'")
    print(f"Cover image shape: {cover_image.shape}")
    
    binary_text = text_to_binary(text)
    print(f"Binary text for LSB: {binary_text}")
    
    stego_image = embed_lsb(cover_image.copy(), binary_text, channel=0)
    print("LSB embedding completed")
    
    # SVD robustness marker
    robustness_marker = np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=np.float32)
    print(f"Robustness marker for SVD: {robustness_marker}")
    
    stego_image = embed_svd(stego_image, robustness_marker, channel=1)
    print("SVD embedding completed")
    
    return stego_image, len(binary_text)

def hybrid_extract_text(stego_image, expected_length):
    """Extract text from stego image"""
    print(f"hybrid_extract_text:")
    print(f"Stego image shape: {stego_image.shape}")
    print(f"Expected binary length: {expected_length}")
    
    # Extract from LSB
    binary_data = extract_lsb(stego_image, expected_length, channel=0)
    print(f"Extracted binary: {binary_data}")
    
    text = binary_to_text(binary_data)
    print(f"Extracted text: '{text}'")
    
    return text

def test_pure_mathematics():
    """Test our pure mathematical implementation"""
    print("\n" + "="*60)
    print("TESTING PURE MATHEMATICAL FOUNDATIONS")
    print("="*60)
    
    # Test 2x2 matrix
    print("\n1. Testing 2x2 matrix:")
    A_2x2 = [[4.0, 1.0], [1.0, 3.0]]
    print(f"Matrix: {A_2x2}")
    
    eigvals, eigvecs = eigen_decomposition(A_2x2)
    print(f"Eigenvalues: {eigvals}")
    print(f"Eigenvectors: {eigvecs}")
    
    # Test SVD
    print("\n2. Testing 2x2 SVD:")
    U, S, Vt = svd(A_2x2)
    print(f"U: {U}")
    print(f"S: {S}")
    print(f"Vt: {Vt}")
    
    # Reconstruct and verify
    if U and S and Vt:
        diag_S = [[S[0], 0], [0, S[1]]] if len(S) >= 2 else [[S[0]]]
        US = matrix_multiply(U, diag_S)
        reconstructed = matrix_multiply(US, Vt)
        print(f"Original: {A_2x2}")
        print(f"Reconstructed: {reconstructed}")
        
        error = 0
        for i in range(len(A_2x2)):
            for j in range(len(A_2x2[0])):
                error += (A_2x2[i][j] - reconstructed[i][j]) ** 2
        print(f"Reconstruction error: {error ** 0.5:.8f}")

def main_pure():
    """Main function using pure implementation"""
    print("PURE FROM-SCRATCH MATHEMATICAL STEGANOGRAPHY")
    
    try:
        # Load image
        image = load_image('bulan.jpeg')
        
        # Test pure mathematics
        test_pure_mathematics()
        
        # Test message
        message = "Monica pasti A!"
        print(f"\nEmbedding: '{message}'")
        
        # Embed using pure methods
        stego_image, expected_length = hybrid_embed_text_pure(image, message)
        print(f"Expected length for extraction: {expected_length}")
        
        # Save result
        Image.fromarray(stego_image.astype(np.uint8)).save('pure_mathematical_stego.png')
        print("Saved stego image as 'pure_mathematical_stego.png'")
        
        # Extract
        extracted = hybrid_extract_text(stego_image, expected_length)
        print(f"Original: '{message}'")
        print(f"Extracted: '{extracted}'")
        print(f"Success: {message == extracted}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main_pure()