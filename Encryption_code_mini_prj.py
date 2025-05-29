# need to add const x0,y0,z0


import numpy as np
from PIL import Image
import pywt
import matplotlib.pyplot as plt
import random
import cv2
import hashlib
import heapq
from skimage import img_as_float



''' ---------------- Func to load img ---------------------'''
def load_image(image_path):
    image = Image.open(image_path).convert('L')
    image_np = np.array(image, dtype=np.float64)
    M, N = image_np.shape
    print("\nDimensions of the image: {} x {}".format(M, N))
    return image_np,M,N


'''---------------- Func to show images  ---------------------'''
def show_image_from_array(array, title="Image"):
    array = np.clip(array, 0, 255).astype(np.uint8)
    plt.figure(figsize=(5, 5))
    plt.imshow(array, cmap="gray", aspect="auto")
    plt.axis("off")  # Hide axes for a cleaner view
    plt.title(title)
    plt.show()



'''---------------- Func to reshape 1D Chatic to 2D  ---------------------'''
def reshape_to_matrix(sequence, rows, cols):
    if len(sequence) != rows * cols:
        raise ValueError("Sequence length must be equal to rows * cols")
    matrix = sequence.reshape((rows, cols))  # Convert to NumPy 2D array
    return matrix.tolist()  # Convert to list of lists


'''---------------- Func to find digest/hash value ---------------------'''
def compute_sha3_hash(image_array):
    # Convert array to bytes
    data = image_array.astype(np.uint8).tobytes()
    hash_obj = hashlib.sha3_256(data)
    digest = hash_obj.digest()
    K= list(digest)
    
    bits = ''.join(f"{byte:08b}" for byte in K)  # Format each byte as 8-bit binary
    return K, bits  # Returns (32-byte list, 256-bit binary string)
    

'''---------------- Func to find seed values ---------------------'''
def compute_parameters(K):
    p1 = (K[0] ^ K[1]) * (K[2] ^ K[3]) * (K[4] ^ K[5]) * (K[6] ^ K[7])
    p2 = (K[8] ^ K[9]) * (K[10] ^ K[11]) * (K[12] ^ K[13]) * (K[14] ^ K[15])
    p3 = (K[16] ^ K[17]) * (K[18] ^ K[19]) * (K[20] ^ K[21]) * (K[22] ^ K[23])
    p4 = (K[24] * K[25]) * (K[26] * K[27]) * (K[28] * K[29]) * (K[30] * K[31])
    return p1, p2, p3, p4


'''---------------- Func to reduce the seed values ---------------------'''
def normalize_parameter(p):
    while p >= 1:
        p /= 10.0
    return p  # need to round off to get precision as 9 vals alone



'''---------------- Func to generate the lorenz seqs ---------------------'''
def lorenz_attractor(x0, y0, z0, num_steps, dt=0.02, sigma=10, beta=8/3, rho=28):
    x, y, z = x0, y0, z0
    X, Y, Z = [], [], []
    
    for _ in range(num_steps):
        dx = sigma * (y - x) * dt
        dy = (x * (rho - z) - y) * dt
        dz = (x * y - beta * z) * dt
        
        x += dx
        y += dy
        z += dz
        
        X.append(x)
        Y.append(y)
        Z.append(z)
    
    return np.array(X), np.array(Y), np.array(Z)



'''---------------- Func to perform the Graph traversal ---------------------'''
def random_graph_traversal(E0, p4):
    M, N = E0.shape
    total_pixels = M * N
    print(f"\nSize: {M} x {N}\n")  #  Inside Random Graph Traversal:\n{E0}

    # Compute start position
    I = p4 % total_pixels
    start_r = I // N  # 0-indexed row
    start_c = I % N   # 0-indexed column

    # Compute param
    maxE = E0.max()
    minE = E0.min()
    param = ((p4 % total_pixels) / total_pixels) * (maxE - minE)

    visited = np.zeros((M, N), dtype=bool)
    traversal_order = []

    # Min-Heap to store nodes by difference (abs(E0 - param))
    heap = []

    # Start traversal from (start_r, start_c)
    visited[start_r, start_c] = True
    traversal_order.append((start_r, start_c))

    # Add all unvisited nodes to a min-heap
    for i in range(M):
        for j in range(N):
            if not visited[i, j]:
                diff = abs(E0[i, j] - param)        # ------------------------------  w   abs()
                heapq.heappush(heap, (diff, i, j))  # Store nodes by difference

    # Process the heap to determine traversal order
    while heap:
        _, r, c = heapq.heappop(heap)  # Get closest node
        if not visited[r, c]:  # Check again in case it was visited
            visited[r, c] = True
            traversal_order.append((r, c))

    return traversal_order




'''---------------- Func for the permutation ---------------------'''
def permute_image(image, traversal_order):
    M, N = image.shape
    # Collect pixel values in the order specified by traversal_order.
    permuted_pixels = [ image[r, c] for (r, c) in traversal_order ]
    # Reshape the list back into an MxN matrix.
    permuted_image = np.array(permuted_pixels).reshape(M, N)
    return permuted_image

    
'''---------------- Func to perform the Diffusion  ---------------------'''
def diffusion_operation(C, E1, E2):
    M, N = C.shape
    C_diffused = np.copy(C).astype(np.uint8)
    E1 = E1.astype(np.uint8)
    E2 = E2.astype(np.uint8)
    
    # Diagonal elements
    for i in range(min(M, N)):
        C_diffused[i, i] ^= E1[i, i] ^ E2[i, i]
                
    # Upper-triangular elements (only when i < M-1)
    for i in range(M):
        for j in range(i+1, N):
            if (i + 1) < M:
                C_diffused[i, j] ^= E1[i, j] ^ E2[i, j] ^ C_diffused[i, j - 1] ^ C_diffused[i + 1, j]
    
    # Lower-triangular-like elements
    for i in range(1, M):
        for j in range(min(i, N - 1)):
            if (j + 1) < N:
                C_diffused[i, j] ^= E1[i, j] ^ E2[i, j] ^ C_diffused[i - 1, j] ^ C_diffused[i, j + 1]
    
    return C_diffused



'''---------------- Func for updation of  Chaotic matrices   ---------------------'''
def update_chaotic_matrices(En):
    max_val=En.max()
    min_val = En.min()
    if min_val < 0:
        En = En + abs(min_val)
    total_En=En.sum()
    epsilon = 1e-10  # Avoid division by zero
    En_mod = En / (total_En - En + epsilon)  
    return En_mod

'''---------------- Func for saving the cipher Image   ---------------------'''
def save_image(array, file_name):
    """Save an image array as a PNG file."""
    array = np.clip(array, 0, 255).astype(np.uint8)
    Image.fromarray(array).save(file_name)

    
def enc_im_main(image_array):
    '''---------------- Main_function_starts  ---------------------'''
    print("\n\t\t_______________________Encryption code Alone ____________________\n\n")

    
    fn="Keys.txt"
    M,N = image_array.shape

    #image_array[0,0] =  255     # White pixel  ( for grayscale and changes for the 3 channel img __ i/p's )
    show_image_from_array(image_array, "Original Image")

    K,bits_256=compute_sha3_hash(image_array)
    print(f"K value _ 32 int : {K}\n\n256 bit  string : {bits_256}\n\nLength of 256 bit str : {len(bits_256)}\n")
    
    p1, p2, p3, p4 = compute_parameters(K)
    print(f"p1 ={p1}  _  p2 = {p2}  _  p3 = {p3}  _  p4= {p4}")



    # Corrected variable usage
    x_mod = normalize_parameter(p1)
    y_mod = normalize_parameter(p2)
    z_mod = normalize_parameter(p3)
    print(f"Normlized : --- > X0 ={x_mod}  _  Y0 = {y_mod}  _  Z0 = {z_mod}  ")

    # for analysis we consider the following value
    #x_mod,y_mod,z_mod=0.023154673,0.0175686547,0.056147382

    X_val, Y_val, Z_val = lorenz_attractor(x_mod, y_mod, z_mod, M*N)

    X=np.array(reshape_to_matrix(X_val, M, N) )   
    Y=np.array(reshape_to_matrix(Y_val, M, N) ) 
    Z=np.array(reshape_to_matrix(Z_val, M, N) ) 

    ln=X.size
    print("\n Org __  X generated size : ",ln)

    X_mod = update_chaotic_matrices(X)
    print("\nX __ Org updated sequence generated:\n", X_mod)

    Y_mod = update_chaotic_matrices(Y)
    print("\nY __ Org updated sequence generated:\n", Y_mod)

    Z_mod = update_chaotic_matrices(Z)
    print("\nZ __ Org updated sequence generated:\n", Z_mod)

    traversal_order = random_graph_traversal(X_mod, p4)
    print("\nTraversal order (list of (row, col) coordinates) __ traversal completes.....!")
    print(traversal_order)

    # Permuted image 
    permuted_image = permute_image(image_array, traversal_order)
    show_image_from_array(permuted_image, "Permuted Image")


    # cyper image
    encrypted_image_1 = diffusion_operation(permuted_image, Y_mod, Z_mod)
    show_image_from_array(encrypted_image_1, "Cipher Image _ diffused")


    # Save the Cipher image as "CTI--encrypted_img.png"
    encrypted_image_path = "CTI--encrypted_img.png"
    save_image(encrypted_image_1, encrypted_image_path)

    print(f"\nCipher Image is saved as --> {encrypted_image_path} ")



    with open(fn,"w") as ff:     
        ff.write(bits_256)  # Write the binary string directly (no commas needed)

    print(f"Secret keys are written into file {fn}")



file_path=r"C:\Users\paran\OneDrive\Desktop\MIni --- projt to show 2 Mam\Analysis images\lena_color_256_gray.tif"

# Load and display the original image.
image_array,M,N = load_image(file_path)

enc_im_main(image_array)  # calling the main module to run everthing
