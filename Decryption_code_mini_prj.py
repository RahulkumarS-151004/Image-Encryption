# need to add const x0,y0,z0


import numpy as np
from PIL import Image
import pywt
import matplotlib.pyplot as plt
import random
import cv2
import hashlib
import heapq
import numpy as np
from skimage import img_as_float


''' ---------------- Func to load img ---------------------'''
def load_image(image_path):
    image = Image.open(image_path).convert('L')
    image_np = np.array(image, dtype=np.float64)
    M, N = image_np.shape
    print("\nDimensions of the image: {} x {}".format(M, N))
    return image_np,M,N


''' ---------------- Func to find the 32 int --------------------- '''
def bits_to_bytes(bits):
    if len(bits) != 256:
        raise ValueError("Input must be a 256-bit binary string.")
    byte_strings = [bits[i:i+8] for i in range(0, 256, 8)]   # Split the 256-bit string into 32 chunks of 8 bits each
    bytes_list = [int(byte_str, 2) for byte_str in byte_strings]    # Convert each 8-bit binary string ( 1 chunk ) to an integer (byte)
    return bytes_list   # List of 32 integers (0-255)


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
    print(f"\nSize: {M} x {N}\n")  # Inside Random Graph Traversal:\n{E0}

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
                diff = abs(E0[i, j] - param)         # ------------------------------  w   abs()
                heapq.heappush(heap, (diff, i, j))  # Store nodes by difference

    # Process the heap to determine traversal order
    while heap:
        _, r, c = heapq.heappop(heap)  # Get closest node
        if not visited[r, c]:  # Check again in case it was visited
            visited[r, c] = True
            traversal_order.append((r, c))

    return traversal_order





'''---------------- Func for reverse permutaion  ---------------------'''
def inverse_permute_image(permuted_image, traversal_order):
    M, N = permuted_image.shape
    
    recovered_image = np.zeros((M, N), dtype=permuted_image.dtype)
    # Flatten the permuted image in row-major order.
    flat_permuted = permuted_image.flatten()
    
    # The traversal_order list is the forward mapping: 
    # The i-th pixel of the permuted image came from original position traversal_order[i].
    # To recover, we need to put the i-th pixel back to its original location.
    for i, (r, c) in enumerate(traversal_order):
        recovered_image[r, c] = flat_permuted[i]

    return recovered_image



'''---------------- Func to perform the Reverse Diffusion  ---------------------'''
def inverse_diffusion_operation(C_diffused, E1, E2):
    M, N = C_diffused.shape
    C_recovered = np.copy(C_diffused).astype(np.uint8)
    E1 = E1.astype(np.uint8)
    E2 = E2.astype(np.uint8)
    
    # Reverse the lower-triangular-like operation (third diffusion loop)
    for i in range(M-1, 0, -1):  # from M-1 down to 1
        # j originally runs from 0 to min(i, N-1)-1; reverse that order:
        for j in range(min(i, N - 1) - 1, -1, -1):
            if (j + 1) < N:
                C_recovered[i, j] ^= E1[i, j] ^ E2[i, j] ^ C_recovered[i - 1, j] ^ C_recovered[i, j + 1]
    
    # Reverse the upper-triangular operation (second diffusion loop)
    # Note: effective only for i < M-1.
    for i in range(M-2, -1, -1):  # from M-2 down to 0
        for j in range(N-1, i, -1):  # j from N-1 down to i+1
            C_recovered[i, j] ^= E1[i, j] ^ E2[i, j] ^ C_recovered[i, j - 1] ^ C_recovered[i + 1, j]
    
    # Reverse the diagonal modification (first diffusion loop)
    for i in range(min(M, N)-1, -1, -1):
        C_recovered[i, i] ^= E1[i, i] ^ E2[i, i]
    
    return C_recovered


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
    


def dec_im_main(encrypted_image_1):
    '''---------------- Main_function_starts  ---------------------'''
    print("\n\t\t_______________________Decryption code Alone ____________________\n\n")
    fn="Keys.txt"


    show_image_from_array(encrypted_image_1, "Received Cipher Image")


    with open(fn,"r") as ff:
        bits_256  = ff.read().strip()  # Read and remove any trailing whitespace 
    print(f"\nReceived 256 bits : {bits_256}")
    
    K_recieved = bits_to_bytes(bits_256)
    print(f"\n K_recieved value _ 32 int : {K_recieved}")

    p1, p2, p3, p4 = compute_parameters(K_recieved)
    print(f"\n Received Values :  p1 ={p1}  _  p2 = {p2}  _  p3 = {p3}  _  p4= {p4}")

    # Corrected variable usage
    x_mod = normalize_parameter(p1)
    y_mod = normalize_parameter(p2)
    z_mod = normalize_parameter(p3)
    print(f"\nReceived parameters : \n  X0 ={x_mod}  _  Y0 = {y_mod}  _  Z0 = {z_mod}  _   p4 ={p4}")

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
    print(traversal_order)        # printing the traversal order


    #  performig reverse diffusion 
    reverse_diffusion_1 = inverse_diffusion_operation(encrypted_image_1,Y_mod, Z_mod)
    show_image_from_array(reverse_diffusion_1, " Reverse Diffused Image ")



    # Inverse permute: Rearrange the permuted image according to the inverse order.
    # Here, we assume that applying the inverse order recovers the original arrangement.
    recovered_image = inverse_permute_image(reverse_diffusion_1, traversal_order)
    show_image_from_array(recovered_image, "Recovered Image")



    # Save the decrypted  image as "try_cat-encrypted_img.png"
    encrypted_image_path = "CTI--decrypted_img.png"
    save_image(recovered_image, encrypted_image_path)

    print(f"\nCipher Image is saved as --> {encrypted_image_path} ")





file_path=r"C:\Users\paran\OneDrive\Desktop\MIni --- projt to show 2 Mam\CTI--encrypted_img.png"

# Load and display the Cipher received image
encrypted_image_1,M,N = load_image(file_path)

dec_im_main(encrypted_image_1)  # calling the main module to run everthing
