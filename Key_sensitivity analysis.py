
import numpy as np
from PIL import Image
import random
import math
import cv2
import hashlib
import heapq
import matplotlib.pyplot as plt
from decimal import Decimal, getcontext
from skimage import img_as_float
from skimage.color import rgb2gray
from scipy.signal import correlate2d
from skimage.metrics import structural_similarity as ssim


''' ---------------- func to find the SSIM ---------------------'''  # ________________ verified
def calculate_ssim(image_plain, image_encrypted):
    # Direct SSIM Calculation without scaling
    # ssim_value, _ = ssim(image_plain, image_encrypted, full=True, data_range=255)

    # Ensure images are grayscale and float
    image_plain = image_plain.astype(float)
    image_encrypted = image_encrypted.astype(float)
    
    # Explicitly set constants (k1=0.01, k2=0.03)  but that itself is the default values

    ssim_value = ssim(
        image_plain, 
        image_encrypted, 
        data_range=255,          # L = 255
        win_size=None,            # Disable default Gaussian window
        K1=0.01,                 # Matches paper's k1 << 1
        K2=0.03,                 # Matches paper's k2 << 1
        use_sample_covariance=False,  # Use population covariance
        
    )    
    return ssim_value





    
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

''' _______________ Func to show multiple imgs ____________ '''
def show_imgs(Org_img,CI_img,DI_img_18,DI_img_17):
    # Create subplots (2 row, 2 columns)
    fig, axes = plt.subplots(2, 2, figsize=(6,6))  # Adjust the figure size as needed 8 is medium so that's y ( ie.4 is small img )
    
    # Display images in grid
    # First row
    axes[0, 0].imshow(Org_img,cmap="gray")
    axes[0, 0].set_title('(a) Original Image')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(CI_img,cmap="gray")
    axes[0, 1].set_title('(b) Encrypted Image')
    axes[0, 1].axis('off')

    # Second row
    axes[1, 0].imshow(DI_img_18,cmap="gray")
    axes[1, 0].set_title('(c) Decrypted Image (Deviation: 10⁻¹⁸)')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(DI_img_17,cmap="gray")
    axes[1, 1].set_title('(d) Decrypted Image (Deviation: 10⁻¹⁷)')
    axes[1, 1].axis('off')

    # Adjust layout and display
    plt.tight_layout()   # Increased spacing ___  plt.tight_layout(pad=3.0, w_pad=2.0, h_pad=2.0)
    plt.show()

def show_imgs_2(Org_img,CI_img,DI_img_18,DI_img_17):
    # Create subplots (1 row, 4 columns)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4))  # Adjust the figure size as needed 8 is medium so that's y ( ie.4 is small img )

    # Display images in grid
    # First row
    axes[0].imshow(Org_img,cmap="gray")
    axes[0].set_title('Org Decrpted Image')
    axes[0].axis('off')

    axes[ 1].imshow(CI_img,cmap="gray")
    axes[1].set_title('12.5% occluded Decry img')
    axes[ 1].axis('off')

    # Second row
    axes[2].imshow(DI_img_18,cmap="gray")
    axes[2].set_title('25% occluded Decry img')
    axes[2].axis('off')

    axes[3].imshow(DI_img_17,cmap="gray")
    axes[3].set_title('50% occluded Decry img')
    axes[3].axis('off')

    # Adjust layout and display
    plt.tight_layout()
    plt.show()

def show_imgs_3(Org_img,CI_img,DI_img_18,DI_img_17):
    # Create subplots (1 row, 4 columns)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4))  # Adjust the figure size as needed 8 is medium so that's y ( ie.4 is small img )

    # Display images in grid
    # First row
    axes[0].imshow(Org_img,cmap="gray")
    axes[0].set_title('Org Decrpted Image')
    axes[0].axis('off')

    axes[ 1].imshow(CI_img,cmap="gray")
    axes[1].set_title('12.5% Nosise Decry img')
    axes[ 1].axis('off')

    # Second row
    axes[2].imshow(DI_img_18,cmap="gray")
    axes[2].set_title('25% Nosise Decry img')
    axes[2].axis('off')

    axes[3].imshow(DI_img_17,cmap="gray")
    axes[3].set_title('50% Nosise Decry img')
    axes[3].axis('off')

    # Adjust layout and display
    plt.tight_layout()
    plt.show()





file_path=r"C:\Users\paran\OneDrive\Desktop\MIni --- projt to show 2 Mam\Analysis images\lena_color_256_gray.tif"


# Load and display the original image.
image_array,M,N = load_image(file_path)

show_image_from_array(image_array, "Original Image")

K,bits=compute_sha3_hash(image_array)

p1, p2, p3, p4 = compute_parameters(K)

# Corrected variable usage
x_mod = normalize_parameter(p1)
y_mod = normalize_parameter(p2)
z_mod = normalize_parameter(p3)

# for analysis we consider the following value as the initial values of the lorenz map
x_mod,y_mod,z_mod=0.023154673,0.0175686547,0.056147382

X_val, Y_val, Z_val = lorenz_attractor(x_mod, y_mod, z_mod, M*N)

X=np.array(reshape_to_matrix(X_val, M, N) )   
Y=np.array(reshape_to_matrix(Y_val, M, N) ) 
Z=np.array(reshape_to_matrix(Z_val, M, N) ) 

X_mod = update_chaotic_matrices(X)
Y_mod = update_chaotic_matrices(Y)
Z_mod = update_chaotic_matrices(Z)

traversal_order = random_graph_traversal(X_mod, p4)


print("\nSENDER SIDE\nPermutation started....!")
# Permuted image 
permuted_image = permute_image(image_array, traversal_order)
#show_image_from_array(permuted_image, "Permuted Image")

print("Diffusion started....!")
# cyper image
encrypted_image_1 = diffusion_operation(permuted_image, Y_mod, Z_mod)
show_image_from_array(encrypted_image_1, "Cipher Image ")


#show_image_from_array(encrypted_image_1, "Received Cipher Image")
print("\nRECEIVER SIDE\nReverse diffusion started...!")
# performig reverse diffusion 
reverse_diffusion_1 = inverse_diffusion_operation(encrypted_image_1,Y_mod, Z_mod)
#show_image_from_array(reverse_diffusion_1, " Reverse Diffused Image ")


print("Revrese permutation also started.........!")
# Inverse permute: Rearrange the permuted image according to the inverse order.
# Here, we assume that applying the inverse order recovers the original arrangement.
recovered_image = inverse_permute_image(reverse_diffusion_1, traversal_order)
show_image_from_array(recovered_image, "Recovered Image")





''' ___________________ Key sentivity Analysis ___________________ '''
# High-precision setup
getcontext().prec = 25

# Original key
x_mod = Decimal('0.023154673')

# Perturbations
dev_18 = Decimal('1e-18')
dev_17 = Decimal('1e-17')

# Perturbed keys
x_mod_18 = float(x_mod + dev_18)
x_mod_17 = float(x_mod + dev_17)

# Encrypt by using the values given in the base paper
encrypted_image_1       # we already have encry img_arr

# Decrypt with perturbed keys
X_val_18, _ , _ = lorenz_attractor(x_mod_18, y_mod, z_mod, M*N)
X_18=np.array(reshape_to_matrix(X_val_18, M, N) )   
X_mod_18 = update_chaotic_matrices(X_18)
traversal_order_18 = random_graph_traversal(X_mod_18, p4)


X_val_17, _ , _ = lorenz_attractor(x_mod_17, y_mod, z_mod, M*N)
X_17=np.array(reshape_to_matrix(X_val_17, M, N) )   
X_mod_17 = update_chaotic_matrices(X_17)
traversal_order_17 = random_graph_traversal(X_mod_17, p4)

reverse_diffusion_1  # we already have a reverse diffused image



decrypted_18 = inverse_permute_image(reverse_diffusion_1, traversal_order_18)
decrypted_17 = inverse_permute_image(reverse_diffusion_1, traversal_order_17)

# Compare SSIM
ssim_18 = calculate_ssim(image_array, decrypted_18)
ssim_17 = calculate_ssim(image_array, decrypted_17)

show_imgs(image_array,encrypted_image_1,decrypted_18,decrypted_17)

print("\nIf SSIM is 0 = fail ; 1 = SUCCESS\n")
print(f"SSIM (1e-18 deviation): {ssim_18}")  # Should be ≈1 (success)
print(f"SSIM (1e-17 deviation): {ssim_17}")  # Should be ≈0 (failure)







''' ___________________ Occlusion  attack ___________________ '''

def occlude_image(img, percent):
    h, w = img.shape
    # Calculate occlusion area (square region)
    side = int(np.sqrt(percent) * min(h, w))  # e.g., 12.5% → √0.125 ≈ 0.354
    occluded = img.copy()
    occluded[:side, :side] = 0  # Set top-left square to black
    return occluded



#  must use onle leene_256 for this exercise
encrypted_image_1       # encrypted leena img

# Simulate 12.5%, 25%, 50% occlusion                                                 For occlusion %         side
occluded_12 = occlude_image(encrypted_image_1, 0.125)   #  0 for  0.125  = 0 --> 90     ( 90 x 90 )
occluded_25 = occlude_image(encrypted_image_1, 0.25)     #  0 for   0.25    = 0 --> 128   ( 128 x 128 )
occluded_50 = occlude_image(encrypted_image_1, 0.5)        #  0 for  0.5       = 0 --> 181   (  181 x 181  )

show_image_from_array(occluded_12,"12.5% Occuluded Cipher Img")
show_image_from_array(occluded_25,"25% Occuluded Cipher Img")
show_image_from_array(occluded_50,"50% Occuluded Cipher Img")

# Decrypt the updatedcipher img's
reverse_diffusion_12 = inverse_diffusion_operation(occluded_12,Y_mod, Z_mod)
recovered_img_12 = inverse_permute_image(reverse_diffusion_12, traversal_order)

reverse_diffusion_25 = inverse_diffusion_operation(occluded_25,Y_mod, Z_mod)
recovered_img_25 = inverse_permute_image(reverse_diffusion_25, traversal_order)

reverse_diffusion_50 = inverse_diffusion_operation(occluded_50,Y_mod, Z_mod)
recovered_img_50 = inverse_permute_image(reverse_diffusion_50, traversal_order)

# Compare with original plain image
ssim_12 = calculate_ssim(image_array, recovered_img_12)
ssim_25 = calculate_ssim(image_array, recovered_img_25)
ssim_50 = calculate_ssim(image_array, recovered_img_50)

show_imgs_2(recovered_image,recovered_img_12,recovered_img_25,recovered_img_50)

print(f"\n\nSSIM after 12.5% occlusion: {ssim_12:.3f}")
print(f"SSIM after 25% occlusion: {ssim_25:.3f}")
print(f"SSIM after 50% occlusion: {ssim_50:.3f}")







''' ___________________ Noise  attack ___________________ '''  #  -----------------  check with mam
"""
def manual_salt_pepper_noise(image, percent, seed=42):
    h, w = image.shape
    total_pixels = h * w
    
    random.seed(seed)
    
    # Total noisy pixels = percent of total pixels
    noisy_pixels = int(total_pixels * percent)
    
    # Split into salt and pepper (50% each)
    salt_pixels = noisy_pixels // 2
    pepper_pixels = noisy_pixels - salt_pixels  # Handle odd numbers
    
    # Apply Salt (255)
    salt_indices = random.sample(range(total_pixels), salt_pixels)
    for k in salt_indices:
        i, j = k // w, k % w
        image[i][j] = 255
    
    # Apply Pepper (0)
    pepper_indices = random.sample(range(total_pixels - salt_pixels), pepper_pixels)
    for k in pepper_indices:
        i, j = k // w, k % w
        image[i][j] = 0
    
    return image


'''def manual_salt_noise(image, percent, seed=42):
    h, w = image.shape
    total_pixels = h * w
    
    # Set seed for reproducibility
    random.seed(seed)

    # Calculate the number of salt pixels and ensure it's an integer
    pepper_pixels = int((total_pixels * percent) // 2)

    print(f"\nTotal pixels : {total_pixels}\npepperpixels : {pepper_pixels}")
    
    # Generate unique random indices
    noisy_indices = random.sample(range(total_pixels), pepper_pixels)
    
    # Apply salt noise
    for k in noisy_indices:
        i = k // w  # Calculate row index
        j = k % w   # Calculate column index
        image[i][j] = 0
    
    return image
'''





#  must use onle leene_256 for this exercise
encrypted_image_1       # encrypted leena img

# Add noise at 12.5%, 25%, 50% levels
noisy_12 = manual_salt_pepper_noise(encrypted_image_1, 0.0025) # 12.5
noisy_25 = manual_salt_pepper_noise(encrypted_image_1, 0.005) # 25
noisy_50 = manual_salt_pepper_noise(encrypted_image_1, 0.01) # 50

show_image_from_array(noisy_12,"12.5% Noise induced Cipher Img")
show_image_from_array(noisy_25,"25% Noise induced Cipher Img")
show_image_from_array(noisy_50,"50% Noise induced Cipher Img")

# Decrypt the updatedcipher img's
reverse_diffusion_12 = inverse_diffusion_operation(noisy_12,Y_mod, Z_mod)
recovered_img_12 = inverse_permute_image(reverse_diffusion_12, traversal_order)

reverse_diffusion_25 = inverse_diffusion_operation(noisy_25,Y_mod, Z_mod)
recovered_img_25 = inverse_permute_image(reverse_diffusion_25, traversal_order)

reverse_diffusion_50 = inverse_diffusion_operation(noisy_50,Y_mod, Z_mod)
recovered_img_50 = inverse_permute_image(reverse_diffusion_50, traversal_order)

# Compare with original plain image
ssim_12 = calculate_ssim(image_array, recovered_img_12)
ssim_25 = calculate_ssim(image_array, recovered_img_25)
ssim_50 = calculate_ssim(image_array, recovered_img_50)

show_imgs_3(recovered_image,recovered_img_12,recovered_img_25,recovered_img_50)

print(f"\n\nSSIM after 12.5% occlusion: {ssim_12:.3f}")
print(f"SSIM after 25% occlusion: {ssim_25:.3f}")
print(f"SSIM after 50% occlusion: {ssim_50:.3f}")

"""

def add_salt_and_pepper_noise(image, prob):
    noisy_img = np.copy(image)
    rnd = np.random.rand(*image.shape)
    noisy_img[rnd < prob / 2] = 0
    noisy_img[rnd > 1 - prob / 2] = 255
    return noisy_img.astype(np.uint8)

def display_decrypted_under_noise(cipher_image, E1, E2, traversal_order, original_image):
    noise_levels = [0.0025,0.005,0.010]
    decrypted_outputs = []

    for prob in noise_levels:
        noisy_cipher = add_salt_and_pepper_noise(cipher_image, prob)
        decrypted = inverse_diffusion_operation(noisy_cipher, E1, E2)
        recovered = inverse_permute_image(decrypted, traversal_order)
        decrypted_outputs.append(recovered.astype(np.uint8))

    # Show the outputs in a 1-row subplot like the reference
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    labels = ["(a) 12.5% noise", "(b) 25% noise", "(c) 50% noise"]

    for i in range(3):
        axs[i].imshow(decrypted_outputs[i], cmap="gray", vmin=0, vmax=255)
        axs[i].set_title(labels[i])
        axs[i].axis("off")

    plt.tight_layout()
    plt.show()

display_decrypted_under_noise(encrypted_image_1, Y_mod, Z_mod, traversal_order, image_array)



