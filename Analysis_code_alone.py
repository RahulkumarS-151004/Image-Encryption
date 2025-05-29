
import numpy as np
from PIL import Image
import random
import cv2
import hashlib
import heapq
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from skimage import img_as_float
from skimage.color import rgb2gray
from scipy.signal import correlate2d
from skimage.metrics import structural_similarity as ssim




    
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















'''---------------- func to find the ENTROPY  ---------------------'''  # verified 
def calculate_shannon_entropy(image):
    # Flatten the image to a 1D array
    pixels = image.flatten()

    # Compute histogram (256 bins for 8-bit grayscale images)
    hist, _ = np.histogram(pixels, bins=256, range=(0,256))

    # Normalize histogram to get probabilities
    total = np.sum(hist)
    if total == 0:
        return 0  # Edge case: empty image or all pixels = 0
    pdf = hist / total
    # Filter out zero probabilities to avoid log2(0)
    pdf_nonzero = pdf[pdf > 0]

    # Compute Shannon entropy
    entropy = -np.sum(pdf_nonzero * np.log2(pdf_nonzero))
    return entropy




'''---------------- func to find the PSNR & MSE---------------------'''  # ________________ verified
#    MSE. The lower the error, the more "similar" the two images are.
def calculate_mse(original, encrypted):
    """Compute the Mean Square Error (MSE) between two images."""
    mse = np.mean((original - encrypted) ** 2)
    return mse

def calculate_psnr(original, encrypted, bit_depth=8):
    mse = calculate_mse(original, encrypted)
    if mse == 0:
        return float('inf')  # If MSE is zero, PSNR is infinite (no distortion)
    
    max_pixel_value = (2 ** bit_depth) - 1     #  max_pixel_squared = (2 ** (bit_depth - 1)) ** 2
    psnr = 10 * np.log10((max_pixel_value ** 2) / mse)   #   psnr = 10 * np.log10(max_pixel_squared / mse)
    return psnr

'''def calculate_psnr(original, processed):
    mse = np.mean((original - processed) ** 2)
    if mse == 0:
        return float('inf')  # No noise (perfect match)
    
    max_pixel = 255.0
    psnr = 10 * np.log10((max_pixel ** 2) / mse)
    return psnr
    '''







'''________ Func to find the adjacent corelation for 3 direction ___________''' # ________________ verified
# pearson mathces the function in base paper
def adjacent_pixel_correlation(img1_array,title="Adjacent Pixel Correlation Analysis"):
    
    # Get adjacent pixel pairs in different directions
    x, y = img1_array.shape
    
    # Ensure input is 2D and float
    if img1_array.ndim != 2:
        raise ValueError("Input must be a 2D grayscale image array.")

    img_array = img1_array.astype(float)
    
    # Horizontal (Left-Right)
    horizontal_x = img_array[:, :-1].flatten()
    horizontal_y = img_array[:, 1:].flatten()

    # Vertical (Top-Bottom)
    vertical_x = img_array[:-1, :].flatten()
    vertical_y = img_array[1:, :].flatten()

    # Diagonal (Top-Left to Bottom-Right)
    diagonal_x = img_array[:-1, :-1].flatten()
    diagonal_y = img_array[1:, 1:].flatten()

    # Compute Pearson correlation coefficients
    corr_horizontal, _ = pearsonr(horizontal_x, horizontal_y)
    corr_vertical, _ = pearsonr(vertical_x, vertical_y)
    corr_diagonal, _ = pearsonr(diagonal_x, diagonal_y)

    print(f"\tHorizontal correlation: {corr_horizontal:.5f}".expandtabs(6))
    print(f"\tVertical correlation: {corr_vertical:.5f}".expandtabs(6))
    print(f"\tDiagonal correlation: {corr_diagonal:.5f}\n".expandtabs(6))

    # Plot scatter diagrams
    fig, axs = plt.subplots(1, 3, figsize=(12,4))

    # Set the overall title for all plots
    fig.suptitle(title)

    axs[0].scatter(horizontal_x[:5000], horizontal_y[:5000], s=1, color='blue', alpha=0.5)
    axs[0].set_title(f"Horizontal Correlation: {corr_horizontal:.5f}")
    axs[0].set_xlabel("X - axis") # Pixel Intensity i
    axs[0].set_ylabel("Y - axis") #  Pixel Intensity i+1

    axs[1].scatter(vertical_x[:5000], vertical_y[:5000], s=1, color='red', alpha=0.5)
    axs[1].set_title(f"Vertical Correlation: {corr_vertical:.5f}")
    axs[1].set_xlabel("X - axis") # Pixel Intensity i
    axs[1].set_ylabel("Y - axis") # Pixel Intensity i + 1

    axs[2].scatter(diagonal_x[:5000], diagonal_y[:5000], s=1, color='green', alpha=0.5)
    axs[2].set_title(f"Diagonal Correlation: {corr_diagonal:.5f}")
    axs[2].set_xlabel("X - axis") # Pixel Intensity i
    axs[2].set_ylabel("Y - axis") # Pixel Intensity i+1

    # Adjust layout to fit the title
    plt.tight_layout()
    plt.show()




'''---------------- Func for finding the cross corelation b/w PI & CI  ---------------------''' # ________________ verified
def cross_correlation_analysis(plain_array, encrypted_array, title="Cross-Correlation Analysis"):

    # Flatten both images to 1D arrays
    x = plain_array.flatten().astype(float)
    y = encrypted_array.flatten().astype(float)
    
    # Calculate covariance
    covariance = np.cov(x, y)[0, 1]  # [0,1] gives Cov(x,y)
    
    # Calculate variances
    var_x = np.var(x)
    var_y = np.var(y)
    
    # Compute correlation coefficient using the formula
    if var_x == 0 or var_y == 0:
        correlation_coefficient = 0  # Handle zero-variance edge case
    else:
        correlation_coefficient = covariance / (np.sqrt(var_x) * np.sqrt(var_y))

    # below also results same
    # correlation_coefficient = np.corrcoef(plain_array.flatten(), encrypted_array.flatten())[0, 1]
    print(f"Cross-Correlation Coefficient: {correlation_coefficient:.5f}\n")

    '''
    # Normalize images for correlation calculation
    plain_norm = plain_array.astype(np.float32) - np.mean(plain_array)
    encrypted_norm = encrypted_array.astype(np.float32) - np.mean(encrypted_array)

    # Compute cross-correlation
    cross_corr = correlate2d(plain_norm, encrypted_norm, mode='same', boundary='symm')

    # Normalize cross-correlation values
    cross_corr /= (np.std(plain_array) * np.std(encrypted_array) * plain_array.size)
    '''
    '''# Display results
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    # Overall title
    fig.suptitle(title)

    axs[0].imshow(plain_array, cmap='gray')
    axs[0].set_title("Plain Image", fontsize=14)
    axs[0].axis("off")

    axs[1].imshow(encrypted_array, cmap='gray')
    axs[1].set_title("Encrypted Image", fontsize=14)
    axs[1].axis("off")

    im = axs[2].imshow(cross_corr, cmap='jet')
    axs[2].set_title("Cross-Correlation Map", fontsize=14)
    axs[2].axis("off")

    # Add colorbar
    fig.colorbar(im, ax=axs[2], fraction=0.046, pad=0.04)
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()
    '''





#  SSIM. The higher the value, the more "similar" the two images are.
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

'''def calculate_ssim(image_plain, image_encrypted):
    # Ensure the images are in floating point format (0 to 1 range)
    image_plain = img_as_float(image_plain)
    image_encrypted = img_as_float(image_encrypted)
    # Compute SSIM with data_range=1.0 for floating point images
    ssim_value, _ = ssim(image_plain, image_encrypted, full=True, data_range=1.0)
    
    return ssim_value
'''




















'''___________ Func to performthe Histogram analysis _____________'''  # ________________ verified
def histogram_analysis(image, title="Histogram Analysis"):
    """
    Compute and display the histogram of the given image.
    
    Parameters:
        image (numpy.ndarray): The input image (grayscale).
        title (str): Title for the histogram plot.
    """
    # Ensure pixel values are 0–255
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)  # If normalized to [0, 1]
    # Flatten the image array to get pixel intensity values
    pixel_values = image.flatten()
    
    # Plot the histogram
    plt.figure(figsize=(8, 5))
    plt.hist(pixel_values, bins=256, range=(0, 256), color='blue', alpha=0.7, edgecolor='black')
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()












''' ---------------- Histogram deviation analysis ----------------''' # ________________ verified 
def histogram_deviation(plain_array, cipher_array, title="Histogram Deviation Analysis"):
    # Compute histograms (256 bins for grayscale)
    plain_hist, _ = np.histogram(plain_array.flatten(), bins=256, range=[0, 256])
    cipher_hist, _ = np.histogram(cipher_array.flatten(), bins=256, range=[0, 256])

    # Compute absolute deviations
    deviation = np.abs(plain_hist - cipher_hist)

    # Plot histograms
    fig, axs = plt.subplots(3, 1, figsize=(12, 5))

    # Overall title
    fig.suptitle(title)

    axs[0].bar(range(256), plain_hist, color='blue', alpha=0.7, label="Plain Image Histogram")
    axs[0].set_title("Histogram of Plain Image", fontsize=14)
    axs[0].set_xlim([0, 255])
    axs[0].set_ylabel("Pixel Count")
    axs[0].legend()

    axs[1].bar(range(256), cipher_hist, color='red', alpha=0.7, label="Cipher Image Histogram")
    axs[1].set_title("Histogram of Cipher Image", fontsize=14)
    axs[1].set_xlim([0, 255])
    axs[1].set_ylabel("Pixel Count")
    axs[1].legend()

    axs[2].bar(range(256), deviation, color='purple', alpha=0.7, label="Histogram Deviation")
    axs[2].set_title("Histogram Deviation (Plain vs Cipher)", fontsize=14)
    axs[2].set_xlim([0, 255])
    axs[2].set_xlabel("Pixel Intensity")
    axs[2].set_ylabel("Deviation")
    axs[2].legend()

    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


    # Extract d_0 (first bin) and d_255 (last bin)
    d0 = deviation[0]
    d255 = deviation[-1]

    # Compute middle deviations (d1 to d254)
    middle_deviations = deviation[1:-1]

    # Apply formula: (d0 + d255)/2 + sum(d1 to d254)
    total_deviation = (d0 + d255) / 2 + np.sum(middle_deviations)

    # Normalize by total pixels (M*N)
    m, n = plain_array.shape
    DH = total_deviation / (m * n)

    # Plotting code remains the same...

    # Print result (no percentage)
    print(f"\nHistogram Deviation (DH): {DH:.4f}\n")
'''def histogram_deviation(plain_array, cipher_array, title="Histogram Deviation Analysis"):

    # Compute histograms (256 bins for grayscale)
    plain_hist, _ = np.histogram(plain_array.flatten(), bins=256, range=[0, 256])
    cipher_hist, _ = np.histogram(cipher_array.flatten(), bins=256, range=[0, 256])

    # Compute histogram deviation
    deviation = np.abs(plain_hist - cipher_hist)

    # Plot histograms
    fig, axs = plt.subplots(3, 1, figsize=(12, 5))

    # Overall title
    fig.suptitle(title)

    axs[0].bar(range(256), plain_hist, color='blue', alpha=0.7, label="Plain Image Histogram")
    axs[0].set_title("Histogram of Plain Image", fontsize=14)
    axs[0].set_xlim([0, 255])
    axs[0].set_ylabel("Pixel Count")
    axs[0].legend()

    axs[1].bar(range(256), cipher_hist, color='red', alpha=0.7, label="Cipher Image Histogram")
    axs[1].set_title("Histogram of Cipher Image", fontsize=14)
    axs[1].set_xlim([0, 255])
    axs[1].set_ylabel("Pixel Count")
    axs[1].legend()

    axs[2].bar(range(256), deviation, color='purple', alpha=0.7, label="Histogram Deviation")
    axs[2].set_title("Histogram Deviation (Plain vs Cipher)", fontsize=14)
    axs[2].set_xlim([0, 255])
    axs[2].set_xlabel("Pixel Intensity")
    axs[2].set_ylabel("Deviation")
    axs[2].legend()

    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

    # Compute total histogram deviation percentage
    total_deviation = np.sum(deviation) / np.sum(plain_hist) * 100
    print(f"\nTotal Histogram Deviation: {total_deviation:.2f}%\n")
'''









''' -------------------- Func to find the NPCR  ---------------------------- '''
def compute_npcr(image1, image2):
    """
    Calculate the Number of Pixel Change Rate (NPCR) between two images.

    Parameters:
        image1 (np.array): The first image array.
        image2 (np.array): The second image array.

    Returns:
        float: NPCR value as a percentage.
    """
    # Ensure the images have the same shape
    if image1.shape != image2.shape:
        raise ValueError("Images must have the same dimensions and number of channels.")

    # Compute the difference mask (True where pixels differ)
    difference = image1 != image2

    # Count the number of pixels that are different
    num_diff_pixels = np.count_nonzero(difference)

    # Total number of pixels
    total_pixels = image1.size

    # Calculate NPCR
    npcr = (num_diff_pixels / total_pixels) * 100
    return npcr


''' -------------------- Func to find the UACI  ---------------------------- '''
def compute_uaci(image1, image2):
    """
    Calculate the Unified Average Changing Intensity (UACI) between two images.

    Parameters:
        image1 (np.array): The first image array.
        image2 (np.array): The second image array.

    Returns:
        float: UACI value as a percentage.
    """
    
    # Ensure the images have the same shape
    if image1.shape != image2.shape:
        raise ValueError("Images must have the same dimensions and number of channels.")
    
    # Convert images to float for precise calculation
    image1_float = image1.astype(np.float64)
    image2_float = image2.astype(np.float64)
    
    # Compute the absolute difference between the two images
    diff = np.abs(image1_float - image2_float)
    
    # Normalize by the maximum possible pixel value (255 for 8-bit images)
    max_value = 255.0
    normalized_diff = diff / max_value
    
    # Calculate UACI: average the normalized differences and convert to percentage
    uaci = (np.sum(normalized_diff) / image1.size) * 100
    return uaci


''' _______________ Func to show multiple imgs ____________ '''
def show_imgs(Org_img,CI_img,DI_img):
    # Display images with titles
    axes[0].imshow(Org_img, cmap="gray")
    axes[0].set_title("Plain Baboon Image")
    axes[0].axis("off")  # Hide axes

    axes[1].imshow(CI_img, cmap="gray")
    axes[1].set_title("Encrypted Baboon Image")
    axes[1].axis("off")

    axes[2].imshow(DI_img, cmap="gray")
    axes[2].set_title("Decrypted Baboon Image")
    axes[2].axis("off")

    # Show the figure
    plt.tight_layout()
    plt.show()








file_path=r"C:\Users\paran\OneDrive\Desktop\MIni --- projt to show 2 Mam\Analysis images\baboon__256_gray.tiff"

# Load and display the original image.
image_array,M,N = load_image(file_path)

# White pixel  ( for grayscale and changes for the 3 channel img __ i/p's ) ______  0 - BLACK --- 255 - WHITE 
image_array_modi =  image_array.copy()
image_array_modi[0,0] = 255  # (image_array_modi[0, 0] + 1) % 256  # Modify first pixel alone for the NPCR & UACI


show_image_from_array(image_array, "Original Image")
show_image_from_array(image_array_modi, "Modified Org Img")

K,bits=compute_sha3_hash(image_array)
K_modi,bits_m=compute_sha3_hash(image_array_modi)

p1, p2, p3, p4 = compute_parameters(K)
p1_m, p2_m, p3_m, p4_m = compute_parameters(K_modi)

# Corrected variable usage
x_mod = normalize_parameter(p1)
y_mod = normalize_parameter(p2)
z_mod = normalize_parameter(p3)


x_mod_m = normalize_parameter(p1_m)
y_mod_m = normalize_parameter(p2_m)
z_mod_m = normalize_parameter(p3_m)


# for analysis we consider the following value as the initial values of the lorenz map
x_mod,y_mod,z_mod=0.023154673,0.0175686547,0.056147382
x_mod_m,y_mod_m,z_mod_m=0.023154673,0.0175686547,0.056147382



X_val, Y_val, Z_val = lorenz_attractor(x_mod, y_mod, z_mod, M*N)

X_val_m, Y_val_m, Z_val_m = lorenz_attractor(x_mod_m, y_mod_m, z_mod_m, M*N) # ___________ for analysis



X=np.array(reshape_to_matrix(X_val, M, N) )   
Y=np.array(reshape_to_matrix(Y_val, M, N) ) 
Z=np.array(reshape_to_matrix(Z_val, M, N) ) 

X_m=np.array(reshape_to_matrix(X_val_m, M, N) )    # ___________ for analysis
Y_m=np.array(reshape_to_matrix(Y_val_m, M, N) )   # ___________ for analysis
Z_m=np.array(reshape_to_matrix(Z_val_m, M, N) )   # ___________ for analysis






X_mod = update_chaotic_matrices(X)
Y_mod = update_chaotic_matrices(Y)
Z_mod = update_chaotic_matrices(Z)

X_mod_m = update_chaotic_matrices(X_m)   # ___________ for analysis
Y_mod_m = update_chaotic_matrices(Y_m)   # ___________ for analysis
Z_mod_m = update_chaotic_matrices(Z_m)   # ___________ for analysis




traversal_order = random_graph_traversal(X_mod, p4)

traversal_order_m = random_graph_traversal(X_mod_m, p4_m)   # ___________ for analysis



print("\nSENDER SIDE\nPermutation started....!")
# Permuted image 
permuted_image = permute_image(image_array, traversal_order)
pi_modi = permute_image(image_array_modi,traversal_order_m) # --------------------- for analysis
#show_image_from_array(permuted_image, "Permuted Image")

print("Diffusion started....!")
# cyper image
encrypted_image_1 = diffusion_operation(permuted_image, Y_mod, Z_mod)
en_img_modi = diffusion_operation(pi_modi,Y_mod_m, Z_mod_m) # --------------------- for analysis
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




print("\n\t\t______________________ Analysis alone < Simulationresults > _____________________")


# Load and display the Cipher received image
Org_img = image_array
CI_img  = encrypted_image_1
CI_img_2 = en_img_modi
DI_img = recovered_image

# Create subplots (1 row, 3 columns)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))  # Adjust the figure size as needed

show_imgs(Org_img,CI_img,DI_img)

print("Original pixel value:", image_array[0, 0])  
print("Modified Org pixel value:", image_array_modi[0, 0])  
print("Encrypted original pixel:", CI_img[0, 0])  
print("Encrypted modified Org pixel:", CI_img_2[0, 0])  



# suma to find the difference from the org img to the decrypted img
diff = np.abs(Org_img.astype(np.float32) - DI_img.astype(np.float32))
max_diff = np.max(diff)
if max_diff <= 1:
    print(f"\n✅ Reconstruction successful (within ±1 gray level) = {max_diff}.")
else:
    print(f"\n⚠ Data differs by up to {max_diff} gray levels!")


# computed b/w org and decrypted / cipher images to Measure How Much the cipher/decrypted img  Differs from the Original
mse = np.mean((Org_img - DI_img) ** 2)
print("\nMSE of Org vs Decrypt img's : ",mse)
#mse = np.mean((Org_img - CI_img) ** 2)
#print("\nMSE of Org vs Cipher img's : ",mse)

''' ___ 4.1 ___'''
#________________  key space analysis


''' ___ 4.2 ___'''
# ________________ Key Sensitivity analysis --- seperate code
 

''' ___ 4.3 ___'''
histogram_analysis(Org_img,"Histogram analyis for PLain image ")
histogram_analysis(CI_img,"Histogram of Encrypted Baboon image ")

''' ___ 4.4 ___'''
# only for the cipher img to find randomness and unpredictability of pixel values
ci_entropy = calculate_shannon_entropy(CI_img)
org_entropy=calculate_shannon_entropy(Org_img)
print(f"Image Entropies : \n\tOrg_img = {org_entropy:.4f} bits  ____   CI_entropy = {ci_entropy:.4f} bits\n".expandtabs(6))

''' ___ 4.5.1 ___'''
print("\nAdjacent corelations for Org_img : ")
adjacent_pixel_correlation(Org_img,"Adjacent correlations for Orginal imgage :")
print("Adjacent corelations for CI_img : ")
adjacent_pixel_correlation(CI_img,"Adjacent correlations for Encrpted image :")


''' ___ 4.5.2 ___'''
cross_correlation_analysis(Org_img,CI_img,"Cross corelation Analysis b/w Plain and Encrypted Image")




''' ___ 4.6 ___'''
# check the NPCR>99 and uaic>33   
# NPCR measures how much the pixel values change between the original image and the encrypted image
#npcr=compute_npcr(Org_img, CI_img)
#print("\nNPCR value of Org vs Ciper img : ",npcr)
# UACI measures the average intensity change between the original and encrypted images
#uaci=compute_uaci(Org_img,CI_img)
#print("UACI value of Org vs Ciper img : ",uaci)

npcr=compute_npcr(CI_img, CI_img_2)
print("\nNPCR value b/w 2 Ciper img's : ",npcr)
uaci=compute_uaci(CI_img, CI_img_2)
print("UACI value b/w 2 Ciper img's : ",uaci)

#       If these values differ only at one pixel, your diffusion step is failing.


''' ___ 4.7 ___'''
# The difference between the pixel intensity values of the plain and decrypted   images are used to calculated the PSNR values
#mse=calculate_mse(Org_img, DI_img)
#print("\nMSE value of Org vs Decrypt img's : ",mse)
#mse=calculate_mse(Org_img, CI_img)
#print("\nMSE value Org vs Cipher img's : ",mse)

#psnr=calculate_psnr(Org_img, DI_img)
#print("\nPSNR value of Org vs Decrypt img's : ",psnr)
psnr=calculate_psnr(Org_img, CI_img)
print("\nPSNR value Org vs Cipher img's : ",psnr)



''' ___ 4.8 ___'''
histogram_deviation(Org_img,CI_img)


''' ___ 4.9 ___'''
# Calculate SSIM 4 org and Cipher images
ssim_result = calculate_ssim(CI_img, Org_img)  
print(f"\nSSIM value 4 ci vs org: {ssim_result}")

#ssim_result = calculate_ssim(DI_img, Org_img)  
#print(f"\nSSIM value  4 org vs decry : {ssim_result}")


''' ___ 4.10 ___'''
#  Occlusion and noise attack ___________________ seperate code


''' ___ 4.11 ___'''
# NIST SP800-22 Test
 

''' ___ 4.12 ___'''
# Resistance to Classic Attacks 
