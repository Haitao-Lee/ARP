import SimpleITK as sitk
import numpy as np
import os
from tqdm import tqdm
import shutil
from openpyxl import load_workbook
import pandas as pd
from scipy.ndimage import label
from pathlib import Path

def get_file_names(path, filetype):
    """
    Recursively find all files with the specified file type in a directory and its subdirectories.

    :param path: Root directory to start the search.
    :param filetype: The file extension (e.g., '.csv') to look for.
    :return: A list of full file paths for files with the specified file extension.
    """
    names = []
    for root, _, files in os.walk(path):
        for file in files:
            if file.endswith(filetype):
                # Use os.path.join to handle path concatenation across different OSes
                names.append(os.path.join(root, file))
    return names


def get_first_level_dirs(directory_path):
    """
    Return the full paths of all first-level subdirectories in the given directory.
    """
    # Convert string path to Path object (more convenient to work with)
    dir_path = Path(directory_path)
    
    # Check if the path exists
    if not dir_path.exists():
        print(f"Error: Path does not exist -> {directory_path}")
        return []
    
    # Check if it is actually a directory
    if not dir_path.is_dir():
        print(f"Error: This is not a directory -> {directory_path}")
        return []
    
    # Get all first-level subdirectories (directories only, no files)
    first_level_dirs = [p.resolve() for p in dir_path.iterdir() if p.is_dir()]
    
    # Sort the list for cleaner output (optional)
    first_level_dirs.sort()
    
    return first_level_dirs


def keep_largest_connected_component(mask):
    """
    Keep the largest connected component in a 3D binary mask.

    Args:
        mask (np.ndarray): A 3D binary array of shape (192, 192, 192) with values 0 or 1.

    Returns:
        np.ndarray: A binary array with only the largest connected component kept.
    """
    # Label connected components
    labeled, num_features = label(mask)
    
    if num_features == 0:
        return np.zeros_like(mask)
    
    # Count voxels in each component (excluding background label 0)
    counts = np.bincount(labeled.flat)[1:]  # Skip background
    largest_label = np.argmax(counts) + 1   # +1 to offset the skipped background

    # Keep only the largest component
    return (labeled == largest_label).astype(np.uint8)


def copy_and_rename(src_file_path, dest_folder_path, new_file_name):
    """
    Copy a file to the specified folder and rename it.
    
    :param src_file_path: Source file path
    :param dest_folder_path: Destination folder path
    :param new_file_name: New file name (including extension)
    """
    try:
        # Ensure the destination folder exists
        if not os.path.exists(dest_folder_path):
            os.makedirs(dest_folder_path)
        
        # Construct the full path for the destination file
        dest_file_path = os.path.join(dest_folder_path, new_file_name)
        
        # Use shutil.copy() to copy the file to the destination folder and rename it
        shutil.copy(src_file_path, dest_file_path)
        
        # print(f"File successfully copied and renamed to: {dest_file_path}")
    except IOError as e:
        print(f"Error occurred while copying the file: {e.strerror}")
    except Exception as e:
        print(f"An unknown error occurred: {e}")


def pad_image_to_size(image_np, target_size=(512, 512, 512)):
    """
    Pads a 3D NumPy array to the target size with zeros.

    Parameters:
    image_np (ndarray): A 3D NumPy array representing the image.
    target_size (tuple): The target size (x, y, z) to pad to.

    Returns:
    ndarray: The padded 3D NumPy array with the specified target size.
    """
    # Get the current size of the image
    current_size = image_np.shape
    
    # Create a new array filled with zeros of the target size
    padded_image_np = np.zeros(target_size, dtype=image_np.dtype)
    
    # Calculate the valid range for placing the original image
    start = [(target_size[i] - current_size[i]) // 2 for i in range(3)]
    end = [start[i] + current_size[i] for i in range(3)]
    
    # Place the original image in the center of the padded array
    padded_image_np[start[0]:end[0], start[1]:end[1], start[2]:end[2]] = image_np
    
    return padded_image_np



def crop_around_island(image, crop_size):
    """
    Crop an image around its non-zero "island" center with a specified crop size.

    Parameters:
    image (SimpleITK.Image): The input image.
    crop_size (tuple): Desired output size as (x_size, y_size, z_size).
    
    Returns:
    SimpleITK.Image: The cropped image.
    """
    image_np = sitk.GetArrayFromImage(image)  # Convert to NumPy array for easier manipulation

    # Find the non-zero voxel coordinates (the "island")
    non_zero_coords = np.argwhere(image_np != 0)

    if len(non_zero_coords) == 0:
        print("Warning: No non-zero voxels found in the image.")
        return None  # 或者返回原始图像或其他默认值

    # Calculate the center of the island
    center_of_mass = np.mean(non_zero_coords, axis=0).astype(int)

    # Crop size should be half on each side from the center
    crop_half_size = [size // 2 for size in crop_size]

    # Define the start and end indices for the crop
    start_indices = [max(0, center_of_mass[i] - crop_half_size[i]) for i in range(3)]
    end_indices = [min(image_np.shape[i], center_of_mass[i] + crop_half_size[i]) for i in range(3)]

    # Crop the image using the computed start and end indices
    cropped_np = image_np[
        start_indices[0]:end_indices[0],
        start_indices[1]:end_indices[1],
        start_indices[2]:end_indices[2]
    ]

    # Convert back to SimpleITK image
    cropped_image = sitk.GetImageFromArray(cropped_np)

    # Manually copy the metadata (spacing, origin, direction)
    cropped_image.SetSpacing(image.GetSpacing())
    cropped_image.SetOrigin(image.GetOrigin())
    cropped_image.SetDirection(image.GetDirection())
    return cropped_image


def crop_or_pad(array, target_size):
    """
    Crop or pad the given C x H x W numpy array to the target size.

    Parameters:
        array (numpy.ndarray): The input array of shape (C, H, W).
        target_size (tuple): The target size (target_C, target_H, target_W).

    Returns:
        numpy.ndarray: The resized array of shape (target_C, target_H, target_W).
    """
    C, H, W = array.shape
    target_C, target_H, target_W = target_size

    # Initialize the output array with zeros
    result = np.zeros(target_size, dtype=array.dtype)

    # Calculate the region to copy from the input array
    copy_C_start = max(0, (target_C - C) // 2)
    copy_C_end = copy_C_start + min(C, target_C)

    copy_H_start = max(0, (target_H - H) // 2)
    copy_H_end = copy_H_start + min(H, target_H)

    copy_W_start = max(0, (target_W - W) // 2)
    copy_W_end = copy_W_start + min(W, target_W)

    # Calculate the region to copy from the output array
    input_C_start = max(0, (C - target_C) // 2)
    input_C_end = input_C_start + min(C, target_C)

    input_H_start = max(0, (H - target_H) // 2)
    input_H_end = input_H_start + min(H, target_H)

    input_W_start = max(0, (W - target_W) // 2)
    input_W_end = input_W_start + min(W, target_W)

    # Copy the central region of the input array to the output array
    result[copy_C_start:copy_C_end, copy_H_start:copy_H_end, copy_W_start:copy_W_end] = \
        array[input_C_start:input_C_end, input_H_start:input_H_end, input_W_start:input_W_end]

    return result

def crop_around_center(image, crop_size):
    image_np = sitk.GetArrayFromImage(image)
    # print(np.sum(image_np==1))
    cropped_np = crop_or_pad(image_np, crop_size)
    # print(np.sum(cropped_np==1))
    cropped_np = keep_largest_connected_component(cropped_np)
    # print(np.sum(cropped_np==1))
    cropped_image = sitk.GetImageFromArray(cropped_np)
    cropped_image.SetSpacing(image.GetSpacing())
    cropped_image.SetOrigin(image.GetOrigin())
    cropped_image.SetDirection(image.GetDirection())
    return cropped_image


def register_images(fixed_image, moving_image):
    # Registers a moving image to a fixed image using SimpleITK.
    registration_method = sitk.ImageRegistrationMethod()
    registration_method.SetMetricAsMeanSquares()
    registration_method.SetOptimizerAsGradientDescent(learningRate=0.5, numberOfIterations=50, convergenceMinimumValue=1e-1, convergenceWindowSize=5)
    initial_transform = sitk.CenteredTransformInitializer(fixed_image, moving_image, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY)
    registration_method.SetInitialTransform(initial_transform, inPlace=False)
    registration_method.SetMetricSamplingStrategy(registration_method.RANDOM)
    registration_method.SetMetricSamplingPercentage(0.2)

    final_transform = registration_method.Execute(fixed_image, moving_image)

    resampled_image = sitk.Resample(moving_image, fixed_image, final_transform, sitk.sitkLinear, 0.0, moving_image.GetPixelID())
    
    return resampled_image



def resample_image(input_path, new_spacing=[0.2, 0.2, 0.2]):
    image = sitk.ReadImage(input_path)
    original_size = image.GetSize()
    original_spacing = image.GetSpacing()
    new_size = [
        int(round(original_size[0] * (original_spacing[0] / new_spacing[0]))),
        int(round(original_size[1] * (original_spacing[1] / new_spacing[1]))),
        int(round(original_size[2] * (original_spacing[2] / new_spacing[2])))
    ]

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(new_spacing)
    resample.SetSize(new_size)
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetDefaultPixelValue(0)
    resample.SetInterpolator(sitk.sitkNearestNeighbor)

    resampled_image = resample.Execute(image)
    return resampled_image


def resample_batch(input_dir, output_dir, new_spacing=[0.2, 0.2, 0.2]):
    """
    Resample a batch of .nii.gz images in a directory to the specified spacing.

    Parameters:
        input_dir (str): Directory containing the input .nii.gz files.
        output_dir (str): Directory to save the resampled .nii.gz files.
        new_spacing (list): The target spacing as [x, y, z].

    Returns:
        None
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for filename in os.listdir(input_dir):
        if filename.endswith(".nii.gz"):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            resample_image(input_path, output_path, new_spacing)


def read_nrrd_file(file_path):
    # Create reader
    reader = sitk.ImageFileReader()
    reader.SetImageIO("NrrdImageIO")  # Specify NRRD format
    reader.SetFileName(file_path)
    
    # Execute reading
    image = reader.Execute()
    
    # # Get basic information
    # print("Image Size:", image.GetSize())         # Image dimensions
    # print("Image Spacing:", image.GetSpacing())   # Voxel spacing
    # print("Image Origin:", image.GetOrigin())     # Image origin
    # print("Pixel Type:", sitk.GetPixelIDValueAsString(image.GetPixelID()))  # Pixel type
    
    # # Convert image to NumPy array (optional)
    # image_array = sitk.GetArrayFromImage(image)
    # print("Array Shape:", image_array.shape)
    
    return image


if __name__ == '__main__':
    # Load the Excel file and parse the 'combined' sheet
    xlsx = pd.ExcelFile('ARP.xlsx', engine='openpyxl')
    df = xlsx.parse('combined')
    
    # Define directories and parameters
    dataset_dir = './dataset'
    data_dir = './raw_dataset'
    crop_size = (192, 192, 192)
    internal_dir_list = []
    external_dir_list = []

    # Iterate through each row in the Excel sheet
    for index, row in df.iterrows():
        case = row.to_dict()
        year = case['year']
        case_num = case['number']
        diff = case['difficulty']
    
        # Construct the directory path for the current case
        case_dir = os.path.join(data_dir, f'{year}')
        
        # Iterate through directories in the case directory
        for name in os.listdir(case_dir):
            full_path = os.path.join(case_dir, name)
            
            # Check if the current path is a directory
            if os.path.isdir(full_path):
                try:
                    # Extract the case number from the directory name
                    num = int(name.split()[0])
                    
                    if num == case_num:
                        file_names = get_file_names(full_path, 'nii.gz')
                        pre_name = ''
                        post_name = ''
                        for file_name in file_names:
                            if 'PRE' in file_name:
                                pre_name = file_name
                            if 'POST' in file_name:
                                post_name = file_name  
                                
                        # Ensure both PRE and POST files exist
                        if os.path.isfile(pre_name) and os.path.isfile(post_name):
                            # Resample and crop the images
                            pre_image = resample_image(pre_name)
                            post_image = resample_image(post_name)
                            pre_crop = crop_around_center(pre_image, crop_size)
                            post_crop = crop_around_center(post_image, crop_size)          
                            # Save the processed images
                            output_dir = case_dir.replace('raw_dataset', 'dataset') + f'/{case_num}'
                            # file_dir.replace('raw_dataset', 'dataset')
                            os.makedirs(output_dir, exist_ok=True)
                            sitk.WriteImage(pre_crop, f'{output_dir}/PRE_{diff}.nii.gz')
                            sitk.WriteImage(post_crop, f'{output_dir}/POST_{diff}.nii.gz')
                            
                            # Categorize the output directory into external or internal lists
                            if 'RB' in output_dir or 'CPC' in output_dir:
                                external_dir_list.append(output_dir)
                            else:
                                internal_dir_list.append(output_dir)
                except (IndexError, ValueError):
                    # Skip the current directory if an error occurs
                    continue

    # Save the external and internal directory lists to text files
    with open('external_dir_list.txt', 'w') as external_file:
        for directory in external_dir_list:
            external_file.write(f"{directory}\n")
    
    with open('internal_dir_list.txt', 'w') as internal_file:
        for directory in internal_dir_list:
            internal_file.write(f"{directory}\n")
        

        
    
    # file_names = get_file_names('./data0301','nii.gz')
    # idx = 0
    # for _, file_name in tqdm(enumerate(file_names, 0), total=len(file_names) - 1, desc="\033[31mdata preprocessing:\033[0m"):
    #     if 'PRE' in file_name:
    #         pre_name = file_name
    #         post_name = file_name.replace('PRE', 'POST')
    #         if os.path.isfile(pre_name) and os.path.isfile(post_name):
    #             pre_image = resample_image(pre_name)
    #             post_image = resample_image(post_name)
    #             pre_crop = crop_around_center(pre_image, crop_size)
    #             post_crop = crop_around_center(post_image, crop_size)
    #             # post_regis = register_images(pre_crop, post_crop)
    #             if idx % 5 == 0:
    #                 # np.savez_compressed(f'./dataset/val/img/{idx}.npz', pre_crop)
    #                 # np.savez_compressed(f'./dataset/val/label/{idx}.npz', post_crop)
    #                 sitk.WriteImage(pre_crop, f'./dataset/val/img/{idx}.nii.gz')
    #                 sitk.WriteImage(post_crop, f'./dataset/val/label/{idx}.nii.gz')
    #             else:
    #                 # np.savez_compressed(f'./dataset/train/img/{idx}.npz', pre_crop)
    #                 # np.savez_compressed(f'./dataset/train/label/{idx}.npz', post_crop)
    #                 sitk.WriteImage(pre_crop, f'./dataset/train/img/{idx}.nii.gz')
    #                 sitk.WriteImage(post_crop, f'./dataset/train/label/{idx}.nii.gz')
    #             idx+=1
                
                
