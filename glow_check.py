
import os
import csv
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt
from skimage.color import rgb2lab, deltaE_ciede2000


# ============================================================
# 1. SETTINGS
# ============================================================

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")

ORIGINAL_NAME = "original.png"
MASK_NAME = "object_mask.png"

# If None, compare glow colors against the average detected
# glow color (color uniformity).
#
# Otherwise, specify the intended RGB glow color.
# Example: TARGET_GLOW_COLOR = (0, 100, 255)
TARGET_GLOW_COLOR = None

SSIM_WINDOW_SIGMA = 1.5
SSIM_DATA_RANGE = 255.0

# Minimum positive brightness difference to detect glow.
GLOW_THRESHOLD = 1.0

# Glow radius is measured where brightness reaches 5%
# of the maximum brightness increase.
RADIUS_THRESHOLD = 0.05

# Distance range for brightness falloff graph.
MAX_FALLOFF_DISTANCE = 100

# Distance between brightness measurements.
FALLOFF_STEP = 1


# ============================================================
# 2. IMAGE LOADING
# ============================================================

def load_image(image_path):
    """Load an image as an RGB float64 array."""

    with Image.open(image_path) as image:
        return np.asarray(
            image.convert("RGB"),
            dtype=np.float64
        )


def load_mask(mask_path, image_shape):
    """Load a binary object mask. White = object."""

    with Image.open(mask_path) as image:
        image = image.convert("L")
        mask = np.asarray(image)

    if mask.shape != image_shape[:2]:
        raise ValueError(
            f"Mask dimensions {mask.shape} do not match "
            f"image dimensions {image_shape[:2]}."
        )

    return mask > 127


def save_image(array, output_path):
    """Save an image array."""

    Image.fromarray(array).save(output_path)


# ============================================================
# 3. IMAGE CONVERSION
# ============================================================

def rgb_to_grayscale(image):
    """Convert RGB image to grayscale luminance."""

    return (
        0.2126 * image[:, :, 0]
        + 0.7152 * image[:, :, 1]
        + 0.0722 * image[:, :, 2]
    )


def rgb_to_lab(image):
    """Convert RGB image to CIE Lab."""

    return rgb2lab(
        np.clip(image, 0, 255) / 255.0
    )


# ============================================================
# 4. SSIM
# ============================================================

def calculate_ssim(image1, image2):

    if image1.shape != image2.shape:
        raise ValueError("Image dimensions do not match.")

    c1 = (0.01 * SSIM_DATA_RANGE) ** 2
    c2 = (0.03 * SSIM_DATA_RANGE) ** 2

    # Calculate grayscale SSIM.
    image1 = rgb_to_grayscale(image1)
    image2 = rgb_to_grayscale(image2)

    mu1 = gaussian_filter(
        image1,
        sigma=SSIM_WINDOW_SIGMA
    )

    mu2 = gaussian_filter(
        image2,
        sigma=SSIM_WINDOW_SIGMA
    )

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        gaussian_filter(image1 ** 2, sigma=SSIM_WINDOW_SIGMA)
        - mu1_sq
    )

    sigma2_sq = (
        gaussian_filter(image2 ** 2, sigma=SSIM_WINDOW_SIGMA)
        - mu2_sq
    )

    sigma12 = (
        gaussian_filter(image1 * image2, sigma=SSIM_WINDOW_SIGMA)
        - mu1_mu2
    )

    numerator = (
        (2 * mu1_mu2 + c1)
        * (2 * sigma12 + c2)
    )

    denominator = (
        (mu1_sq + mu2_sq + c1)
        * (sigma1_sq + sigma2_sq + c2)
    )

    ssim_map = numerator / np.maximum(
        denominator, 1e-12
    )

    return float(np.mean(ssim_map)), ssim_map


# ============================================================
# 5. MSE AND PSNR
# ============================================================

def calculate_mse_psnr(image1, image2):

    squared_error = (image1 - image2) ** 2

    mse = float(np.mean(squared_error))

    mse_map = np.mean(
        squared_error,
        axis=2
    )

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = float(
            10 * np.log10((255.0 ** 2) / mse)
        )

    return mse, psnr, mse_map


# ============================================================
# 6. GLOW MASK AND DISTANCE
# ============================================================

def estimate_object_mask(original, processed):
    """
    Estimate the original object region from the original image.

    This is only a fallback. A manually supplied object_mask.png
    is more reliable.
    """

    original_gray = rgb_to_grayscale(original)
    processed_gray = rgb_to_grayscale(processed)

    difference = np.abs(
        processed_gray - original_gray
    )

    # Pixels that remain mostly unchanged are treated as object
    # candidates. This is only a rough approximation.
    unchanged = difference < 1.0

    # Use the original image's foreground brightness variation
    # to avoid treating a uniformly dark background as an object.
    foreground = original_gray > np.percentile(
        original_gray, 60
    )

    estimated = unchanged & foreground

    if np.sum(estimated) < 10:
        raise ValueError(
            "Could not reliably estimate object mask. "
            "Please provide object_mask.png."
        )

    return estimated


def calculate_distance_map(object_mask):
    """
    Calculate distance from every background pixel
    to the nearest object pixel.
    """

    background = ~object_mask

    return distance_transform_edt(background)


# ============================================================
# 7. GLOW INTENSITY
# ============================================================

def calculate_glow_intensity(
    original,
    processed,
    glow_region
):

    original_gray = rgb_to_grayscale(original)
    processed_gray = rgb_to_grayscale(processed)

    difference = processed_gray - original_gray

    positive_difference = np.maximum(
        difference, 0
    )

    values = positive_difference[glow_region]

    if len(values) == 0:
        return 0.0, 0.0, 0.0

    average_increase = np.mean(values)
    maximum_increase = np.max(values)

    average_brightness = np.mean(
        processed_gray[glow_region]
    )

    return (
        float(average_increase),
        float(maximum_increase),
        float(average_brightness)
    )


# ============================================================
# 8. GLOW SPREAD
# ============================================================

def calculate_glow_radius(
    difference,
    glow_region,
    distance_map
):

    positive_difference = np.maximum(
        difference, 0
    )

    values = positive_difference[glow_region]

    if len(values) == 0:
        return 0.0

    maximum = np.max(values)

    if maximum <= 0:
        return 0.0

    threshold = maximum * RADIUS_THRESHOLD

    visible_glow = (
        glow_region
        & (positive_difference >= threshold)
    )

    if not np.any(visible_glow):
        return 0.0

    radius = np.max(
        distance_map[visible_glow]
    )

    return float(radius)


# ============================================================
# 9. BRIGHTNESS FALLOFF
# ============================================================

def calculate_brightness_falloff(
    original,
    processed,
    distance_map,
    background_mask
):

    original_gray = rgb_to_grayscale(original)
    processed_gray = rgb_to_grayscale(processed)

    difference = (
        processed_gray - original_gray
    )

    distances = []
    brightness_values = []

    for distance in range(
        FALLOFF_STEP,
        MAX_FALLOFF_DISTANCE + 1,
        FALLOFF_STEP
    ):

        region = (
            background_mask
            & (distance_map >= distance)
            & (distance_map < distance + FALLOFF_STEP)
        )

        if np.any(region):

            # Include zero-change pixels in the band.
            # This avoids overstating glow brightness.
            average = np.mean(
                np.maximum(difference[region], 0)
            )

            distances.append(distance)
            brightness_values.append(float(average))

    if len(brightness_values) < 2:
        return distances, brightness_values, 0.0

    # Average absolute change between consecutive
    # brightness measurements.
    gradient = np.diff(brightness_values)

    falloff_smoothness = float(
        np.mean(np.abs(gradient))
    )

    return (
        distances,
        brightness_values,
        falloff_smoothness
    )


# ============================================================
# 10. COLOR CONSISTENCY
# ============================================================

def calculate_color_consistency(
    processed,
    glow_region
):

    if not np.any(glow_region):
        return 0.0, 0.0

    processed_lab = rgb_to_lab(processed)

    glow_lab = processed_lab[glow_region]

    if TARGET_GLOW_COLOR is not None:

        target_rgb = np.asarray(
            TARGET_GLOW_COLOR,
            dtype=np.float64
        ).reshape(1, 1, 3)

        target_lab = rgb_to_lab(target_rgb)[0, 0]

        target_array = np.broadcast_to(
            target_lab,
            glow_lab.shape
        )

        delta_e = deltaE_ciede2000(
            glow_lab,
            target_array
        )

    else:

        # Measure color consistency relative to
        # the median glow color.
        median_color = np.median(
            glow_lab,
            axis=0
        )

        median_array = np.broadcast_to(
            median_color,
            glow_lab.shape
        )

        delta_e = deltaE_ciede2000(
            glow_lab,
            median_array
        )

    average_delta_e = np.mean(delta_e)

    # Calculate average HSV saturation.
    hsv_image = np.asarray(
        Image.fromarray(
            np.clip(processed, 0, 255).astype(np.uint8)
        ).convert("HSV")
    )

    saturation = hsv_image[:, :, 1][glow_region]

    average_saturation = np.mean(saturation)

    return (
        float(average_delta_e),
        float(average_saturation)
    )


# ============================================================
# 11. SAVE SSIM AND MSE MAPS
# ============================================================

def save_metric_maps(
    ssim_map,
    mse_map,
    map_folder,
    image_name
):

    os.makedirs(map_folder, exist_ok=True)

    # SSIM map
    plt.figure(figsize=(8, 6))

    plt.imshow(
        ssim_map,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="SSIM")
    plt.title(f"SSIM Map - {image_name}")
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            map_folder,
            f"{image_name}_ssim_map.png"
        ),
        dpi=300
    )

    plt.close()

    # MSE map
    plt.figure(figsize=(8, 6))

    plt.imshow(
        mse_map,
        cmap="magma"
    )

    plt.colorbar(label="MSE")
    plt.title(f"MSE Error Map - {image_name}")
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            map_folder,
            f"{image_name}_mse_map.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# 12. SAVE FALL OFF GRAPH
# ============================================================

def save_falloff_graph(
    distances,
    brightness,
    output_folder,
    image_name
):

    plt.figure(figsize=(9, 5))

    plt.plot(
        distances,
        brightness,
        marker="o",
        markersize=3,
        label=image_name
    )

    plt.xlabel("Distance from Object Edge (pixels)")
    plt.ylabel("Average Brightness Increase")
    plt.title(f"Brightness Falloff - {image_name}")

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_folder,
            f"{image_name}_falloff.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# 13. PROCESS ONE GLOW IMAGE
# ============================================================

def process_glow_image(
    original,
    processed,
    object_mask,
    image_name,
    output_folder
):

    if original.shape != processed.shape:
        raise ValueError(
            f"Image dimensions do not match: "
            f"{original.shape} vs {processed.shape}"
        )

    original_gray = rgb_to_grayscale(original)
    processed_gray = rgb_to_grayscale(processed)

    # SSIM
    ssim_score, ssim_map = calculate_ssim(
        original,
        processed
    )

    # MSE and PSNR
    mse, psnr, mse_map = calculate_mse_psnr(
        original,
        processed
    )

    # Distance from original object
    background_mask = ~object_mask

    distance_map = calculate_distance_map(
        object_mask
    )

    # Positive brightness increase
    difference = (
        processed_gray - original_gray
    )

    positive_difference = np.maximum(
        difference, 0
    )

    # Glow pixels
    glow_region = (
        background_mask
        & (positive_difference > GLOW_THRESHOLD)
    )

    # Intensity
    average_increase, maximum_increase, average_brightness = (
        calculate_glow_intensity(
            original,
            processed,
            glow_region
        )
    )

    # Spread
    glow_radius = calculate_glow_radius(
        difference,
        glow_region,
        distance_map
    )

    # Falloff
    distances, brightness, falloff_smoothness = (
        calculate_brightness_falloff(
            original,
            processed,
            distance_map,
            background_mask
        )
    )

    # Color
    delta_e, saturation = calculate_color_consistency(
        processed,
        glow_region
    )

    # Output folders
    map_folder = os.path.join(
        output_folder,
        "maps"
    )

    falloff_folder = os.path.join(
        output_folder,
        "glow_analysis"
    )

    os.makedirs(map_folder, exist_ok=True)
    os.makedirs(falloff_folder, exist_ok=True)

    # Save maps
    save_metric_maps(
        ssim_map,
        mse_map,
        map_folder,
        image_name
    )

    # Save falloff graph
    save_falloff_graph(
        distances,
        brightness,
        falloff_folder,
        image_name
    )

    # Return measurements
    return {
        "Image": image_name,
        "SSIM": ssim_score,
        "MSE": mse,
        "PSNR (dB)": psnr,
        "Average Brightness Increase": average_increase,
        "Maximum Brightness Increase": maximum_increase,
        "Average Glow Brightness": average_brightness,
        "Glow Radius (px)": glow_radius,
        "Falloff Smoothness": falloff_smoothness,
        "Average Delta E": delta_e,
        "Average Saturation": saturation
    }


# ============================================================
# 14. PROCESS ONE INPUT FOLDER
# ============================================================

def process_folder(input_folder, output_folder):

    print("\n========================================")
    print(f"PROCESSING: {input_folder}")
    print("========================================")

    original_path = os.path.join(
        input_folder,
        ORIGINAL_NAME
    )

    if not os.path.isfile(original_path):
        print("Skipped: original.png not found.")
        return []

    original = load_image(original_path)

    mask_path = os.path.join(
        input_folder,
        MASK_NAME
    )

    # Get all images except original and mask.
    filenames = sorted(
        filename
        for filename in os.listdir(input_folder)
        if filename.lower().endswith(IMAGE_EXTENSIONS)
        and filename.lower() not in (
            ORIGINAL_NAME.lower(),
            MASK_NAME.lower()
        )
        and os.path.isfile(
            os.path.join(input_folder, filename)
        )
    )

    if not filenames:
        print("No glow images found.")
        return []

    folder_results = []

    for number, filename in enumerate(filenames, start=1):

        image_name = os.path.splitext(filename)[0]

        image_path = os.path.join(
            input_folder,
            filename
        )

        print(
            f"\n[{number}/{len(filenames)}] "
            f"Processing {filename}"
        )

        try:

            processed = load_image(image_path)

            if processed.shape != original.shape:
                print("Skipped: image dimensions do not match.")
                continue

            # Load mask or estimate it.
            if os.path.isfile(mask_path):

                object_mask = load_mask(
                    mask_path,
                    original.shape
                )

            else:

                print(
                    "Warning: object_mask.png not found. "
                    "Estimating object region."
                )

                object_mask = estimate_object_mask(
                    original,
                    processed
                )

            result = process_glow_image(
                original,
                processed,
                object_mask,
                image_name,
                output_folder
            )

            result["Folder"] = os.path.basename(
                os.path.normpath(input_folder)
            )

            folder_results.append(result)

            print(f"SSIM: {result['SSIM']:.4f}")
            print(f"MSE: {result['MSE']:.4f}")

            psnr_text = (
                "Infinity"
                if np.isinf(result["PSNR (dB)"])
                else f"{result['PSNR (dB)']:.4f}"
            )

            print(f"PSNR: {psnr_text}")
            print(
                f"Glow radius: "
                f"{result['Glow Radius (px)']:.2f} px"
            )

        except Exception as error:

            print(
                f"Error processing {filename}: {error}"
            )

    # Save CSV for this folder.
    if folder_results:

        csv_path = os.path.join(
            output_folder,
            "final_results.csv"
        )

        df = pd.DataFrame(folder_results)

        df.to_csv(
            csv_path,
            index=False,
            float_format="%.6f"
        )

    print(f"\nFinal CSV saved: {csv_path}")


# ============================================================
# 15. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Glow visual quality comparison with "
            "SSIM, MSE, PSNR and four glow measurements."
        )
    )

    parser.add_argument(
        "input_folder",
        nargs="?",
        default="input",
        help="Root input folder containing image-set folders."
    )

    args = parser.parse_args()

    project_folder = os.path.dirname(
        os.path.abspath(__file__)
    )

    input_root = os.path.abspath(
        os.path.join(
            project_folder,
            args.input_folder
        )
        if not os.path.isabs(args.input_folder)
        else args.input_folder
    )

    output_root = os.path.join(
        project_folder,
        "output"
    )

    if not os.path.isdir(input_root):
        raise FileNotFoundError(
            f"Input folder not found: {input_root}"
        )

    os.makedirs(output_root, exist_ok=True)

    all_results = []

    # Find all directories containing original.png.
    image_folders = []

    for root, dirs, files in os.walk(input_root):

        dirs.sort()

        if ORIGINAL_NAME.lower() in (
            filename.lower() for filename in files
        ):
            image_folders.append(root)

    if not image_folders:
        print("No folders containing original.png were found.")
        return

    print(f"Found {len(image_folders)} image-set folders.")

    for input_folder in sorted(image_folders):

        relative_path = os.path.relpath(
            input_folder,
            input_root
        )

        output_folder = os.path.join(
            output_root,
            relative_path
        )

        os.makedirs(
            output_folder,
            exist_ok=True
        )

        results = process_folder(
            input_folder,
            output_folder
        )

        all_results.extend(results)

    # Save combined CSV for all folders.
    if all_results:

        final_csv = os.path.join(
            output_root,
            "final_results.csv"
        )

        final_df = pd.DataFrame(all_results)

        final_df.to_csv(
            final_csv,
            index=False,
            float_format="%.6f"
        )

        print("\n========================================")
        print("ALL GLOW COMPARISONS COMPLETED!")
        print("========================================")

        print(
            f"Total images processed: {len(all_results)}"
        )

        print(
            f"Final CSV saved: {final_csv}"
        )

    else:

        print("No images were successfully processed.")


if __name__ == "__main__":
    main()
