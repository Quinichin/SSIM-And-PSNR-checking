import argparse
import csv
import os
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.signal import convolve2d


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def load_image(image_path):
    """Load an image as an RGB float64 array."""
    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64)


def gaussian_kernel(size=11, sigma=1.5):
    center = size // 2
    x = np.arange(size) - center
    y = np.arange(size) - center
    xx, yy = np.meshgrid(x, y)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)


def gaussian_filter(image, kernel):
    """Apply a Gaussian kernel to a grayscale or RGB image."""
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)

    if image.ndim == 2:
        return convolve2d(image, kernel, mode="same", boundary="symm")

    if image.ndim == 3:
        filtered = np.zeros_like(image, dtype=np.float64)
        for channel in range(image.shape[2]):
            filtered[:, :, channel] = convolve2d(
                image[:, :, channel],
                kernel,
                mode="same",
                boundary="symm",
            )
        return filtered

    raise ValueError("Unsupported image dimensions.")


def calculate_ssim(image1, image2):
    if image1.shape != image2.shape:
        raise ValueError(
            f"Image dimensions do not match: {image1.shape} vs {image2.shape}"
        )

    data_range = 255.0
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    kernel = gaussian_kernel(size=11, sigma=1.5)

    mu1 = gaussian_filter(image1, kernel)
    mu2 = gaussian_filter(image2, kernel)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = gaussian_filter(image1 ** 2, kernel) - mu1_sq
    sigma2_sq = gaussian_filter(image2 ** 2, kernel) - mu2_sq
    sigma12 = gaussian_filter(image1 * image2, kernel) - mu1_mu2

    numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (
        sigma1_sq + sigma2_sq + c2
    )

    ssim_map = numerator / denominator
    if ssim_map.ndim == 3:
        ssim_map = np.mean(ssim_map, axis=2)

    return float(np.mean(ssim_map)), ssim_map


def calculate_mse_psnr(image1, image2):
    if image1.shape != image2.shape:
        raise ValueError(
            f"Image dimensions do not match: {image1.shape} vs {image2.shape}"
        )

    squared_error = (image1 - image2) ** 2
    mse = float(np.mean(squared_error))
    mse_map = np.mean(squared_error, axis=2)

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = float(10 * np.log10((255.0 ** 2) / mse))

    return mse, psnr, mse_map


def measure_performance(image1, image2):
    """Calculate image-quality metrics without resource monitoring."""
    score, ssim_map = calculate_ssim(image1, image2)
    mse, psnr, mse_map = calculate_mse_psnr(image1, image2)
    return {
        "ssim": score,
        "ssim_map": ssim_map,
        "mse": mse,
        "psnr": psnr,
        "mse_map": mse_map,
    }


def create_comparison_chart(image1, image2, metrics, name1, name2, output_path):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(image1.astype(np.uint8))
    axes[0].set_title(name1)
    axes[0].axis("off")

    axes[1].imshow(image2.astype(np.uint8))
    axes[1].set_title(name2)
    axes[1].axis("off")

    ssim_result = axes[2].imshow(
        metrics["ssim_map"], cmap="coolwarm", vmin=-1, vmax=1
    )
    axes[2].set_title("SSIM Map")
    axes[2].axis("off")
    fig.colorbar(ssim_result, ax=axes[2], fraction=0.046, pad=0.04)

    mse_result = axes[3].imshow(metrics["mse_map"], cmap="magma")
    axes[3].set_title("MSE Error Map")
    axes[3].axis("off")
    fig.colorbar(mse_result, ax=axes[3], fraction=0.046, pad=0.04)

    psnr_text = (
        "Infinity" if np.isinf(metrics["psnr"]) else f'{metrics["psnr"]:.2f} dB'
    )
    fig.suptitle(
        f"SSIM: {metrics['ssim']:.4f} | "
        f"MSE: {metrics['mse']:.2f} | PSNR: {psnr_text}",
        fontsize=14,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare every pair of images in one input folder."
    )
    parser.add_argument(
        "input_folder",
        help="Folder containing the images, e.g. input/beast or input/monkey",
    )
    args = parser.parse_args()

    project_folder = os.path.dirname(os.path.abspath(__file__))
    input_folder = os.path.abspath(
        os.path.join(project_folder, args.input_folder)
        if not os.path.isabs(args.input_folder)
        else args.input_folder
    )

    if not os.path.isdir(input_folder):
        raise FileNotFoundError(f"Input folder does not exist: {input_folder}")

    folder_name = os.path.basename(os.path.normpath(input_folder))
    output_folder = os.path.join(project_folder, "output", folder_name)
    os.makedirs(output_folder, exist_ok=True)

    filenames = sorted(
        filename
        for filename in os.listdir(input_folder)
        if filename.lower().endswith(IMAGE_EXTENSIONS)
        and os.path.isfile(os.path.join(input_folder, filename))
    )

    if len(filenames) < 2:
        raise ValueError(
            f"Put at least two images in '{input_folder}' to compare them."
        )

    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Found {len(filenames)} images.")
    print("Each image will be compared with every other image.")

    images = {}
    for filename in filenames:
        path = os.path.join(input_folder, filename)
        images[filename] = load_image(path)
        print(f"Loaded: {filename} ({images[filename].shape})")

    results = []
    total_pairs = len(filenames) * (len(filenames) - 1) // 2
    print(f"\nRunning {total_pairs} pairwise comparisons...")

    for pair_number, (filename1, filename2) in enumerate(
        combinations(filenames, 2), start=1
    ):
        image1 = images[filename1]
        image2 = images[filename2]
        name1 = os.path.splitext(filename1)[0]
        name2 = os.path.splitext(filename2)[0]
        pair_name = f"{name1}_vs_{name2}"

        print(f"\n[{pair_number}/{total_pairs}] {filename1} vs {filename2}")

        if image1.shape != image2.shape:
            print(
                "Skipped: image dimensions do not match "
                f"({image1.shape} vs {image2.shape})."
            )
            continue

        metrics = measure_performance(image1, image2)
        psnr_text = (
            "Infinity"
            if np.isinf(metrics["psnr"])
            else f'{metrics["psnr"]:.2f} dB'
        )

        print(f'SSIM: {metrics["ssim"]:.4f}')
        print(f'MSE: {metrics["mse"]:.2f}')
        print(f'PSNR: {psnr_text}')

        results.append(
            {
                "Image 1": filename1,
                "Image 2": filename2,
                "SSIM": round(metrics["ssim"], 4),
                "MSE": round(metrics["mse"], 4),
                "PSNR (dB)": (
                    "Infinity"
                    if np.isinf(metrics["psnr"])
                    else round(metrics["psnr"], 4)
                ),
            }
        )

        chart_path = os.path.join(output_folder, f"comparison_{pair_name}.png")
        create_comparison_chart(
            image1, image2, metrics, filename1, filename2, chart_path
        )

    csv_path = os.path.join(output_folder, "performance_results.csv")
    if results:
        fieldnames = list(results[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"\nCSV results saved: {csv_path}")
    else:
        print("\nNo comparisons were completed. Check that images have matching sizes.")

    print("\n----------------------------------------")
    print("ALL COMPARISONS COMPLETED!")
    print("----------------------------------------")


if __name__ == "__main__":
    main()
