# FFT Compression Lab

FFT Compression Lab is an interactive Streamlit app that demonstrates image compression using the Fast Fourier Transform (FFT). You can upload an image, control how much frequency data to keep, and instantly see quality changes with metrics and charts.

## Features

- Upload JPG, JPEG, or PNG images from the sidebar
- Control compression with a Data to Keep (%) slider
- View original and compressed images side by side
- See quality metrics: PSNR, MSE, Data Removed, Data Kept
- Visualize frequency spectrum (log magnitude)
- View a quality vs compression PSNR curve
- Download the compressed result as a PNG file

## Installation

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run The App

```bash
streamlit run app.py
```

Then open the local URL shown in terminal (usually http://localhost:8501).

## How To Use

1. Run the app.
2. Upload an image from the sidebar.
3. Move Data to Keep (%) to adjust compression strength.
4. Check metrics and visual comparison.
5. Optionally enable Frequency Spectrum.
6. Download the compressed PNG.

## How FFT Compression Works

This project compresses an image in the frequency domain:

1. Split the RGB image into 3 channels.
2. Apply 2D FFT on each channel.
3. Compute frequency magnitudes.
4. Keep only the strongest frequencies based on keep_fraction.
5. Set weaker frequencies to zero.
6. Apply inverse FFT to reconstruct each channel.
7. Stack reconstructed channels back into an RGB image.

Intuition:
- Strong frequency components carry most visible structure.
- Removing weaker components reduces data and can preserve visual quality.

## Metrics

- MSE (Mean Squared Error): lower is better.
- PSNR (Peak Signal-to-Noise Ratio): higher is better.
- Data Removed (%): how much frequency data was removed.
- Data Kept (%): how much frequency data was retained.

Rule of thumb: PSNR above about 30 dB is usually visually good.

## Project Structure

- [app.py](app.py): Streamlit UI, upload flow, compression control, charts, and download.
- [src/fft_core.py](src/fft_core.py): FFT compression and spectrum computation.
- [src/metrics.py](src/metrics.py): MSE, PSNR, and summary report helpers.
- [src/utils.py](src/utils.py): image loading/saving and format conversion helpers.
- [test.ipynb](test.ipynb): notebook-based experimentation and testing.
- [assets](assets): sample/static assets.
- [outputs](outputs): output artifacts folder.

## Troubleshooting

### 1) NameError or variable not defined in Streamlit
- Ensure an image is uploaded before compression-dependent sections run.
- Restart Streamlit after code changes:

```bash
streamlit run app.py
```

### 2) Import errors after installing packages
- Verify VS Code/terminal is using the same virtual environment.
- On Windows PowerShell, activate your venv before running commands:

```powershell
& .\venv\Scripts\Activate.ps1
```

### 3) App does not start
- Confirm dependencies installed successfully.
- Try upgrading pip and reinstalling:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Notes

- The root app entry point is [app.py](app.py).

