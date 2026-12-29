# Particle Size & Object Analyzer

A Streamlit app that finds particles in an image, measures them and shows their size distribution. It is built mainly for electron microscope images.

It has two detection methods: a YOLOv8n-seg model that I fine-tuned on electron microscopy data, and a classical OpenCV Watershed method to compare against.

**[Try the live demo](https://particle-size-analyzer-w9rg3yvspvxzvmgpsdjfex.streamlit.app/)** · [Model weights](https://github.com/rajatdarkzole555-blip/Particle-Size-Analyzer/releases/tag/v1.0-weights)

![App overview](assets/app_overview.png)

## What it does

- **Segments particles** with YOLOv8n-seg (default) or Watershed, with sliders to adjust each one.
- **Ignores cut-off particles** that touch the image border, so they don't pull the sizes down. You can turn this off.
- **Converts pixels to µm or mm** using a known scale, a scale bar, or a reference object of known size.
- **Shows the size distribution** with D10, D50 (median), D90 and span, weighted by number or by volume (d³).
- **Exports to CSV** with units in the column names.

![Particle size distribution](assets/psd_histogram.png)

## Results

### Segmentation accuracy

Measured on 99 test images that were not used for training.

| Metric | Score |
| :--- | :---: |
| Mask precision | 0.918 |
| Mask recall | 0.899 |
| Mask mAP@50 | 0.936 |
| Mask mAP@50-95 | 0.703 |

### Sizing accuracy: YOLO vs Watershed

Both methods were compared on 30 test images containing 916 particles (3 to 119 per image). Errors are averages per image; lower is better.

| Metric | Watershed | YOLOv8n-seg |
| :--- | :---: | :---: |
| Particle count error | 64.0% | **14.8%** |
| Median count error | 69.1% | **4.0%** |
| D50 error | 57.8% | **6.7%** |
| Median D50 error | 21.9% | **2.2%** |
| Count R² | −1.16 | **0.984** |
| D50 R² | 0.393 | **0.949** |
| Images with at least one detection | 26 of 30 | **30 of 30** |
| Time per image | **22 ms** | 170 ms |

Watershed's D50 figures cover only the 26 images where it detected something. Times depend on your hardware.

Running the same benchmark on all 74 test images that qualify (at least 3 complete particles) gave a count error of 11.3% and a D50 error of 4.6% for YOLO, against 53.4% and 45.1% for Watershed.

![Count and D50 parity plot](assets/benchmark_parity.png)

**About the comparison:** Watershed ran with one fixed setting (`dist_ratio=0.5`) and was not tuned per image. The benchmark also guesses whether the background is light or dark, and it sometimes guesses wrong on low-contrast images, such as `Sample4_(low_contrast).png`. With tuning, Watershed would likely do better. On some clean, high-contrast images it already gets the exact count.

## Model training

I fine-tuned a COCO-pretrained `yolov8n-seg` model on the [EMPS dataset](https://github.com/by256/emps) using a Google Colab T4 GPU.

- **Data:** 465 images, split into 312 for training, 54 for validation and 99 for testing. The official test set is unchanged.
- **Settings:** image size 640, batch size 16, up to 60 epochs with early stopping (patience 15), mixed precision.
- **Augmentation:** rotation up to 180°, horizontal and vertical flips, mosaic (0.8) and brightness changes (0.3).

The trained weights (about 7 MB) download automatically the first time you use YOLO.

## Limitations

- The YOLO model was trained and tested only on electron microscope images. Its results on ordinary colour photos (coins, candies) are not verified, so check the overlay or use Watershed.
- YOLO can still fail. In the 30-image benchmark, it found 10 particles instead of 4 in one image, and 8 instead of 19 in another.
- Watershed struggles with uneven lighting, noisy backgrounds and images that mix very small and very large particles.
- Sizes are equivalent circle diameters (2 × √(area / π)) from a 2D image. Volume weighting assumes roughly spherical particles, so rods and clumps will be less accurate.

## Run it locally

You need Python 3.10 or newer.

```bash
git clone https://github.com/rajatdarkzole555-blip/Particle-Size-Analyzer.git
cd Particle-Size-Analyzer

python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the benchmark

1. Download the [EMPS dataset](https://github.com/by256/emps) into `data/emps/`.
2. Prepare the data and run the evaluation:

```bash
python training/prepare_emps_yolo.py
python benchmark_code/evaluate.py
```

Results are saved in `benchmarks/`. To test all 74 qualifying images, set `N_BENCHMARK_IMAGES = 1000` in `evaluate.py`.

## Credits

The fine-tuned YOLOv8n-seg model is trained on the [EMPS dataset](https://github.com/by256/emps) (MIT License), and the electron microscopy sample images come from its held-out test set.

> B. Yildirim and J. M. Cole, "Bayesian Particle Instance Segmentation for Electron Microscopy Image Quantification", *J. Chem. Inf. Model.*, 2021, 61(3), 1136–1149. https://doi.org/10.1021/acs.jcim.0c01455