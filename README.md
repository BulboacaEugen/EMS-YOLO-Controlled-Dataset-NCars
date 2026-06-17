# EMS-YOLO Controlled Dataset: N-Cars Temporal Resolution Study

This repository contains the code and documentation for constructing a **controlled event-based dataset** from the public Prophesee N-Cars dataset. This controlled experiment is designed to isolate and evaluate the temporal representation mechanics used in **EMS-YOLO** (*Deep Directly-Trained Spiking Neural Networks for Object Detection*, Zhu et al., 2023).

---

## 1. Scientific Motivation & Hypothesis

EMS-YOLO converts asynchronous event camera streams into a sequence of $T$ stacked binary frames to feed a directly-trained Spiking Neural Network (SNN). The paper's primary claim for energy efficiency rests on using a small number of steps ($T = 4$ or $T = 5$). 

To evaluate the validity of this temporal representation without the confounding noise of full bounding-box detection, we construct a controlled binary classification dataset by applying EMS-YOLO's event-to-frame encoding on the **N-Cars dataset** (Sironi et al., 2018).

We test the **Temporal Resolution Hypothesis**:
- A low number of bins (e.g., $T=4$) preserves sufficient spatial and motion information to separate objects (cars) from the background.
- The representation density and information content scale monotonically as a function of the temporal steps $T$, matching the SNN's performance scaling.

### Why N-Cars?
1. **Domain Consistency**: It utilizes the same Prophesee ATIS (304x240) sensor characteristics as the Gen1 Automotive dataset evaluated in the EMS-YOLO paper.
2. **Isolated Variables**: Each N-Cars sample is a short (100ms), isolated sequence with a binary classification label. This allows us to study classification separability and active pixel density without bounding-box coordinates or multi-class detection noise.

---

## 2. Dataset Construction Pipeline

1. **Temporal Slicing**: Each 100ms raw sequence of events is partitioned into $T$ equal temporal bins, where $T \in \{1, 2, 4, 6\}$.
2. **Polarity Accumulation**: Events inside each bin are mapped to a static frame. Neutral silent pixels are encoded as grey (`127`), ON events (brightness increments) as white (`255`), and OFF events (brightness decrements) as black (`0`).
3. **Controlled Manipulation**: Four parallel splits of the dataset are generated. Since the underlying event sequences and labels remain identical, the temporal resolution $T$ is the only active variable in the experiment.

---

## 3. How to Run the Google Colab Notebook

Since the raw N-Cars dataset is large and public, it is not hosted directly in this repository. Follow these steps to mount Google Drive and run the pipeline:

### Step 1: Download N-Cars
Download the raw N-Cars dataset archive (`Prophesee_Dataset_n_cars.7z`) from the official Prophesee distribution or academic sharing links.

### Step 2: Upload to Google Drive
Upload the `.7z` archive to your Google Drive under a folder named `ncars/`. The path in your drive should look like:
`My Drive/ncars/Prophesee_Dataset_n_cars.7z`

### Step 3: Open and Run the Notebook
1. Open the [ncars_controlled_dataset.ipynb](ncars_controlled_dataset.ipynb) notebook in Google Colab.
2. Run the cells sequentially. The notebook will:
   - Mount your Google Drive.
   - Copy the `.7z` file to the Colab local fast SSD runtime and extract it.
   - Parse raw events using a **pure Python/NumPy parser** (bypassing the need for complex `metavision_sdk` compiled wrappers).
   - Slice and encode the dataset for $T \in \{1, 2, 4, 6\}$.
   - Generate side-by-side spatio-temporal visualizations (`fig1_t_resolution.png`).
   - Plot active pixel density decay curves across $T$ values (`fig2_density_decay.png`).
   - Package the processed `.npy` tensors and metadata into a compressed `ncars_controlled_dataset.zip` archive.

---

## 4. Output Figures & Takeaways

### Visual Slicing Comparison
The notebook generates a side-by-side comparison of the first frame slice for both classes across different $T$ values:
- **Takeaway**: Lower $T$ values compress more motion into a single frame, leading to higher contrast but blurred boundaries. Higher $T$ values resolve precise spatial outlines at the cost of sparser event counts per frame.

### Active Pixel Density Decay
The quantitative decay chart plots the active pixel fraction against $T$:
- **Takeaway**: The density of active spikes per frame decays monotonically as $T$ increases. This isolates the trade-off between temporal granularity and spike sparsity, which directly governs SNN energy consumption.

---

## 5. References
- Zhu et al., *EMS-YOLO: Deep Directly-Trained Spiking Neural Networks for Object Detection*, arXiv:2307.11411 (2023).
- Sironi et al., *HATS: Histograms of Averaged Time Surfaces*, CVPR (2018).
