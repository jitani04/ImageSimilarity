# Image Similarity Search Pipeline

A content-based image retrieval (CBIR) pipeline that takes a query image of a
consumer-electronics product and returns the five most visually similar images
from a reference database. Built and run in Google Colab.

**Supported product categories:** phones, smartwatches, laptops, mice, and headphones.

## How it works

1. **Data preparation** — installs dependencies, mounts Google Drive, and builds the image dataset.
2. **Query input** — the user uploads a query image.
3. **Detection & cropping** — YOLOv8 (Ultralytics) detects the product and crops it out; the crop is padded and resized to a square so the aspect ratio is preserved.
4. **Embedding & retrieval** — a vision transformer (CLIP/ViT) encodes each image into a feature vector, and cosine similarity ranks the database against the query to return the top-5 matches.

## Tech stack

PyTorch, torchvision, Ultralytics YOLOv8, Hugging Face Transformers (CLIP/ViT),
OpenCV, PIL, NumPy, pandas, Google Colab.

## Usage

Open `Final_Image_Search_Pipeline_(Optimized).ipynb` in Google Colab, run the
setup cell, then upload a query image when prompted. The notebook displays the
cropped query alongside its five nearest neighbors.
