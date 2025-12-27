# OWL-ViT Image Annotation Tool

This project is a zero-shot image annotation system using OWL-ViT (Vision Transformer for Open-World Localization).
Users can provide natural language prompts and automatically generate bounding boxes and labels for images.

## Features
- Natural language driven object detection
- Batch image processing using ZIP upload
- Bounding box visualization
- Export annotations as CSV, JSON and YOLO dataset format
- Fine-tuning pipeline with custom datasets

## Tech Stack
Python, PyTorch, Transformers, Streamlit, OpenCV

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
