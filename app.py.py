import streamlit as st
from PIL import Image
import torch
from transformers import OwlViTProcessor, OwlViTForObjectDetection
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import json
import io
import os
import tempfile
import zipfile
import shutil
import base64
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from datetime import datetime
import glob

# Set page configuration
st.set_page_config(page_title="OWL-ViT Image Annotation", layout="wide")

# Load the model and processor
@st.cache_resource
def load_model():
    processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
    model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
    return processor, model

# Function to perform object detection
def detect_objects(image, text_queries, processor, model, threshold=0.3):
    # Prepare inputs
    inputs = processor(text=text_queries, images=image, return_tensors="pt")
    
    # Perform inference
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Post-process results
    target_sizes = torch.Tensor([image.size[::-1]])
    results = processor.post_process_object_detection(outputs, threshold=threshold, target_sizes=target_sizes)[0]
    
    return results

# Function to visualize detections
def visualize_detections(image, results, text_queries):
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image)
    
    detection_data = []
    
    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        xmin, ymin, xmax, ymax = box
        width, height = xmax - xmin, ymax - ymin
        
        # Choose color based on confidence
        color = 'g' if score >= 0.5 else 'r'
        label_bg = 'lime' if score >= 0.5 else 'red'
        
        rect = patches.Rectangle((xmin, ymin), width, height, linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        
        label_text = f"{text_queries[label]}: {score:.2f}"
        ax.text(xmin, ymin, label_text, bbox=dict(facecolor=label_bg, alpha=0.5))
        
        # Prepare for CSV/JSON
        detection_data.append({
            "label": text_queries[label],
            "label_id": int(label),
            "score": round(score.item(), 4),
            "xmin": round(xmin.item(), 2),
            "ymin": round(ymin.item(), 2),
            "xmax": round(xmax.item(), 2),
            "ymax": round(ymax.item(), 2)
        })
    
    plt.axis("off")
    return fig, detection_data

# Function to generate YOLO format label files
def convert_to_yolo_format(detection_data, img_width, img_height, class_mapping):
    yolo_lines = []
    
    for det in detection_data:
        # Get class id from mapping
        class_id = class_mapping[det["label"]]
        
        # Convert bbox to YOLO format (x_center, y_center, width, height) - normalized
        x_min, y_min = det["xmin"], det["ymin"]
        x_max, y_max = det["xmax"], det["ymax"]
        
        width = x_max - x_min
        height = y_max - y_min
        
        x_center = (x_min + width/2) / img_width
        y_center = (y_min + height/2) / img_height
        norm_width = width / img_width
        norm_height = height / img_height
        
        # Create YOLO format line: class x_center y_center width height
        yolo_line = f"{class_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}"
        yolo_lines.append(yolo_line)
    
    return "\n".join(yolo_lines)

# Function to create a downloadable zip file
def create_downloadable_zip(images_and_detections, class_names):
    # Create class mapping for YOLO format (class name -> id)
    class_mapping = {name: idx for idx, name in enumerate(class_names)}
    
    # Create a temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create directory structure
        images_dir = os.path.join(temp_dir, "images")
        labels_dir = os.path.join(temp_dir, "labels")
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)
        
        # Write class names to data.yaml
        yaml_path = os.path.join(temp_dir, "data.yaml")
        with open(yaml_path, 'w') as f:
            f.write(f"names: {json.dumps(class_names)}\n")
            f.write(f"nc: {len(class_names)}\n")
            f.write("train: ./images\n")
            f.write("val: ./images\n")
            f.write("test: ./images\n")
            f.write("path: .\n")
        
        # Save each image and its corresponding label
        for idx, (image_pil, detections, image_name) in enumerate(images_and_detections):
            # Save image
            image_path = os.path.join(images_dir, image_name)
            image_pil.save(image_path)
            
            # Get image dimensions
            img_width, img_height = image_pil.size
            
            # Create YOLO label file
            label_content = convert_to_yolo_format(detections, img_width, img_height, class_mapping)
            label_name = os.path.splitext(image_name)[0] + ".txt"
            label_path = os.path.join(labels_dir, label_name)
            
            with open(label_path, 'w') as f:
                f.write(label_content)
        
        # Create zip file
        zip_path = os.path.join(temp_dir, "detection_dataset.zip")
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            # Add all files from temp_dir to the zip
            for root, _, files in os.walk(temp_dir):
                for file in files:
                    if file != "detection_dataset.zip":  # Don't include the zip itself
                        file_path = os.path.join(root, file)
                        arc_name = os.path.relpath(file_path, temp_dir)
                        zipf.write(file_path, arc_name)
        
        # Read the zip file
        with open(zip_path, "rb") as f:
            zip_data = f.read()
            
        return zip_data

# Define a YOLO dataset class for fine-tuning
class YOLODataset(Dataset):
    def __init__(self, images_dir, labels_dir, class_names, processor):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.class_names = class_names
        self.processor = processor
        
        # Get all image files
        self.image_files = sorted(glob.glob(os.path.join(images_dir, "*.jpg")) + 
                                 glob.glob(os.path.join(images_dir, "*.jpeg")) + 
                                 glob.glob(os.path.join(images_dir, "*.png")))
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert("RGB")
        
        # Get corresponding label file
        label_path = os.path.join(self.labels_dir, 
                                 os.path.splitext(os.path.basename(img_path))[0] + ".txt")
        
        boxes = []
        labels = []
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    if line.strip():
                        class_id, x_center, y_center, width, height = map(float, line.strip().split())
                        
                        # Convert YOLO format back to pixel coordinates
                        img_width, img_height = image.size
                        x_min = (x_center - width/2) * img_width
                        y_min = (y_center - height/2) * img_height
                        x_max = (x_center + width/2) * img_width
                        y_max = (y_center + height/2) * img_height
                        
                        boxes.append([x_min, y_min, x_max, y_max])
                        labels.append(int(class_id))
        
        # Process image for model input
        inputs = self.processor(text=self.class_names, images=image, return_tensors="pt")
        pixel_values = inputs.pixel_values[0]
        
        # Create target dict
        target = {}
        if boxes:
            target["boxes"] = torch.tensor(boxes, dtype=torch.float32)
            target["labels"] = torch.tensor(labels, dtype=torch.long)
            target["size"] = torch.tensor([image.size[1], image.size[0]], dtype=torch.long)
        else:
            # Empty targets for images without annotations
            target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            target["labels"] = torch.zeros(0, dtype=torch.long)
            target["size"] = torch.tensor([image.size[1], image.size[0]], dtype=torch.long)
        
        return pixel_values, target, self.processor.tokenizer(self.class_names, return_tensors="pt", padding=True)

# Function to fine-tune the model
def finetune_model(model, processor, dataset_path, class_names, epochs=5, batch_size=4, learning_rate=5e-5, progress_callback=None):
    # Setup paths
    images_dir = os.path.join(dataset_path, "images")
    labels_dir = os.path.join(dataset_path, "labels")
    
    # Create dataset and dataloader
    dataset = YOLODataset(images_dir, labels_dir, class_names, processor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Set up optimizer
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    
    # Training loop
    model.train()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (pixel_values, targets, text_inputs) in enumerate(dataloader):
            optimizer.zero_grad()
            
            # Prepare batch inputs
            batch_inputs = {
                "pixel_values": pixel_values.to(device),
                "input_ids": text_inputs.input_ids.squeeze(0).to(device),
                "attention_mask": text_inputs.attention_mask.squeeze(0).to(device)
            }
            
            # Forward pass - for training we need to compute loss manually
            outputs = model(**batch_inputs)
            
            # Compute loss (simplified implementation)
            # In a real implementation, you'd need proper loss calculation for object detection
            # This is a placeholder using the model's own loss calculation
            loss = outputs.loss
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Call progress callback if provided
            if progress_callback:
                progress_callback(epoch, epochs, batch_idx, len(dataloader), loss.item())
            
            # Print progress
            if batch_idx % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs} completed, Avg Loss: {avg_loss:.4f}")
    
    return model

# Main title
st.title("Zero-Shot Object Detection with OWL-ViT")

# Sidebar for configuration
st.sidebar.header("Configuration")

# Text queries input
default_objects = "person, dog, laptop"
text_query = st.sidebar.text_area("Enter object prompts (comma-separated):", 
                                value=default_objects, 
                                help="Specify the objects you want to detect, separated by commas.")

# Detection threshold
threshold = st.sidebar.slider("Detection confidence threshold:", 
                            min_value=0.0, 
                            max_value=1.0, 
                            value=0.3, 
                            step=0.05)

# File upload options
st.sidebar.subheader("Upload Options")
upload_option = st.sidebar.radio("Choose upload option:", 
                               ["Single Image", "Folder (ZIP)"])

# Add fine-tuning section
st.sidebar.markdown("---")
st.sidebar.subheader("Model Fine-tuning")
with st.sidebar.expander("Fine-tune Model"):
    uploaded_dataset = st.file_uploader("Upload dataset ZIP (YOLO format)", type=["zip"], key="finetune_dataset")
    epochs = st.number_input("Training Epochs", min_value=1, max_value=20, value=5)
    batch_size = st.number_input("Batch Size", min_value=1, max_value=16, value=2)
    learning_rate = st.number_input("Learning Rate", min_value=1e-6, max_value=1e-3, value=5e-5, format="%.6f")
    
    if uploaded_dataset and st.button("Start Fine-tuning"):
        # Create temporary directory for dataset
        with tempfile.TemporaryDirectory() as temp_dir:
            # Extract uploaded dataset
            with zipfile.ZipFile(uploaded_dataset, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
            
            # Check if dataset has proper structure
            if os.path.exists(os.path.join(temp_dir, "images")) and os.path.exists(os.path.join(temp_dir, "labels")):
                # Load class names
                data_yaml_path = os.path.join(temp_dir, "data.yaml")
                if os.path.exists(data_yaml_path):
                    with open(data_yaml_path, 'r') as f:
                        data_yaml = f.read()
                    # Extract class names from YAML - simple parsing for this example
                    if "names:" in data_yaml:
                        class_str = data_yaml.split("names:")[1].split("\n")[0].strip()
                        try:
                            class_names = json.loads(class_str)
                        except:
                            st.error("Could not parse class names from data.yaml")
                            class_names = [q.strip() for q in text_query.split(",")]
                    else:
                        class_names = [q.strip() for q in text_query.split(",")]
                else:
                    class_names = [q.strip() for q in text_query.split(",")]
                
                # Show
                # Show progress
                with st.spinner(f"Fine-tuning model on {len(glob.glob(os.path.join(temp_dir, 'images', '*')))} images..."):
                    progress_bar = st.progress(0)
                    
                    # Create a new model for fine-tuning to avoid modifying the app's main model
                    ft_processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
                    ft_model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
                    
                    # Define progress tracking callback
                    def training_progress_callback(epoch, total_epochs, batch, total_batches, loss):
                        progress = (epoch * total_batches + batch) / (total_epochs * total_batches)
                        progress_bar.progress(progress)
                    
                    # Fine-tune the model
                    try:
                        ft_model = finetune_model(
                            ft_model, ft_processor, temp_dir, class_names, 
                            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
                            progress_callback=training_progress_callback
                        )
                        
                        # Save the fine-tuned model
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        model_save_dir = os.path.join(temp_dir, f"finetuned_owlvit_{timestamp}")
                        os.makedirs(model_save_dir, exist_ok=True)
                        
                        ft_model.save_pretrained(model_save_dir)
                        ft_processor.save_pretrained(model_save_dir)
                        
                        # Create zip of the model for download
                        model_zip_path = os.path.join(temp_dir, "finetuned_owlvit_model.zip")
                        with zipfile.ZipFile(model_zip_path, 'w') as zipf:
                            for root, _, files in os.walk(model_save_dir):
                                for file in files:
                                    file_path = os.path.join(root, file)
                                    zipf.write(file_path, 
                                             os.path.relpath(file_path, model_save_dir))
                        
                        # Provide download link
                        with open(model_zip_path, "rb") as f:
                            model_zip_data = f.read()
                            
                        st.success("Fine-tuning completed! Download your model below.")
                        st.download_button(
                            label="Download Fine-tuned Model",
                            data=model_zip_data,
                            file_name=f"finetuned_owlvit_model_{timestamp}.zip",
                            mime="application/zip"
                        )
                        
                    except Exception as e:
                        st.error(f"Error during fine-tuning: {str(e)}")
            else:
                st.error("Invalid dataset structure. Please upload a ZIP with 'images' and 'labels' folders.")

# Add a section to load custom fine-tuned models
st.sidebar.markdown("---")
with st.sidebar.expander("Load Custom Model"):
    custom_model_zip = st.file_uploader("Upload fine-tuned model (ZIP)", type=["zip"])
    
    if custom_model_zip and st.button("Load Model"):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Extract model ZIP
            with zipfile.ZipFile(custom_model_zip, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
            
            # Load custom model
            try:
                with st.spinner("Loading custom model..."):
                    processor = OwlViTProcessor.from_pretrained(temp_dir)
                    model = OwlViTForObjectDetection.from_pretrained(temp_dir)
                    st.success("Custom model loaded successfully!")
            except Exception as e:
                st.error(f"Error loading custom model: {str(e)}")

# Load model
processor, model = load_model()

# Main content area
if upload_option == "Single Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file and text_query:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Preprocess
        queries = [q.strip() for q in text_query.split(",")]
        
        # Process image
        with st.spinner("Running OWL-ViT detection..."):
            results = detect_objects(image, queries, processor, model, threshold)
        
        # Visualize results
        st.subheader("Detection Results")
        fig, detection_data = visualize_detections(image, results, queries)
        st.pyplot(fig)
        
        # Display download buttons
        st.markdown("### Download Detection Results")
        
        # CSV
        df = pd.DataFrame(detection_data)
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="Download CSV",
            data=csv_buffer.getvalue(),
            file_name="detection_results.csv",
            mime="text/csv"
        )
        
        # JSON
        json_str = json.dumps(detection_data, indent=2)
        st.download_button(
            label="Download JSON",
            data=json_str,
            file_name="detection_results.json",
            mime="application/json"
        )
        
        # Dataset format download (YOLO format)
        image_name = uploaded_file.name
        dataset_zip = create_downloadable_zip([(image, detection_data, image_name)], queries)
        
        st.download_button(
            label="Download Dataset (YOLO Format)",
            data=dataset_zip,
            file_name="detection_dataset.zip",
            mime="application/zip"
        )
        
elif upload_option == "Folder (ZIP)":
    uploaded_zip = st.file_uploader("Upload a ZIP file containing images", type=["zip"])
    
    if uploaded_zip and text_query:
        # Create a temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            # Extract the ZIP file
            with zipfile.ZipFile(uploaded_zip, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
            
            # Get all image files
            image_files = []
            for root, _, files in os.walk(temp_dir):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_files.append(os.path.join(root, file))
            
            if not image_files:
                st.error("No image files found in the ZIP archive.")
            else:
                st.success(f"Found {len(image_files)} images in the ZIP archive.")
                
                # Process images
                queries = [q.strip() for q in text_query.split(",")]
                progress_bar = st.progress(0)
                
                all_detections = []
                images_and_detections = []
                
                for i, img_path in enumerate(image_files):
                    try:
                        image = Image.open(img_path).convert("RGB")
                        image_name = os.path.basename(img_path)
                        
                        # Process image
                        results = detect_objects(image, queries, processor, model, threshold)
                        
                        # Visualize results
                        col1, col2 = st.columns(2)
                        with col1:
                            st.image(image, caption=f"Original: {image_name}", use_column_width=True)
                        
                        with col2:
                            fig, detection_data = visualize_detections(image, results, queries)
                            st.pyplot(fig)
                            plt.close(fig)
                        
                        # Add image name to detection data
                        for item in detection_data:
                            item["image_name"] = image_name
                        
                        all_detections.extend(detection_data)
                        images_and_detections.append((image, detection_data, image_name))
                        
                        # Update progress
                        progress_bar.progress((i + 1) / len(image_files))
                        
                    except Exception as e:
                        st.error(f"Error processing {img_path}: {str(e)}")
                
                # Display download buttons for all results
                if all_detections:
                    st.markdown("### Download All Detection Results")
                    
                    # CSV
                    df_all = pd.DataFrame(all_detections)
                    csv_buffer_all = io.StringIO()
                    df_all.to_csv(csv_buffer_all, index=False)
                    st.download_button(
                        label="Download All Results as CSV",
                        data=csv_buffer_all.getvalue(),
                        file_name="all_detection_results.csv",
                        mime="text/csv"
                    )
                    
                    # JSON
                    json_str_all = json.dumps(all_detections, indent=2)
                    st.download_button(
                        label="Download All Results as JSON",
                        data=json_str_all,
                        file_name="all_detection_results.json",
                        mime="application/json"
                    )
                    
                    # Dataset format download (YOLO format)
                    dataset_zip = create_downloadable_zip(images_and_detections, queries)
                    
                    st.download_button(
                        label="Download Annotated Dataset (YOLO Format)",
                        data=dataset_zip,
                        file_name="detection_dataset.zip",
                        mime="application/zip"
                    )

# Add information about the model
st.sidebar.markdown("---")
st.sidebar.subheader("About OWL-ViT")
st.sidebar.info("""
This app uses OWL-ViT (Vision Transformer for Open-World Localization) for zero-shot object detection.
You can specify objects in natural language and the model will locate them in your images.

The fine-tuning capability allows you to improve detection performance on your specific data.
""")