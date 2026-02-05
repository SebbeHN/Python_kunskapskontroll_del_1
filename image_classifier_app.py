import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

# Configure site
st.set_page_config(
    page_title="AI Bildklassificerare",
    layout="wide"
)

# Title and description
st.title("AI Image Classifier")
st.markdown("""
This app uses a pre-trained **MobileNetV2** model to classify images.
The model is trained on the ImageNet dataset and can recognize over 1000 different categories!
""")

# Load model with caching
@st.cache_resource
def load_model():
    return MobileNetV2(weights='imagenet')

model = load_model()

# Sidebar with information
st.sidebar.header("Information")
st.sidebar.markdown("""
**About the model:**
- Architecture: MobileNetV2
- Trained on: ImageNet
- Classes: 1000+
- Input size: 224×224

**How to use the app?**
1. Upload an image (JPG/PNG)
2. Select number of predictions
3. See the results!
""")

# Main content
col1, col2 = st.columns(2)

with col1:
    st.header("Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=['jpg', 'jpeg', 'png'],
        help="Supports JPG and PNG formats"
    )
    
    top_k = st.slider(
        "Number of predictions to display:", 
        min_value=1, 
        max_value=10, 
        value=5
    )

if uploaded_file is not None:
    # Show uploaded image
    img = Image.open(uploaded_file)
    
    with col1:
        st.image(img, caption='Uploaded Image', use_container_width=True)
    
    # Preprocess and predict
    with st.spinner('Analyzing image...'):
        # Resize and preprocess image
        img_resized = img.resize((224, 224))
        img_array = image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Predict
        predictions = model.predict(img_array, verbose=0)
        decoded = decode_predictions(predictions, top=top_k)[0]
    
    # Show results
    with col2:
        st.header("Results")
        
        # Top prediction with large text
        top_class = decoded[0][1]
        top_score = decoded[0][2]
        
        st.success(f"**Most likely:** {top_class}")
        st.metric("Confidence", f"{top_score*100:.1f}%")
        
        st.markdown("---")
        st.subheader(f"Top {top_k} predictions:")
        
        # Create progress bars for each prediction
        for i, (imagenet_id, label, score) in enumerate(decoded, 1):
            col_label, col_score = st.columns([3, 1])
            
            with col_label:
                st.write(f"{i}. **{label}**")
            with col_score:
                st.write(f"{score*100:.1f}%")
            
            st.progress(float(score))
        
        # Show detailed information
        with st.expander("Detailed information"):
            st.write("**Image information:**")
            st.write(f"- Original size: {img.size}")
            st.write(f"- Format: {img.format}")
            st.write(f"- Color mode: {img.mode}")
            
            st.write("\n**Model information:**")
            st.write(f"- Number of classes: 1000")
            st.write(f"- Input size: 224×224")
else:
    st.info("Upload an image to get started!")
    
    # Show examples of what the model can recognize
    st.markdown("---")
    st.subheader("Examples of categories the model can recognize:")
    
    categories = [
        "Animals (cats, dogs, birds, fish)",
        "Vehicles (cars, motorcycles, airplanes)",
        "Nature (trees, flowers, landscapes)",
        "Objects (furniture, tools, electronics)",
        "Food and drinks",
        "Clothing and accessories"
    ]
    
    cols = st.columns(2)
    for i, cat in enumerate(categories):
        with cols[i % 2]:
            st.markdown(f"- {cat}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Built by Sebastian | Powered by TensorFlow & Streamlit</p>
</div>
""", unsafe_allow_html=True)