import streamlit as st
from pathlib import Path
from typing import List, Tuple
from xml.etree import ElementTree as ET
from PIL import Image, ImageDraw
import re

# LlamaIndex Imports
from llama_index.core import Document, Settings, SimpleDirectoryReader, StorageContext, PromptTemplate
from llama_index.core.indices import MultiModalVectorStoreIndex
from llama_index.core.query_engine import SimpleMultiModalQueryEngine
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.clip import ClipEmbedding
try:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
except ImportError:
    st.error("Please install hugginface embeddings: pip install llama-index-embeddings-huggingface")
from llama_index.multi_modal_llms.ollama import OllamaMultiModal
import qdrant_client

# --- CONFIGURATION ---
st.set_page_config(page_title="OpenI X-Ray Assistant", layout="wide", page_icon="🩻")

# Define Paths relative to this script
BASE_DIR = Path(__file__).resolve().parent
DATA_INPUT_DIR = BASE_DIR / "data_input"
XML_DIR = DATA_INPUT_DIR / "ecgen-radiology"
IMAGE_DIR = DATA_INPUT_DIR / "NLMCXR_png"

# --- HELPER FUNCTIONS (Adapted from your health_agent.py) ---

def resolve_case_assets(case_id: str) -> Tuple[Path, List[str]]:
    """Finds the XML report and linked images for a specific Case ID."""
    # Handle user entering "CXR1" or just "1"
    clean_id = case_id.upper().replace("CXR", "")
    report_path = XML_DIR / f"{clean_id}.xml"
    
    # Try finding the file (some might have CXR prefix in filename, some might not)
    if not report_path.exists():
        # Try adding CXR prefix if missing
        report_path_alt = XML_DIR / f"CXR{clean_id}.xml"
        if report_path_alt.exists():
            report_path = report_path_alt
        else:
            return None, []

    try:
        tree = ET.parse(report_path)
        root = tree.getroot()
        
        image_paths = []
        for url_node in root.findall(".//url"):
            url_text = (url_node.text or "").strip()
            if not url_text: continue
            
            # OpenI XMLs often reference .jpg, but the dataset might have .png
            image_name = Path(url_text).name
            possible_names = [
                image_name,
                image_name.replace(".jpg", ".png"),
                image_name.replace(".png", ".jpg")
            ]
            
            for name in possible_names:
                img_path = IMAGE_DIR / name
                if img_path.exists():
                    image_paths.append(str(img_path))
                    break
            
        return report_path, list(set(image_paths)) # Deduplicate
    except Exception as e:
        st.error(f"Error parsing XML: {e}")
        return None, []

def extract_findings_text(report_path: Path) -> str:
    """Extracts FINDINGS or Impression from XML."""
    try:
        tree = ET.parse(report_path)
        root = tree.getroot()
        # Try FINDINGS first
        nodes = root.findall(".//AbstractText[@Label='FINDINGS']")
        if not nodes:
            # Fallback to IMPRESSION
            nodes = root.findall(".//AbstractText[@Label='IMPRESSION']")
        
        text_content = [node.text.strip() for node in nodes if node.text]
        return "\n\n".join(text_content) if text_content else "No structured findings found in report."
    except:
        return "Error reading report text."

def draw_bounding_box(image_path, bbox_coords):
    """Draws red box on image. bbox_coords = [ymin, xmin, ymax, xmax] (normalized)"""
    try:
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        width, height = img.size
        ymin, xmin, ymax, xmax = bbox_coords
        
        rect = [xmin * width, ymin * height, xmax * width, ymax * height]
        draw.rectangle(rect, outline="#FF0000", width=6)
        # Debug info for bounding box drawing
        if 'bbox_debug' not in st.session_state:
            st.session_state.bbox_debug = []
        st.session_state.bbox_debug.append({
            'rect': rect,
            'normalized_coords': [ymin, xmin, ymax, xmax],
            'image_size': [width, height],
            'image_path': str(image_path)
        })
        return img
    except Exception as e:
        st.error(f"Drawing error: {e}")
        return Image.open(image_path)

def extract_bbox_from_text(text):
    """Parses [0.1, 0.2, 0.3, 0.4] from string."""
    match = re.search(r'\[(\d\.\d+),\s*(\d\.\d+),\s*(\d\.\d+),\s*(\d\.\d+)\]', text)
    if match:
        return [float(g) for g in match.groups()]
    return None

# --- CORE RAG ENGINE ---

@st.cache_resource(show_spinner=False)
def initialize_system():
    """Initializes models once to save memory."""
    # Embeddings
    text_embed = HuggingFaceEmbedding(model_name="BAAI/bge-base-en-v1.5")
    Settings.embed_model = text_embed
    image_embed = ClipEmbedding()
    
    # LLM (Using LLaVA for vision capabilities)
    mm_llm = OllamaMultiModal(model="llava", request_timeout=600.0)
    
    return text_embed, image_embed, mm_llm

def build_query_engine(documents, _image_embed, _mm_llm):
    """Builds the index and engine for the SPECIFIC case loaded."""
    
    # In-memory Vector DB (Reset per case query to avoid pollution)
    client = qdrant_client.QdrantClient(location=":memory:")
    text_store = QdrantVectorStore(client=client, collection_name="text_col")
    image_store = QdrantVectorStore(client=client, collection_name="img_col")
    
    ctx = StorageContext.from_defaults(vector_store=text_store, image_store=image_store)
    
    index = MultiModalVectorStoreIndex.from_documents(
        documents,
        storage_context=ctx,
        image_embed_model=_image_embed
    )

    retriever = index.as_retriever(
        similarity_top_k=2,       # Retrieve top 2 text snippets (e.g. from the PDF)
        image_similarity_top_k=1  # Retrieve top 1 image (the X-ray)
    )



    # The Bounding Box Prompt
    prompt_str = (
        "You are an AI Medical Assistant. Use the report context and image to answer.\n"
        "---------------------\n"
        "Report Findings:\n{context_str}\n"
        "---------------------\n"
        "User Question: {query_str}\n"
        "---------------------\n"
        "Instructions:\n"
        "1. Base diagnosis on the text report findings.\n"
        "2. Verify findings visually in the provided image.\n"
        "3. LOCALIZE: If the user asks 'where' or asks to 'point out' an abnormality (like opacity, nodule, cardiomegaly), "
        "provide the bounding box at the END of your response in this format: [ymin, xmin, ymax, xmax]. "
        "Values must be 0.0-1.0 (normalized).\n"
        "4. If no specific region is found, do NOT output a box.\n"
        "Answer:"
    )
    
    return SimpleMultiModalQueryEngine(
    retriever=retriever,
    multi_modal_llm=_mm_llm,  # The model that will generate the final answer
    prompt_template=PromptTemplate(prompt_str),
    )

# --- STREAMLIT UI ---

def main():
    st.title("🩻 OpenI RAG Assistant")
    st.markdown("Run multimodal queries on the **Indiana University Chest X-ray Dataset**.")
    
    # Initialize session state for debug info
    if 'bbox_debug' not in st.session_state:
        st.session_state.bbox_debug = []

    # Load Models
    with st.spinner("Loading AI Models (One-time setup)..."):
        text_embed, image_embed, mm_llm = initialize_system()

    # Sidebar: Case Selection
    with st.sidebar:
        st.header("1. Select Case")
        mode = st.radio("Source:", ["Existing Dataset ID", "Upload New File"])
        
        selected_docs = []
        selected_img_path = None
        all_img_paths = []  # Initialize to store all image paths
        
        if mode == "Existing Dataset ID":
            case_id = st.text_input("Enter Case ID (e.g., 1, 75, 300):")
            if case_id:
                report_path, img_paths = resolve_case_assets(case_id)
                if report_path and img_paths:
                    st.success(f"Found Case {case_id}!")
                    st.caption(f"Report: {report_path.name}")
                    st.caption(f"Images: {len(img_paths)}")
                    
                    # Store all image paths
                    all_img_paths = img_paths
                    
                    # Prepare LlamaIndex Docs
                    findings = extract_findings_text(report_path)
                    text_doc = Document(text=findings, metadata={"case_id": case_id})
                    
                    # For visualization, we'll use the first image as default
                    # but index all of them for the AI
                    selected_img_path = img_paths[0] if img_paths else None
                    img_docs = SimpleDirectoryReader(input_files=img_paths).load_data()
                    selected_docs = [text_doc] + img_docs
                elif report_path is None:
                    st.error("Case XML not found.")
                else:
                    st.warning("Case found but no images linked in XML.")

        else: # Upload Mode
            up_img = st.file_uploader("Upload X-Ray", type=["png", "jpg"])
            up_pdf = st.file_uploader("Upload Report Text/XML", type=["txt", "xml", "pdf"])
            if up_img and up_pdf:
                # Save temporarily
                temp_dir = BASE_DIR / "temp_upload"
                temp_dir.mkdir(exist_ok=True)
                
                img_path = temp_dir / up_img.name
                with open(img_path, "wb") as f: f.write(up_img.getbuffer())
                selected_img_path = str(img_path)
                all_img_paths = [selected_img_path]  # Store the uploaded image
                
                # Treat uploaded text as raw text for finding
                if up_pdf.type == "application/pdf":
                    # Simple PDF text load (requires pypdf usually, falling back to string for simplicity or assuming txt)
                    # For robust PDF, use SimpleDirectoryReader on the temp file
                    pass 
                
                # Load docs
                reader = SimpleDirectoryReader(input_files=[selected_img_path])
                docs = reader.load_data()
                # Create text doc manually from upload
                # (Simplification: assuming user uploads text file for report)
                text_content = up_pdf.getvalue().decode("utf-8", errors='ignore')
                text_doc = Document(text=text_content)
                selected_docs = [text_doc] + docs

    # Main Content Area
    if selected_docs and selected_img_path and all_img_paths:
        
        col1, col2 = st.columns([1, 1])
        
        # Initialize Engine for this case
        engine = build_query_engine(selected_docs, image_embed, mm_llm)
        
        # Initialize variables for tracking analyzed image and bounding box
        analyzed_image_path = None
        bbox = None

        with col1:
            st.subheader("Chat Analysis")
            query = st.text_input("Ask about the case:", placeholder="Where is the opacity located?")
            
            if query:
                # Clear previous debug info for new query
                st.session_state.bbox_debug = []
                
                with st.spinner("Analyzing..."):
                    response = engine.query(query)
                    response_text = str(response)
                    st.write(response_text.split("[")[0]) # Show text answer
                    
                    # Check for BBox
                    # Store debug info in session state
                    st.session_state.debug_response = str(response)
                    st.session_state.debug_response_text = response_text
                    bbox = extract_bbox_from_text(response_text)
                    st.session_state.debug_bbox = bbox
                    
                    # Try to identify which image was analyzed from response metadata
                    # The response may contain source_nodes with image information
                    if hasattr(response, 'source_nodes'):
                        for node in response.source_nodes:
                            # Check different possible node structures
                            node_obj = node.node if hasattr(node, 'node') else node
                            
                            if hasattr(node_obj, 'metadata') and node_obj.metadata:
                                metadata = node_obj.metadata
                                # Check various possible metadata keys for image paths
                                file_path = None
                                for key in ['file_path', 'file_name', 'image_path', 'filename']:
                                    if key in metadata:
                                        file_path = str(metadata[key])
                                        break
                                
                                # Also check if node has image_ref or image attribute
                                if not file_path and hasattr(node_obj, 'image_ref'):
                                    file_path = str(node_obj.image_ref)
                                
                                # Match to one of our image paths
                                if file_path:
                                    # Normalize paths for comparison
                                    file_path_normalized = Path(file_path).name.lower()
                                    for img_path in all_img_paths:
                                        img_name_normalized = Path(img_path).name.lower()
                                        # Check if filenames match or if one path contains the other
                                        if (file_path_normalized == img_name_normalized or 
                                            file_path in img_path or 
                                            img_path in file_path):
                                            analyzed_image_path = img_path
                                            break
                                    if analyzed_image_path:
                                        break
                            
                            # Also check if node has image attribute directly
                            if not analyzed_image_path and hasattr(node_obj, 'image'):
                                # This might be an image node, try to match by position
                                # Since we can't easily get the path, we'll use the first image
                                # if there's only one, or try to match by order
                                pass
                    
                    # If we couldn't determine from metadata, default to first image
                    # (This is reasonable since image_similarity_top_k=1 retrieves one image)
                    if not analyzed_image_path and all_img_paths:
                        analyzed_image_path = all_img_paths[0]
                    
        with col2:
            st.subheader("Visual Evidence")
            
            # Display all images in a grid
            num_images = len(all_img_paths)
            if num_images > 0:
                # Create columns for images (2 per row)
                cols_per_row = 2
                num_rows = (num_images + cols_per_row - 1) // cols_per_row
                
                for row in range(num_rows):
                    cols = st.columns(cols_per_row)
                    for col_idx in range(cols_per_row):
                        img_idx = row * cols_per_row + col_idx
                        if img_idx < num_images:
                            img_path = all_img_paths[img_idx]
                            with cols[col_idx]:
                                # Check if this is the analyzed image and has a bbox
                                is_analyzed = (analyzed_image_path == img_path)
                                has_bbox = (bbox is not None)
                                
                                if is_analyzed and has_bbox:
                                    st.success(f"Target localized in Image {img_idx + 1}")
                                    annotated = draw_bounding_box(img_path, bbox)
                                    st.image(annotated, caption=f"Image {img_idx + 1} (Analyzed)", use_container_width=True)
                                else:
                                    caption = f"Image {img_idx + 1}"
                                    if is_analyzed:
                                        caption += " (Analyzed)"
                                    st.image(img_path, caption=caption, use_container_width=True)
            
            # Debug Information
            with st.expander("🐛 Debug Information", expanded=False):
                st.subheader("Query Response")
                if 'debug_response' in st.session_state:
                    st.text("Full Response Object:")
                    st.code(st.session_state.debug_response, language='text')
                    st.text("Response Text:")
                    st.code(st.session_state.debug_response_text, language='text')
                else:
                    st.info("No query executed yet.")
                
                st.subheader("Bounding Box Extraction")
                if 'debug_bbox' in st.session_state:
                    st.write("Extracted BBox:", st.session_state.debug_bbox)
                    if st.session_state.debug_bbox:
                        st.json({
                            'ymin': st.session_state.debug_bbox[0],
                            'xmin': st.session_state.debug_bbox[1],
                            'ymax': st.session_state.debug_bbox[2],
                            'xmax': st.session_state.debug_bbox[3]
                        })
                    else:
                        st.warning("No bounding box found in response.")
                else:
                    st.info("No bounding box extracted yet.")
                
                st.subheader("Bounding Box Drawing")
                if 'bbox_debug' in st.session_state and st.session_state.bbox_debug:
                    for idx, debug_info in enumerate(st.session_state.bbox_debug):
                        st.write(f"**Drawing #{idx + 1}:**")
                        st.json({
                            'rect_coordinates': debug_info['rect'],
                            'normalized_coords': debug_info['normalized_coords'],
                            'image_size': debug_info['image_size'],
                            'image_path': debug_info['image_path']
                        })
                else:
                    st.info("No bounding box drawn yet.")
                
                # Clear debug info button
                if st.button("Clear Debug Info"):
                    if 'debug_response' in st.session_state:
                        del st.session_state.debug_response
                    if 'debug_response_text' in st.session_state:
                        del st.session_state.debug_response_text
                    if 'debug_bbox' in st.session_state:
                        del st.session_state.debug_bbox
                    if 'bbox_debug' in st.session_state:
                        st.session_state.bbox_debug = []
                    st.rerun()
            
            # Show Report Text Context
            with st.expander("View Radiologist Report"):
                st.text(selected_docs[0].text)

    else:
        st.info("👈 Please select a Case ID from the sidebar to begin.")

if __name__ == "__main__":
    main()