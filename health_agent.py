from pathlib import Path
from typing import List, Tuple
from xml.etree import ElementTree as ET

from llama_index.core import Document, Settings, SimpleDirectoryReader, StorageContext
from llama_index.core.indices import MultiModalVectorStoreIndex
from llama_index.core.query_engine import SimpleMultiModalQueryEngine
from llama_index.embeddings.clip import ClipEmbedding
from llama_index.core import PromptTemplate
try:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
except ImportError as exc:  # pragma: no cover - helps dev setup
    raise ImportError(
        "HuggingFace embeddings support not installed. "
        "Run `pip install llama-index-embeddings-huggingface sentence-transformers`."
    ) from exc
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.multi_modal_llms.ollama import OllamaMultiModal
import qdrant_client

# --- 1. SETUP: Configuration for Mac ---
# We use Qdrant in 'memory' mode so you don't need Docker running.
# It saves the database to a local file/folder.
qdrant_client = qdrant_client.QdrantClient(location=":memory:")

# --- 2. THE MODELS ---
# Vision Model: This "sees" the X-ray. 
# We use LLaVA because it's natively multimodal.
mm_llm = OllamaMultiModal(model="llava", request_timeout=600.0)

# Text embeddings come from a local Hugging Face BGE model; CLIP stays for vision.
text_embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-base-en-v1.5")
Settings.embed_model = text_embed_model
image_embed_model = ClipEmbedding()

# --- 3. LOAD DATA ---
BASE_DATA_DIR = Path(__file__).resolve().parent / "data_input"
XML_DIR = BASE_DATA_DIR / "ecgen-radiology"
IMAGE_DIR = BASE_DATA_DIR / "NLMCXR_png"

print("📥 Loading medical records from ./data_input ...")
for required_dir in (BASE_DATA_DIR, XML_DIR, IMAGE_DIR):
    if not required_dir.exists():
        print(f"⚠️  Missing required directory: {required_dir}")
        exit()


def resolve_case_assets(case_id: str) -> Tuple[Path, List[str]]:
    """Return the XML report path plus all referenced image paths for a case."""
    report_path = XML_DIR / f"{case_id}.xml"
    if not report_path.exists():
        raise FileNotFoundError(f"No XML report for case '{case_id}' at {report_path}")

    tree = ET.parse(report_path)
    root = tree.getroot()

    image_paths = []
    for url_node in root.findall(".//url"):
        url_text = (url_node.text or "").strip()
        if not url_text:
            continue
        image_name = Path(url_text).name
        if image_name.lower().endswith(".jpg"):
            image_name = image_name[:-4] + ".png"
        image_path = IMAGE_DIR / image_name
        if image_path.exists():
            image_paths.append(str(image_path))
        else:
            print(f"⚠️  Referenced image not found on disk: {image_path}")

    if not image_paths:
        print("⚠️  No linked images found; continuing with report text only.")

    # Deduplicate images while preserving order
    seen = set()
    ordered_images = []
    for path_str in image_paths:
        if path_str not in seen:
            ordered_images.append(path_str)
            seen.add(path_str)

    return report_path, ordered_images


def extract_findings_text(report_path: Path) -> str:
    """Extract only the FINDINGS section from the report XML."""
    tree = ET.parse(report_path)
    root = tree.getroot()
    findings_nodes = root.findall(".//AbstractText[@Label='FINDINGS']")
    findings = [
        (node.text or "").strip()
        for node in findings_nodes
        if (node.text or "").strip()
    ]
    if findings:
        return "\n\n".join(findings)

    # Fallback: return entire abstract if FINDINGS missing
    abstract_texts = [
        (node.text or "").strip()
        for node in root.findall(".//AbstractText")
        if (node.text or "").strip()
    ]
    if abstract_texts:
        return "\n\n".join(abstract_texts)

    return report_path.read_text(encoding="utf-8")


def build_case_documents(case_id: str, report_path: Path, image_paths: List[str]) -> List[Document]:
    """Create Document objects for the findings text and associated images."""
    findings_text = extract_findings_text(report_path)
    text_doc = Document(
        text=findings_text,
        metadata={
            "case_id": case_id,
            "source": str(report_path),
            "section": "FINDINGS",
        },
    )

    image_docs: List[Document] = []
    if image_paths:
        image_docs = SimpleDirectoryReader(input_files=image_paths).load_data()

    return [text_doc, *image_docs]


case_number = input("📄 Enter report/case number (e.g., 42): ").strip()
if not case_number.isdigit():
    print("⚠️  Please enter a numeric case identifier.")
    exit()

try:
    selected_report_path, case_image_paths = resolve_case_assets(case_number)
except FileNotFoundError as err:
    print(f"❌ {err}")
    exit()

documents = build_case_documents(case_number, selected_report_path, case_image_paths)
print(f"➡️  Preparing case {case_number} ({len(case_image_paths)} image(s) + findings text)...")

# --- 4. CREATE THE KNOWLEDGE BASE (INDEX) ---
print("🧠 Indexing data (creating embeddings)...")
# We create two vector stores inside Qdrant: one for text, one for images
text_store = QdrantVectorStore(client=qdrant_client, collection_name="text_collection")
image_store = QdrantVectorStore(client=qdrant_client, collection_name="image_collection")

storage_context = StorageContext.from_defaults(
    vector_store=text_store, 
    image_store=image_store
)

# This builds the RAG index. It uses CLIP to vectorize the images
# so they are searchable by text.
index = MultiModalVectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context,
    image_embed_model=image_embed_model,
)

# --- 5. THE QUERY ENGINE ---
# This is the interface that takes your question and finds the answer.
retriever = index.as_retriever(
    similarity_top_k=2,       # Retrieve top 2 text snippets (e.g. from the PDF)
    image_similarity_top_k=1  # Retrieve top 1 image (the X-ray)
)
qa_prompt_str = (
    "You are an AI Medical Assistant assisting a patient. "
    "You have access to a medical image (X-ray) and a clinical report (Context).\n"
    "---------------------\n"
    "Context from Report:\n"
    "{context_str}\n"
    "---------------------\n"
    "User Question: {query_str}\n"
    "---------------------\n"
    "Instructions:\n"
    "1. PRIMARY SOURCE: Base your diagnosis PRIMARILY on the text 'Context from Report' provided above.\n"
    "2. VISUAL CHECK: Look at the image only to confirm what is written in the text (e.g., 'Yes, I see the shadow mentioned').\n"
    "3. SAFETY: If the image is unclear or does not match the text, state: 'The image is inconclusive based on the provided resolution.'\n"
    "4. TONE: Be professional, empathetic, and concise.\n"
    "5. DO NOT HALLUCINATE: Do not invent findings that are not in the text or clearly visible.\n"
    "\n"
    "Answer:"
)
medical_template = PromptTemplate(qa_prompt_str)
engine = SimpleMultiModalQueryEngine(
    retriever=retriever,
    multi_modal_llm=mm_llm,  # The model that will generate the final answer
    prompt_template=medical_template,
)

# --- 6. CHAT INTERFACE ---
print("\n✅ System Ready. Type 'exit' to quit.")
print("Example Query: 'Based on the radiologist note and the image, is the heart size normal?'")

while True:
    user_query = input("\n👨‍⚕️ Your Question: ")
    if user_query.lower() == 'exit':
        break
    
    print("⏳ Analyzing records and scanning X-rays...")
    response = engine.query(user_query)
    
    print("\n🤖 AI Agent Analysis:")
    print("-" * 30)
    print(response)
    print("-" * 30)
    
    # Optional: Show what image it looked at (for debugging)
    # if response.metadata and "image_nodes" in response.metadata:
    #    print(f"(Analyzed Image Node: {response.metadata['image_nodes'][0].node_id})")