import os
import json
import base64
import chromadb
from pathlib import Path
from typing import List
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.embeddings.dashscope import DashScopeEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.schema import BaseNode, TextNode

from .request_models import generate_vlm_response


load_dotenv()
ml_api_key               = os.getenv("ML_API_KEY")
ml_base_url              = os.getenv("ML_BASE_URL")
ml_llm_model_name        = os.getenv("ML_LLM_MODEL_NAME")
ml_vlm_model_name        = os.getenv("ML_VLM_MODEL_NAME")
ml_text_embed_model_name = os.getenv("ML_TEXT_EMBED_MODEL_NAME")

embed_model = DashScopeEmbedding(
    model_name=ml_text_embed_model_name,
    api_key=ml_api_key,
    base_url=ml_base_url,
    embed_batch_size=10
)

def _convert_html_table_to_markdown(html_table):
    '''
    Parse HTML format table to markdown
    '''
    try:
        # Use BeautifulSoup to parse HTML
        soup = BeautifulSoup(html_table.strip(), 'html.parser')
        table = soup.find('table')
        if not table:
            raise ValueError("No <table> found in the HTML.")

        # Initialize matrix to store table content
        rows = []
        max_cols = 0

        # Parse all rows
        for row in table.find_all('tr'):
            cells = []
            for cell in row.find_all(['td', 'th']):
                rowspan = int(cell.get('rowspan', 1))  # Get rowspan
                colspan = int(cell.get('colspan', 1))  # Get colspan
                text = cell.get_text(strip=True)  # Get cell content

                # Fill matrix, support cells spanning rows or columns
                for _ in range(colspan):
                    cells.append({'text': text, 'rowspan': rowspan})
            rows.append(cells)
            max_cols = max(max_cols, len(cells))  # Update column count

        # Expand matrix, handle cells occupied by rowspan
        expanded_rows = []
        rowspan_tracker = [0] * max_cols  # Track rowspan for each column
        for row in rows:
            expanded_row = []
            col_idx = 0
            for cell in row:
                # Skip placeholder columns caused by rowspan
                while col_idx < max_cols and rowspan_tracker[col_idx] > 0:
                    expanded_row.append(None)
                    rowspan_tracker[col_idx] -= 1
                    col_idx += 1

                # Add current cell
                expanded_row.append(cell['text'])
                # Update rowspan tracker
                if cell['rowspan'] > 1:
                    rowspan_tracker[col_idx] = cell['rowspan'] - 1
                col_idx += 1

            # Fill remaining placeholders caused by rowspan
            while col_idx < max_cols:
                if rowspan_tracker[col_idx] > 0:
                    expanded_row.append(None)
                    rowspan_tracker[col_idx] -= 1
                else:
                    expanded_row.append("")
                col_idx += 1

            expanded_rows.append(expanded_row)

        # Treat first row as header
        headers = expanded_rows[0]
        body_rows = expanded_rows[1:]

        # Generate Markdown table
        markdown = ''
        if headers:
            markdown += '| ' + ' | '.join(h if h else '' for h in headers) + ' |\n'
            markdown += '| ' + ' | '.join(['-' * (len(h) if h else 3) for h in headers]) + ' |\n'
        for row in body_rows:
            markdown += '| ' + ' | '.join(cell if cell else '' for cell in row) + ' |\n'

        return markdown

    except Exception as e:
        print(f"Error parsing table: {e}")
        return ''

def create_nodes(parsed_result_path_list: List[Path]) -> List[List[BaseNode]]:
    nodes_list = []
    for parsed_result_path in parsed_result_path_list:
        source_file = parsed_result_path.parent.name
        content_file = parsed_result_path / (source_file + "_content_list.json")
        try:
            with open(content_file, 'r', encoding="utf-8") as f:
                content_list = json.load(f)
                nodes = []
                for content in content_list:
                    # Text is directly stored as text node
                    if content.get("type") == "text":
                        text_content = content.get("text")

                        meta_info = {
                            "content_type": "text",
                            "page_idx": content.get("page_idx"),
                            "source_file": str(source_file) + ".pdf",
                            "image_path": ""
                        }
                        text_node = TextNode(
                            text=text_content,
                            metadata=meta_info
                        )
                        nodes.append(text_node)
                    # Formula is stored as text node, and image link is stored in meta information
                    # TODO(wangjintao): Combine paragraphs before and after the formula together, treating it as a complete segment
                    elif content.get("type") == "equation":
                        text_content = content.get("text")
                        image_path = content.get("img_path")
                        full_image_path = (parsed_result_path / image_path).as_posix()

                        meta_info = {
                            "content_type": "equation",
                            "page_idx": content.get("page_idx"),
                            "source_file": str(source_file) + ".pdf",
                            "image_path": full_image_path
                        }
                        text_node = TextNode(
                            text=text_content,
                            metadata=meta_info
                        )
                        nodes.append(text_node)
                    # Table is stored as text node, and image link is stored in meta information
                    # TODO(wangjintao): Combine paragraphs before and after the table together, treating it as a complete segment
                    elif content.get("type") == "table":
                        table_body = content.get("table_body")
                        table_caption = ""
                        for caption in content.get("table_caption"):
                            table_caption = table_caption + caption + "\n"
                        image_path = content.get("img_path")
                        full_image_path = (parsed_result_path / image_path).as_posix()

                        # Convert table_body from HTML format to markdown format
                        table_body_markdown = _convert_html_table_to_markdown(table_body)
                        table_content = table_body_markdown + "\n" + table_caption

                        meta_info = {
                            "content_type": "table",
                            "page_idx": content.get("page_idx"),
                            "source_file": str(source_file) + ".pdf",
                            "image_path": full_image_path
                        }
                        text_node = TextNode(
                            text=table_content,
                            metadata=meta_info
                        )
                        nodes.append(text_node)
                    # Image is stored as image node
                    elif content.get("type") == "image":
                        image_caption = ""
                        for caption in content.get("image_caption"):
                            image_caption = image_caption + caption + "\n"
                        image_path = content.get("img_path")
                        full_image_path = (parsed_result_path / image_path).as_posix()
                        # Use VLM to describe image as text, embed through text
                        with open(full_image_path, "rb") as f:
                            img_b64 = base64.b64encode(f.read()).decode("utf-8")
                        system_content = {
                            "role": "system",
                            "content": [{"type": "text", "text": "You are a helpful assistant."}]
                        }
                        user_content = {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url":{"url": f"data:image/jpeg;base64,{img_b64}"},
                                },
                                {
                                    "type": "text",
                                    "text": f"The caption of the image is:{image_caption}, please describe the uploaded image in detail."
                                },
                            ],
                        }
                        image_content = generate_vlm_response(system_content=system_content, user_content=user_content)
                        image_content = image_caption + "\n" + image_content

                        meta_info = {
                            "content_type": "image",
                            "page_idx": content.get("page_idx"),
                            "source_file": str(source_file) + ".pdf",
                            "image_path": full_image_path
                        }
                        text_node = TextNode(
                            text=image_content,
                            metadata=meta_info
                        )
                        nodes.append(text_node)
                nodes_list.append(nodes)

        except Exception as e:
            print(f"Error processing file {content_file}: {str(e)}")
            continue

    return nodes_list

def build_corpus(nodes_list: List[List[BaseNode]], persist_dir: Path):
    '''
    Create corpus and embed
    '''
    chroma_dir = persist_dir
    chroma_dir.mkdir(exist_ok=True) # Create persistence directory
    db = chromadb.PersistentClient(path=str(chroma_dir)) # Create ChromaDB client

    filename_list = []

    for nodes in nodes_list:
        filename_list.append(nodes[0].metadata["source_file"])
    for filename, nodes in zip(filename_list, nodes_list):
        collection_name = filename.split(".")[0]

        # Get or create collection
        collection = db.get_or_create_collection(collection_name)

        # Create vector store
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        # Create index
        index = VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            embed_model=embed_model
        )
        print(f"Successfully built corpus {collection_name}")

def load_corpus(corpus_name: str, persist_dir: Path) -> VectorStoreIndex:
    '''
    Load corpus
    '''
    db = chromadb.PersistentClient(path=str(persist_dir))

    try:
        # Get collection
        collection = db.get_collection(corpus_name)

        # Create vector store
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        # Load index
        index = VectorStoreIndex(
            nodes=[],  # Load from storage, no need to pass nodes
            storage_context=storage_context,
            embed_model=embed_model
        )
        return index

    except Exception as e:
        print(f"Failed to load corpus {corpus_name}: {e}")

def list_collections(persist_dir: Path) -> List[str]:
    db = chromadb.PersistentClient(path=str(persist_dir))
    collections = db.list_collections()
    collections_names = [collection.name for collection in collections]
    return collections_names