# Multimodal RAG-ChatBot
This project implements a multimodal RAG system that supports recognition, indexing, and querying of unstructured elements such as images/tables/formulas. It is mainly used for Q&A on technical PDF documents.
![qa_example](./docs/qa_example.png)

## Implementation Approach
![framework](./docs/framework.png)

The main approach is to parse PDFs using MinerU to extract elements such as images/tables/formulas/text, and use VLM to unify them into text modality for indexing and querying.
* Images: Use VLM to recognize images and output text descriptions. Use text descriptions for indexing and querying. Store the image storage address in meta information, and input the original image to VLM when generating answers.
* Tables/Formulas: Tables are parsed into markdown format, formulas are parsed into latex format, and can be directly indexed and queried as text.

MinerU's parsing of multimodal information such as images/formulas/tables is shown below:
![multimodal_rec1](./docs/multimodal_rec1.png)
![multimodal_rec2](./docs/multimodal_rec2.png)
![multimodal_rec3](./docs/multimodal_rec3.png)

## Project Deployment
```bash
# MinerU Installation
git clone https://github.com/opendatalab/MinerU.git
cd MinerU
uv pip install -e .[core]
mineru-models-download # Download MinerU dependency models

# PDF preview dependency installation
sudo apt-get install poppler-utils

# Install other dependencies
pip install -r requirements.txt

# Run RAG
streamlit run app.py
```

## Optimization Opportunities
* Summarize by hierarchy to improve accuracy for global information Q&A
* Extract QA pairs by segmentation to improve Q&A accuracy
* Include relevant content from surrounding text when segmenting images/tables/formulas to improve recall accuracy
* Use literal retrieval/HyDE and other multi-path recall methods to improve recall rate

## References
* [MinerU](https://github.com/opendatalab/MinerU) is a very powerful PDF parsing tool that can extract text/images/tables/formulas from PDFs into common formats such as markdown/json, facilitating subsequent RAG system design.
* [Alibaba Cloud Bailian](https://bailian.console.aliyun.com/) provides a series of commonly used models such as LLM/VLM/Embedding/Reranking, and is compatible with OpenAI API interface models, facilitating rapid development and validation of RAG systems.
* [streamlit](https://github.com/streamlit/streamlit) facilitates rapid Python development of dialogue pages for RAG effect validation and display.
* [llama_index](https://github.com/run-llama/llama_index) provides a highly integrated toolchain, including core functions such as Embedding/Retrieve, and is compatible with multiple models such as OpenAI/Qwen/Gemini, facilitating rapid development and validation of RAG systems.
* [DeepSeek-RAG-Chatbot](https://github.com/SaiAkhil066/DeepSeek-RAG-Chatbot) is an excellent RAG system example.
