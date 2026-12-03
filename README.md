# GenAI workshop on Databricks

These three Databricks notebooks go from running a pretrained model to answering questions about Databricks documentation. Clone this repository into a Databricks workspace and open the notebooks in order.

1. [Getting started with Transformers](00%20-%20Getting%20Started%20with%20Transformers/A%20Rapid%20Introduction%20to%20Transformers.py) uses a Hugging Face model to summarize text and logs the model with MLflow.
2. [Prompt engineering](01%20-%20Prompt%20Engineering/Prompt%20Engineering.py) compares zero-shot and few-shot prompts, builds a LangChain prompt template, and logs the chain with MLflow.
3. [Retrieval-augmented generation](02-RAG/01-LangChain%20POC.py) splits documentation into passages, indexes them in Chroma, and retrieves passages to answer a question.

The first two notebooks use a `catalog_name` widget, which defaults to `main`, and create a workshop schema for the current user. Before running the RAG notebook, set the catalog and schema in [its configuration](02-RAG/config.py) to a location where you can create tables.

[MIT license](LICENSE)
