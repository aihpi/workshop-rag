<div style="background-color: #ffffff; color: #000000; padding: 10px;">
<img src="00_aisc/img/logo_aisc_bmftr.jpg">
<h1> RAG workshop materials
</div>

Teaching material of the HPI AI Service Centre for a workshop series on retrieval-augmented generation. Fourteen marimo notebooks take you from a first chatbot that cites its sources, through chunking, embeddings and retrieval, to measuring whether the answers a RAG system gives are faithful to what it retrieved. Everything is hands-on: you change the code or a setting, and you see the chatbot or the score change.

| Workshop | Notebooks | Topic |
|---|---|---|
| RAG I | `w1_01` to `w1_05` | Build a document chatbot with page citations: Docling, chunks, embeddings, Qdrant, Chainlit |
| RAG II | `w2_00` to `w2_04` | Chunking, embeddings, retrieval, real-world document types, OCR |
| RAG III | `w3_01` to `w3_04` | Evaluation with RAGAS: retrieval and generation metrics |

![The chunking strategies the workshop compares](notebooks/public/img/w2_03_chunking_strategies.svg)

## Features

- **A chatbot from scratch**: RAG I builds a Chainlit chatbot over three scientific papers in five notebooks. You edit the bot's code in the notebook, and the chat in your browser reloads.
- **Chunking you can feel**: an opening exercise where you tune a configuration against 164 real questions and a pre-measured score table, with no key and no network needed.
- **Retrieval metrics from scratch**: Recall@k, MRR and nDCG built up on a real corpus rather than defined on a slide.
- **Text, image and multimodal embeddings**: image-to-image, text-to-image and image-to-text retrieval over 26 bird species.
- **Real documents**: the BSI IT-Grundschutz-Kompendium through Docling, with structure-aware chunking into Qdrant.
- **OCR compared honestly**: classical OCR against a vision-language model on pages that break a text layer.
- **Evaluation with RAGAS**: context precision and recall, answer correctness and faithfulness, each with an experiment attached.
- **Anonymous scoring**: participants submit a score under a random handle, and the room sees its own before-and-after.

## Setup and Installation

### Prerequisites

[`aihpi/workshop-getting-started`](https://github.com/aihpi/workshop-getting-started) installs `uv`, Docker and `git`, and is the preparation for this repository. Work through it first. RAG I needs no Docker. From `w2_03` on, Docker has to be started as well as installed, since the vector database runs in a container.

On top of that you need an API key for the AISC inference API, which is handed out at the workshop, and a GitHub account if you want to submit a score in RAG II.

### Quick Start

```bash
git clone https://github.com/aihpi/workshop-rag.git
```

```bash
cd workshop-rag/notebooks
```

```bash
uv sync
```

RAG I starts with the key in `notebooks/.env` (`cp .env.example .env`, then paste the key after `OPENAI_API_KEY=`):

```bash
uv run marimo run w1_01_chat.py
```

RAG II starts with a notebook that needs no key, no Docker and no network:

```bash
uv run marimo run w2_00_chunking_playground.py
```

The key comes in at `w2_02` and Qdrant at `w2_03`; Qdrant runs in Docker, so from `w2_03` onwards Docker has to be running before you start a notebook. [notebooks/README.md](notebooks/README.md) is the step-by-step guide for all three workshops.

## User Guide

### Using the notebooks

Run each one from `notebooks/`, in order. `marimo run` gives the app view with the code hidden; `marimo edit` opens every cell for editing.

| Notebook | Topic |
|---|---|
| `w1_01_chat` | Talking to an LLM, and a first Chainlit chatbot |
| `w1_02_documents` | Reading PDFs with Docling, and cutting them into chunks |
| `w1_03_search` | Embeddings, Qdrant, and a search engine in the chat |
| `w1_04_rag` | Answers with page citations, and which claims the papers back |
| `w1_05_together` | Everything in one chatbot, and a PDF of your own |
| `w2_00_chunking_playground` | Tune a chunking and embedding configuration against a measured score table, twice: once knowing nothing, once at the end |
| `w2_01_chunking_and_retrieval` | Preprocessing, chunking strategies, text embeddings, retrieval metrics, choosing a model |
| `w2_02_embedding_models` | Image and text embeddings, and the shared multimodal space |
| `w2_03_IT_Grundschutz` | A real PDF through Docling: structure-aware chunking, Qdrant, RAG answers |
| `w2_04_ocr_docling_vlm_comparison` | Docling OCR against a local vision model against an external one, called directly and through Docling |
| `w3_01_intro_end_to_end` | A whole pipeline end to end, and what RAGAS measures |
| `w3_02_retrieval_evaluation` | Context precision and recall, and the top-k experiment |
| `w3_03_generation_evaluation` | Answer correctness and faithfulness, and the prompt experiment |
| `w3_04_rlhf_rlaif` | RLHF and RLAIF: where preference training sits, and what a judge's leanings do |

### Recommendations

RAG I runs in 1:45 with a fixed time per notebook; the chatbot runs at http://localhost:8000 and keeps running from one notebook to the next, so run them in order. The RAG III notebooks run on precomputed caches that ship with the repository, so they need neither a key nor Qdrant; run them in order, since each builds on the previous one. Start `w2_00` before anyone's setup is finished, since it needs nothing, and run it again at the end so the room can see how much it learned. The slide decks in [`slides/`](slides/) accompany RAG I to III in German and English. RAG IV, on agentic RAG, has a German slide deck and no notebooks.

## Limitations

- **The inference API is a dependency**: every RAG I notebook and every notebook from `w2_02` onwards except `w2_04` (which ships its results pre-computed) needs an AISC key. There is no local-model fallback.
- **The RAG I chatbot needs port 8000**: Chainlit runs there; if another program holds the port, the chat does not start.
- **RAG I reads text PDFs only**: it switches OCR off, so a scanned PDF gives the chatbot nothing to answer from.
- **The playground only offers what was measured**: its controls are chained to the configurations in `data/grid/`, so widening the choice means re-running the grid, which costs hours.
- **The corpus is German and specific**: results on the IT-Grundschutz-Kompendium do not automatically carry over to another domain.
- **Image embeddings are partly switched off**: the two cross-modal directions turn on once the API embeds pictures as pictures rather than tokenising the data URI.

## References

- [AI Service Centre Berlin-Brandenburg](https://hpi.de/kisz)
- [aihpi/pilotproject-rag-template](https://github.com/aihpi/pilotproject-rag-template), the starting point for a real RAG project after the workshops
- [Chainlit](https://docs.chainlit.io), the chat interface of RAG I
- [marimo](https://marimo.io), the reactive notebook the material is built on
- [Docling](https://github.com/docling-project/docling), for document conversion
- [RAGAS](https://docs.ragas.io), for the evaluation metrics
- [Qdrant](https://qdrant.tech), the vector database

## Data and licences

- BSI IT-Grundschutz-Kompendium 2023 and BSI Standard 200-1 (Bundesamt für Sicherheit in der Informationstechnik), with question sets from the GSKI pilot project, under `notebooks/data/` and `notebooks/raw_data/`.
- Bird photographs from Wikimedia Commons under CC0, CC BY and CC BY-SA licences, and German Wikipedia extracts (CC BY-SA 4.0), under `notebooks/raw_data/birds/` with an attribution list per file.
- Two papers for the OCR notebook under `notebooks/raw_data/`.
- Three open-access papers from *Scientific Reports* (CC BY 4.0) for RAG I under `notebooks/raw_data/papers/`; see [SOURCES.md](notebooks/raw_data/papers/SOURCES.md).

## About the repository name

This repository replaces the earlier `workshop-ragV2` and `workshop-rag-basics`; the earlier `workshop-rag` is archived as `workshop-rag-legacy`.

## Author

- [AI Service Centre Berlin-Brandenburg](https://hpi.de/kisz), Hasso Plattner Institute

## Issues

Issues and feature requests go to the [issue tracker](https://github.com/aihpi/workshop-rag/issues).

## License

See [LICENSE](LICENSE).

---

## Acknowledgements
<img src="00_aisc/img/logo_bmftr_de.png" alt="drawing" style="width:170px;"/>

The [AI Service Centre Berlin Brandenburg](http://hpi.de/kisz) is funded by the [Federal Ministry of Research, Technology and Space](https://www.bmbf.de/) under the funding code 16IS22092.
