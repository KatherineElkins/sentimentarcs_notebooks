# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SentimentArcs is a Jupyter notebook-based pipeline for analyzing emotion over time in long-form text using Diachronic Sentiment Analysis. It applies an ensemble of 30+ NLP sentiment analysis models (from simple lexical models to state-of-the-art Transformers) to generate sentiment time series, enabling domain experts to identify narrative peaks, valleys, and emotional arcs in novels, financial texts, social media, and other sequential corpora.

## Primary Environment: Google Colab

**IMPORTANT**: This project is designed primarily for Google Colab, not local execution. The notebooks:
- Mount Google Drive at `/gdrive/MyDrive/`
- Expect GPU acceleration for transformer models
- Include Colab-specific imports (`from google.colab import drive`)
- Use `!pip install` and `%cd` magic commands extensively

When developing locally, be aware that:
- The `IN_COLAB` flag detects environment (True in Colab, False locally)
- Many file paths assume Google Drive structure
- Some cells will be skipped when `IN_COLAB=False`

## Notebook Pipeline Architecture

The project follows a strict sequential pipeline where each notebook depends on outputs from previous steps:

### Execution Order (MUST run sequentially):

1. **Part 0: Setup** (`sentiment_arcs_part0_setup.ipynb`)
   - Run ONCE to clone repository to Google Drive
   - Creates directory structure on user's Google Drive
   - Sets up: `text_raw/`, `text_clean/`, `sentiment_raw/`, `sentiment_clean/`, `graphs/`

2. **Part 1: Preprocessing** (`sentiment_arcs_part1_preprocessing.ipynb`)
   - **Input**: Raw UTF-8 plaintext files in `text_raw/text_raw_{genre}_{type}/`
   - **Process**: Sentence segmentation (PySBD/spaCy), text cleaning, lemmatization
   - **Output**: CSV files with `text_raw` and `text_clean` columns in `text_clean/`
   - **Runtime**: ~4-7 minutes for 25 novels, ~5 minutes for financial corpus

3. **Part 2: R Lexicon Models** (`sentiment_arcs_part2_syuzhetr4_sentimentr8.ipynb`)
   - **Models**: SyuzhetR (4 lexicons: AFINN, Bing, NRC, Syuzhet) + SentimentR (8 lexicons with valence shifters)
   - **Kernel**: Uses R kernel via rpy2
   - **Output**: `sentiment_raw_{genre}_{type}_syuzhetr2sentimentr.json`

4. **Part 3: Python Lexicon/ML Models** (`sentiment_arcs_part3_lex2ml.ipynb`)
   - **Models**: VADER, TextBlob, Pattern, Logistic Regression, Random Forest, XGBoost, etc.
   - **Output**: `sentiment_raw_{genre}_{type}_lex2ml.json`

5. **Part 4: DNN/AutoML Models** (`sentiment_arcs_part4_dnn_20220420.ipynb`)
   - **Models**: CNN, LSTM, FCN, HyperOpt, AutoGluon, FLAML
   - **Requirements**: GPU acceleration strongly recommended
   - **Output**: `sentiment_raw_{genre}_{type}_dnn2transformers.json`

6. **Part 5: Transformer Models** (`sentiment_arcs_part5_transformers.ipynb`)
   - **Models**: BERT variants (11 models), RoBERTa, DistilBERT, T5, FinBERT, etc.
   - **Requirements**: GPU essential for reasonable runtime
   - **Output**: Appends to `sentiment_raw_{genre}_{type}_dnn2transformers.json`

7. **Part 6: Analysis** (`sentiment_arcs_part6_analysis.ipynb`)
   - **Input**: All JSON files from Parts 2-5
   - **Process**: Normalize, smooth time series, detect peaks/valleys, extract crux points
   - **Output**: Visualizations in `graphs/`, processed time series, extracted text around key features

## Configuration System

### Directory Structure

The project uses a dynamic directory naming convention:

```
{type}_{genre}_{corpus_type}[_corpus{number}]/
```

Examples:
- `text_raw_novels_reference/` (reference corpus)
- `text_raw_finance_new_corpus5/` (user's 5th custom finance corpus)
- `sentiment_clean_social_media_reference/`

### Configuration Files

**Corpus Configuration** (YAML):
- Location: `text_raw/text_raw_{genre}_{type}_corpus{N}/`
- Filename pattern: `text_raw_{genre}_{type}_corpus{N}_info.yaml`
- Sample: `config/sample_text_raw_novels_config_info.yaml`
- Defines: Text metadata (title, author, year, sentence count)

**Model Configuration** (YAML):
- Location: `config/models_ref_info.yaml`
- Structure: Each model has `[short_name, model_family, lexicon_size]`
- Example: `SentimentR_JockersRinker: [sentimentr_jockersrinker, heuristic, 11710]`

### Global Configuration Module

The `utils/` directory contains centralized configuration:

**`sa_config.py` (Primary Config)**:
- `get_subdirs(Path, Corpus_Genre, Corpus_Type, Corpus_Number, NotebookModels)`: Sets all directory paths
- `set_globals()`: Initializes constants like `MIN_PARAG_LEN=10`, `MIN_SENT_LEN=3`, `SLANG_DT`

**`global_vars.py`**: Shared state across notebooks
- Stores: `corpus_texts_dt`, `corpus_titles_dt`, `models_titles_dt`, `models_ensemble_dt`
- Access pattern: `import global_vars; global_vars.SUBDIR_TEXT_RAW`

**`global_constants.py`**: Static constants
- `MIN_PARAG_LEN`, `MIN_SENT_LEN`, `slang_dt` (social media abbreviations)

## Key Utility Modules

**`text_cleaners.py`**: Core text preprocessing functions
- `text2lemmas(text, lowercase=True, remove_stopwords=False)`: Lemmatize with spaCy
- `text_str2sents(text, pysbd_only=False)`: Advanced sentence boundary detection
- `emojis2text(text)`, `all_emos2text(text)`: Convert emoticons/emojis to text
- `expand_slang(text)`: Expand abbreviations using `SLANG_DT`
- `clean_text(df, col, text_type='formal')`: Full cleaning pipeline
- `lemma_pipe(texts)`: Batch lemmatization via spaCy pipe

**`file_utils.py`**: File I/O helpers
- `textfile2df(filepath)`: Read raw text, segment into sentences, return DataFrame

**`get_subdirs.py`**: Dynamic path construction
- Builds paths based on genre/type/number

**`read_yaml.py`**: Parse configuration
- `read_corpus_yaml(Corpus_Genre, Corpus_Type, Corpus_Number)`: Load corpus metadata into `global_vars`

**`get_model_families.py`**: Group models by architecture
- `get_ensemble_model_famalies(models_titles_dt)`: Returns dict with keys `['lexicon', 'heuristic', 'tradml', 'dnn', 'transformer']`

**`get_sentimentr.R`**: R interface for SentimentR library
- Called from Python notebooks via rpy2

## Text Input Format

Raw text files must follow strict formatting:

**Format Requirements**:
- UTF-8 encoding
- Plain text only (`.txt` extension)
- Blocks (paragraphs/dialogue) separated by TWO newlines (visually: one blank line)
- No special formatting/markup

**Naming Convention**:
```
{first_initial}{lastname}_{abbreviated_title}[_translator][_chapters].txt
```

Examples:
- `fdouglass_narrativelifeofaslave.txt`
- `homer-ewilson_odyssey.txt` (translated by E. Wilson)
- `staugustine_confessions9end.txt` (partial work: up to Book 9)

## Common Development Workflows

### Adding a New Text to Analyze

1. Format text file according to conventions above
2. Place in `text_raw/text_raw_{genre}_{type}_corpus{N}/`
3. Create/update YAML config: `text_raw_{genre}_{type}_corpus{N}_info.yaml`
4. Update notebook cells that set `Corpus_Genre`, `Corpus_Type`, `Corpus_Number`
5. Run notebooks 1-6 in sequence

### Testing Text Cleaning Functions

All cleaners have test suites in Part 1 notebook:
```python
test_suite_ls = ['text2lemmas', 'text_str2sents', 'emojis2text',
                 'all_emos2text', 'expand_slang', 'clean_text', 'lemma_pipe']
```
Comment out tests to disable.

### Debugging Directory Path Issues

Run this diagnostic in any notebook:
```python
sa_config.get_subdirs(Path_to_SentimentArcs, Corpus_Genre, Corpus_Type, Corpus_Number, 'none')
```
This prints all configured paths for verification.

### Working with Sentiment Model Ensemble

**View all models**:
```python
from utils.get_model_families import get_ensemble_model_famalies
models_ensemble_dt = get_ensemble_model_famalies(global_vars.models_titles_dt)
print(models_ensemble_dt['lexicon'])  # Show only lexicon models
```

**Model families**: `lexicon`, `heuristic`, `tradml` (traditional ML), `dnn`, `transformer`

## Important Constraints

### Memory Management
- spaCy `nlp.max_length = 2054406` (increased from default for long texts)
- Large corpora may require batch processing in chunks

### Execution Context
- Notebooks use `%run -i` to import utilities (shares namespace)
- Imports are NOT standard `from utils import foo` - they expect inline execution
- Global state is heavily used via `global_vars.py`

### Runtime Expectations
- Part 1 (Preprocessing): 4-7 min for 25 novels
- Part 2 (R models): Variable, depends on corpus
- Part 3 (Python ML): Variable
- Part 4 (DNN): Requires GPU, can take hours
- Part 5 (Transformers): Requires GPU, longest runtime
- Part 6 (Analysis): Fast, mostly I/O and plotting

## Data Flow Summary

```
text_raw/{genre}_{type}/
    ↓ [Part 1: Clean, Segment, Lemmatize]
text_clean/{genre}_{type}/*.csv (text_raw, text_clean columns)
    ↓ [Parts 2-5: Apply Sentiment Models]
sentiment_raw/{genre}_{type}/*.json (raw sentiment scores)
    ↓ [Part 6: Normalize, Smooth, Detect Peaks]
sentiment_clean/{genre}_{type}/ + graphs/{genre}/
```

## Reference Corpora

**Novels**: 25 diverse narratives spanning Homer's Odyssey (ancient) to Ian McEwan's "Machines Like Me" (2019). Includes 8 women authors, 2 African-American, 5 LGBTQ. Emphasizes modernists (Proust, Woolf).

**Financial Texts**: Federal Reserve speeches, ECB speeches (~70MB corpus)

**Social Media**: Twitter datasets (format varies)

Each reference corpus provides baselines for comparison with custom texts.

## R Integration

Notebooks use dual Python/R kernels via rpy2:
- R lexicons loaded as `.rda` files in project root: `huliu.rda`, `jockersrinker.rda`, `nrc.rda`, `senticnet.rda`, `sentiword.rda`, etc.
- `utils/get_sentimentr.R`: Main R script for SentimentR analysis
- Called from Python: `%load_ext rpy2.ipython` then `%%R` magic cells

## Visualization and Analysis (Part 6)

**Key outputs**:
- Sentiment arc plots with smoothing (SMA, EMA)
- Ensemble comparison plots
- Peak/valley detection with markers
- Crux point extraction (surrounding text at emotional extremes)
- Model performance metrics

**Customization**: Domain experts tune hyperparameters for smoothing windows, peak detection sensitivity, etc.
