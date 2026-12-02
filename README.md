<div align="center">    
 
# SER: Reasoning for LLMs through Self-Evaluation Rule-Guided Knowledge Graph Integration

</div>

- [Overview](#overview)
- [Requirements](#requirements)
- [Usage](#usage)

 
## Overview  

<img src="images/structure.png" width = "900" />

<br/>
Despite advances in language understanding and generation, large language models (LLMs) still lack the specialized and verifiable knowledge required in medical settings. Knowledge graphs (KGs) can ground model outputs and support safe reasoning. However, medical reasoning is often implicit. The relations in reasoning path are usually not stated directly in the question. This forces LLMs to infer the path themselves, making errors more likely. At the same time, KGs are always incomplete and miss edges, which further blocks effective path finding. To address these challenges, we propose SER, a self-evolution rule-guided reasoning framework for LLM. SER uses logical rules to extract faithful reasoning paths from the KG, ensuring that the retrieved paths are both reliable and informative. Furthermore, it incorporates a self-evolution feedback loop that captures new knowledge from the LLM’s successful reasoning, gradually expanding the coverage of the KG and rule set for future queries. Experiments show that SER improves LLM reasoning performance across multiple medical benchmarks.

## Requirements

1. Clone the repository:
 ```bash
 git clone https://github.com/PerseidsMeteorShower/SER.git
 ```

2. Install the required libraries:
```bash
pip install -r requirements.txt
```

3. Install spaCy English model:
```bash
python -m spacy download en_core_web_sm
```

4. Replace the API key and endpoint with your own API configuration in the config.json:
```bash
{
    "API_KEY": "your_api_key_here",
    "AZURE_ENDPOINT": "your_azure_endpoint_here"
}
```

## Usage

Run all commands from the repository root. Download the embedding model first; see [model download instructions](MedEmbed_large_v0_1/README.md).

1. Compute KG embeddings

```bash
python get_embeddings.py --model_path MedEmbed_large_v0_1
```

This generates both entity and relation embedding databases for PrimeKG.

Parameters:

* --model_path: Path to the model for semantic embedding.

2. Option A: Use SER without fine-tuning

```bash
python main.py --object_dataset_name medqa --kg_name primeKG --model_path MedEmbed_large_v0_1 --batch_size 8 --limit 10000 --result_folder result > output.log
```

Use a test dataset name from `dataset_configs.yml`. Before switching test datasets, reset the KG database and index cache as described in [the PrimeKG cache instructions](embeddings/primeKG/README.md).

Parameters:

* --object_dataset_name: Test dataset name in `dataset_configs.yml`.
* --kg_name: Knowledge graph name.
* --model_path: Path to the model for semantic embedding.
* --limit: Maximum number of questions to test.
* --batch_size: Number of questions processed per batch.
* --result_folder: Output directory for results.

3. Option B: Use SER with a fine-tuned model

Use the scripts in `finetune` to prepare the training data:

```bash
python finetune/1-prepare_finetune_batch.py --model_path MedEmbed_large_v0_1 --batch_size 4 --output_dir transformed_data
python finetune/2-upload.py --file_path batch-finetune-medqa
python finetune/3-download.py --file_path batch-finetune-medqa
```

Repeat these steps for all five datasets prefixed with `finetune-` in `dataset_configs.yml`. Run the download step after each Batch job completes.

After downloading results for all five datasets, build the final training data:

```bash
python finetune/4-build_finetune_data.py  --output_dir transformed_data
```

The final training data is saved in `transformed_data`.


After fine-tuning, modify `main.py` to use your fine-tuned local model instead of calling a closed-source model via its API. Then run SER in the same way as shown in Option A.

Parameters:

* --object_dataset_name: Training dataset name in `dataset_configs.yml`.
* --model_path: Path to the semantic embedding model.
* --batch_size: Number of questions processed per batch.
* --file_path: Batch directory containing requests and task records.
* --output_dir: Output directory for prepared data and the final training data.

