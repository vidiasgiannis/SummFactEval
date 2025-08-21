# FactSumEva: Factual Consistency Evaluation of Dialogue Summaries Using LLMs

**FactSumEva** is a research framework designed to evaluate the factual consistency of dialogue summaries produced by Large Language Models (LLMs), particularly in financial domains. The project uses a reference-free, claim-level evaluation approach built on the [FENICE](https://github.com/Babelscape/FENICE) framework, enabling robust factual assessment without requiring human-written summaries.

---

## Overview

Evaluating dialogue summarization is challenging, especially in specialized domains like finance. Traditional metrics rely on human-annotated references, which are expensive and slow to produce. This project builds an automated pipeline using synthetic QA-based summaries and hallucinated variants, evaluated using FENICE, a natural language inference-based framework.

---

## Pipeline Stages

The project follows these major steps:

- Dialogue transcripts are split into chunks (6 turns each) to maintain local context.  
- Questions and answers are generated for each chunk using OpenAI's LLMs.  
- QA pairs are composed into coherent summaries representing the original dialogue faithfully.  
- Controlled factual inconsistencies (e.g., wrong dates, numbers, or times) are introduced into silver summaries to create hallucinated variants.  
- Each hallucinated summary is decomposed into atomic claims and evaluated against the full dialogue using the FENICE framework.  
- Evaluation is performed at both claim and summary level, with analysis of sensitivity to error types, influence of input context length, and effect of classification thresholds.  

---

## Installation and Setup

Clone the repository and create a virtual environment. Install the required packages:

```bash
git clone https://github.com/your-username/FactSumEva.git
cd FactSumEva
python -m venv env
source env/bin/activate        # For Unix/macOS
# .\env\Scripts\activate     # For Windows
pip install spacy==3.7.4
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.0/en_core_web_sm-3.7.0-py3-none-any.whl
pip install fastcoref==2.1.6
pip install transformers~=4.38.2
pip install sentencepiece==0.2.0
pip install scikit-learn==1.5.0
pip install python-dotenv
```

### API Key Configuration
Create a `.env` file in the root of your project and add your OpenAI API key:

```
OPENAI_API_KEY=your_openai_api_key_here
```

This key is used for QA generation using GPT models.

---

## Results Folder

The `results/` directory contains all outputs and evaluation artifacts described in the report:

- **confusion_matrix/** – Confusion matrices comparing FENICE with GPT-4 variants (supports results in Section 5.2).  
- **factual_summaries_full_transcript/** – Outputs of factual silver summaries.  
- **hallucinated_summaries_full_transcript/** – Outputs of hallucinated summaries.  
- **fenice_avg_vs_min/** – Results for average vs. minimum aggregation strategies (see Section 5.3, Fig. 5.5).  
- **fenice_vs_bertscore_claiml_level_eval_auc/** – Claim-level comparison between FENICE and BERTScore (Section 5.1).  
- **final_eval_dataset/** – Final dataset used in evaluations (with annotated claims).  
- **hallucination_type_sensitivity/** – Sensitivity analysis by hallucination type: abstract, number, date, temporal (Section 5.4).  
- **len_vs_hallucination/** – Impact of summary and claim length on factuality detection (Section 5.5).  
- **original_transcripts_statistics/** – Statistics from raw dialogue transcripts.  
- **synthetic_dataset_statistics/** – Statistics of the generated synthetic dataset.  
- **threshold_eval/** – Threshold-based evaluation with precision, recall, and F1 metrics (see Appendix A).  

These results correspond to the figures, tables, and analyses included in the thesis for verification and reproducibility.

---

## Citation

This project builds on the FENICE framework:

**Sciré, B. et al. (2024).**  
*FENICE: Claim-based Factuality Evaluation for Summarization.*  
Findings of ACL 2024.

```bibtex
@inproceedings{scire2024fenice,
  title={FENICE: Claim-based Factuality Evaluation for Summarization},
  author={Scir{\`e}, Bernard and others},
  booktitle={Findings of the Association for Computational Linguistics (ACL)},
  year={2024}
}
```

---

## License

This project incorporates and extends the FENICE framework, which is licensed under:

**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**  

See `LICENSE.txt` in this repository for full license terms.

By using, modifying, or distributing this code, you agree to adhere to the terms of the original license, including proper attribution and non-commercial use.

---

## Acknowledgments

- **Prof. Alexandra Birch** – for her supervision, support, and guidance  
- **Phil Williams** – for his technical contributions and collaboration  

---

## Folder Structure

```bash
FactSumEva/
│
├── data/                               # Raw and processed data with factuality scores
├── FENICE/                             # Imported FENICE framework
├── notebooks/                          # Jupyter notebooks for analysis
├── scripts/                            # Preprocessing, generation, and evaluation scripts
├── results/                            # Outputs from experiments and figures
│   ├── confusion_matrix/               # FENICE vs. GPT-4 variants
│   ├── factual_summaries_full_transcript/    # Outputs for factual silver summaries
│   ├── hallucinated_summaries_full_transcript/ # Outputs for hallucinated summaries
│   ├── fenice_avg_vs_min/              # Avg vs. Min aggregation strategy results
│   ├── fenice_vs_bertscore_claiml_level_eval_auc/ # FENICE vs. BERTScore at claim-level
│   ├── final_eval_dataset/             # Final processed dataset with claims and labels
│   ├── hallucination_type_sensitivity/ # Detection sensitivity by hallucination type
│   ├── len_vs_hallucination/           # Effect of summary/claim length on factuality
│   ├── original_transcripts_statistics/ # Statistics from raw transcripts
│   ├── synthetic_dataset_statistics/   # Stats from generated summaries and edits
│   └── threshold_eval/                 # Precision, recall, F1 across thresholds
│
├── .env                                # OpenAI API key (user-created)
├── LICENSE.txt                         # FENICE license terms
└── README.md                           # Project overview and instructions
```

---

## Notes

- This repository does not release private or sensitive data.  
- The code assumes you have permission to use OpenAI’s API.  
- Please cite both this project and the FENICE paper if used in academic or applied research.  
