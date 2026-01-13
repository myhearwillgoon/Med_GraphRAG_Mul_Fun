# MDT Cases GraphRAG Processing Pipeline

This pipeline processes the first 5 MDT cases from CSV through Medical GraphRAG to generate structured medical outputs.

## Quick Start - Terminal Commands

### Option 1: Using PowerShell (Windows)

```powershell
cd "D:\Meta Chip\Medical_Graphrag\Medical-Graph-RAG"
python process_mdt_cases.py --input_csv "D:\Meta Chip\迈特芯 医学Agent初始数据\MDT病例100例的副本.csv" --num_cases 5 --output_dir "./mdt_outputs"
```

### Option 2: Using Python directly

```bash
cd "D:\Meta Chip\Medical_Graphrag\Medical-Graph-RAG"
python process_mdt_cases.py --num_cases 5
```

### Option 3: Using the PowerShell script

```powershell
cd "D:\Meta Chip\Medical_Graphrag\Medical-Graph-RAG"
.\run_mdt_pipeline.ps1
```

## Command Line Arguments

- `--input_csv`: Path to input CSV file (default: `D:\Meta Chip\迈特芯 医学Agent初始数据\MDT病例100例的副本.csv`)
- `--num_cases`: Number of cases to process (default: 5)
- `--output_dir`: Output directory for results (default: `./mdt_outputs`)

## Input Format

The CSV file should contain the following 6 input categories:
- 患者ID (Patient ID)
- 患者病例 (Patient Case History)
- 症状体征 (Symptoms and Signs)
- 常规检查 (Routine Examinations)
- 病原学检查 (Pathogen Examinations)
- 影像学检查 (Imaging Examinations)

## Output Format

For each case, the pipeline generates structured output with 5 fields:

```
AI输出关键点：
诊断及诊断依据: [Diagnosis and diagnostic basis]
鉴别诊断: [Differential diagnosis]
治疗建议: [Treatment recommendations]
病种名称: [Disease name]
病种描述: [Disease description]
```

## Output Files

Each case generates:
- `{patient_id}_output.json`: Complete results in JSON format
- `{patient_id}_output.txt`: Formatted text output
- `processing_summary.json`: Summary of all processed cases

## Requirements

- Python 3.10+
- Medical GraphRAG dependencies
- OpenRouter API key configured (see `openrouter_config.py`)
- Qwen models via OpenRouter:
  - Chat: `qwen/qwen3-30b-a3b`
  - Embedding: `qwen/qwen3-embedding-4b`

## Processing Flow

1. **CSV Extraction**: Extract first N cases with 6 input categories
2. **Case Formatting**: Combine categories into structured medical text
3. **GraphRAG Insertion**: Insert case text and build knowledge graph
4. **Graph Query**: Query graph for relevant medical context
5. **Output Generation**: Generate structured output using medical prompt
6. **Result Storage**: Save outputs in JSON and text formats

## Troubleshooting

### CSV Encoding Issues
If you encounter encoding errors, the script automatically tries both `utf-8-sig` and `gbk` encodings.

### OpenRouter Configuration
Ensure your `.env` file contains:
```
OPENROUTER_API_KEY=your_api_key
OPENROUTER_CHAT_MODEL=qwen/qwen3-30b-a3b
OPENROUTER_EMBEDDING_MODEL=qwen/qwen3-embedding-4b
```

### GraphRAG Errors
If graph construction fails, check:
- Working directory permissions
- Vector database dependencies (Milvus-lite)
- API rate limits

## Example Output Structure

```json
{
  "patient_id": "patient-1",
  "case_index": 1,
  "timestamp": "2024-01-01T12:00:00",
  "parsed_output": {
    "诊断及诊断依据": "...",
    "鉴别诊断": "...",
    "治疗建议": "...",
    "病种名称": "...",
    "病种描述": "..."
  },
  "is_valid": true
}
```

