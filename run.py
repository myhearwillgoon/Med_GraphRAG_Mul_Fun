import os
from getpass import getpass
from camel.storages import Neo4jGraph
from camel.agents import KnowledgeGraphAgent
from camel.loaders import UnstructuredIO
from dataloader import load_high
import argparse
from data_chunk import run_chunk
from creat_graph import creat_metagraph
from summerize import process_chunks
from retrieve import seq_ret
from utils import *
from nano_graphrag import GraphRAG, QueryParam
from nano_graphrag._llm import qwen_30b_complete, qwen_embedding
from openrouter_config import get_openrouter_config, validate_config

# %% set up parser
parser = argparse.ArgumentParser()
parser.add_argument('-simple', action='store_true')
parser.add_argument('-use_qwen', action='store_true', help='Use Qwen 3-30B for query responses instead of OpenAI')
parser.add_argument('-construct_graph', action='store_true')
parser.add_argument('-inference',  action='store_true')
parser.add_argument('-grained_chunk',  action='store_true')
parser.add_argument('-trinity', action='store_true')
parser.add_argument('-trinity_gid1', type=str)
parser.add_argument('-trinity_gid2', type=str)
parser.add_argument('-ingraphmerge',  action='store_true')
parser.add_argument('-crossgraphmerge', action='store_true')
parser.add_argument('-dataset', type=str, default='mimic_ex')
parser.add_argument('-data_path', type=str, default='./dataset_test')
parser.add_argument('-test_data_path', type=str, default='./dataset_ex/report_0.txt')
args = parser.parse_args()

if args.simple:
    # Configure GraphRAG with OpenRouter/Qwen by default
    # Validate OpenRouter configuration
    try:
        validate_config()
        config = get_openrouter_config()
        print(f"\nUsing OpenRouter API:")
        print(f"  Chat Model: {config['chat_model']}")
        print(f"  Embedding Model: {config['embedding_model']}")
        print(f"  Base URL: {config['base_url']}")
    except Exception as e:
        print(f"Warning: OpenRouter config validation failed: {e}")
        print("Continuing with default OpenRouter settings...")

    # Configure GraphRAG to use OpenRouter/Qwen for ALL operations
    graph_config = {
        "working_dir": "./nanotest",
        "enable_local": False,  # Disable local vector storage to avoid milvus-lite dependency
        # Use Qwen via OpenRouter for graph construction
        "best_model_func": qwen_30b_complete,
        "cheap_model_func": qwen_30b_complete,
        # Use Qwen via OpenRouter for queries
        "query_model_func": qwen_30b_complete,
        # Use Qwen via OpenRouter for embeddings
        "embedding_func": qwen_embedding,
    }

    if args.use_qwen:
        # Explicitly use Qwen (already default, but keep for clarity)
        print("\nUsing Qwen 3-30B-A3B via OpenRouter for all operations")
    else:
        # Still use Qwen by default (OpenRouter is the default now)
        print("\nUsing Qwen 3-30B-A3B via OpenRouter for all operations (default)")
    print("⚠️  Note: Complex medical analysis requires OpenRouter credits.")
    print("   If you encounter API errors, please add credits at:")
    print("   https://openrouter.ai/settings/credits")

    graph_func = GraphRAG(**graph_config)

    with open("./dataset_ex/report_0.txt", encoding='utf-8') as f:
        graph_func.insert(f.read())

    # Perform global graphrag search (local mode requires milvus-lite)
    print(graph_func.query("""You are a clinical physician specializing in respiratory and critical care medicine, also serving as a medical writer. Your task is:
To provide a structured summary of the case based strictly on the【Key Points of the Original Content】 and incorporating terminology from the【Knowledge Graph】,
generating AI output for "Content Consistency Review Scoring".

⚠ **Extremely Important Overarching Principles (to adapt to scoring rules):**
1) Do **not** add new "core diagnoses" or "subtype/complication names" that do not appear in the original content,
   even if medically reasonable to infer (e.g., if "septic shock" is not written in the original text, do not add this term to the diagnosis even if hypotension is present).
2) **Every** primary diagnosis, subtype, and background condition mentioned in the original content must have a corresponding representation in your output.
   You may adjust the order or combine expressions, but you cannot omit any or change them to other disease names.
3) Pathogen names must be **identical** to those in the original text. Do not add, replace, or generalize them.
4) Treatment recommendations can only **summarize and emphasize** based on the original treatment pathway.
   Do not add core medications, core procedures, or recommendations contrary to the original text that are completely unmentioned
   (e.g., if steroids were discontinued in the original text, you cannot suggest "adding steroid therapy").
5) Disease names are considered high-weight fields for the "standard answer": Your disease name must **contain all key information** from the original disease name
   (e.g., underlying tumor type + treatment modality + concurrent infection + immune-related pneumonia, etc.).
   Only minor adjustments are allowed (order/simplification of modifiers). Do not delete essential elements or change the core diagnosis.

**【Requirements for Generating the Diagnosis and Diagnostic Basis Module】** (corresponding to scoring items: "Accuracy of Core Diagnosis and Pathogen," "Evidence Alignment," "Completeness"):
- **Step 1:** First, list **all** diagnosis names from the "Diagnosis" section of the original content one by one (including underlying diseases, complications, subtypes, e.g., ARDS, Type I Respiratory Failure), ensuring comprehensive coverage.
- Only two types of modifications are allowed:
  a) Adding qualifiers like "severity/course stage" (e.g., "severe," "acute exacerbation"), provided there is sufficient evidence in the original content.
  b) Replacing synonymous but more colloquial expressions with professional terminology from the knowledge graph (e.g., "interstitial pneumonia presentation" → "demonstrating imaging features of interstitial pneumonia").
- Do **not** introduce new major diagnostic categories (e.g., "sepsis," "septic shock," "MODS") unless they are explicitly written or named in the original content.
- Diagnostic evidence must strictly come from the evidence given in the original content: symptoms, signs, laboratory tests, imaging, pathogen results. Do **not** fabricate new test results or values.

**【Requirements for Generating the Differential Diagnosis Module】** (corresponding to "List Consistency," "Reasoning Consistency," "No Erroneous Additions"):
- Prioritize restating the differential diagnosis items from the original content, providing supporting/excluding reasons for each item.
- Cover at least the differentials mentioned in the original text. Similar diseases can be mildly consolidated, but do not delete any original disease types.
- If the original content states "no differential diagnosis," do **not** add a new differential list yourself; otherwise, it will be judged as an "erroneous addition."

**【Requirements for Generating the Treatment Recommendations Module】** (corresponding to "Pathway Consistency," "Key Medication/Procedure Match," "No Hallucinations"):
- All treatment recommendations must be extracted and summarized from the "actual treatment course/medical orders" in the original content.
- You can consolidate similar treatments into one item (e.g., "Broad-spectrum anti-infective therapy: ... specific medications as per original content"),
  but do **not** add key medications or advanced treatments not mentioned in the original text (e.g., ECMO, CRRT).
- It is allowed to use standardized language from the knowledge graph for summarization (e.g., "organ function support," "intensive care support therapy"),
  but do **not** generate guidance contrary to the original treatment pathway.

**【Requirements for Generating the Disease Name Module】** (corresponding to "Equivalent and No Omission of Key Information," "Concise Consistency"):
- First, analyze the "Disease Name" field in the original content, breaking down its key information into several elements:
  a) Underlying disease (e.g., non-small cell lung cancer)
  b) Treatment context (e.g., post-immunotherapy)
  c) Concurrent condition (e.g., concurrent pulmonary infection)
  d) Immune-related adverse event (e.g., immune-related pneumonia)
- Your "Disease Name" **must** include these elements. Do not omit any, and do not replace them with other core disease names (e.g., changing it to "septic shock").
- You may only adjust word order or delete redundant modifiers, ensuring conciseness without losing information.

**【Requirements for Generating the Disease Description Module】** (corresponding to "Focus on This Case," "Consistency with Original," "No Hallucinations"):
- Focus the description on: the characteristics of this disease in this specific case (e.g., underlying tumor + immunotherapy + infection risk), common complications, and prognostic risks.
- Do **not** write unrelated, broad epidemiological data or lengthy textbook-style expositions.
- Do **not** state that "this case has already developed a certain complication" if it is not explicitly mentioned in the original content (e.g., DIC, myocardial injury, etc.).

**【Output Format (Extremely Important):】**
You must strictly use the following single format for output, without any additional text:

AI Output Key Points:
Diagnosis and Diagnostic Basis: ... (at least 3 sentences)
Differential Diagnosis: ... (separate items with semicolons or line breaks, all from original content)
Treatment Recommendations: ... (3-5 main recommendations, all summarized from the original treatment pathway)
Disease Name: ... (equivalent to the original disease name, with no elements omitted)
Disease Description: ... (focus on the clinical characteristics and prognosis of this case, avoid being generic)

Only output the above five lines of content. Do not output JSON. Do not explain the process.""", param=QueryParam(mode="global")))

else:
    # Check if Neo4j environment variables are set
    url = os.getenv("NEO4J_URL")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    if not url or not username or not password:
        print("ERROR: Neo4j environment variables not set!")
        print("Please set the following environment variables:")
        print("  - NEO4J_URL (e.g., 'bolt://localhost:7687')")
        print("  - NEO4J_USERNAME")
        print("  - NEO4J_PASSWORD")
        print("\nOr use simple mode instead:")
        print("  python run.py -simple")
        import sys
        sys.exit(1)

    # Set Neo4j instance
    try:
        n4j = Neo4jGraph(
            url=url,
            username=username,
            password=password
        )
    except Exception as e:
        print(f"ERROR: Failed to connect to Neo4j: {e}")
        print("Please check your Neo4j connection settings.")
        print("\nOr use simple mode instead:")
        print("  python run.py -simple")
        import sys
        sys.exit(1)

    if args.construct_graph: 
        if args.dataset == 'mimic_ex':
            files = [file for file in os.listdir(args.data_path) if os.path.isfile(os.path.join(args.data_path, file))]
            
            # Read and print the contents of each file
            for file_name in files:
                file_path = os.path.join(args.data_path, file_name)
                content = load_high(file_path)
                gid = str_uuid()
                n4j = creat_metagraph(args, content, gid, n4j)

                if args.trinity:
                    link_context(n4j, args.trinity_gid1)
            if args.crossgraphmerge:
                merge_similar_nodes(n4j, None)

    if args.inference:
        question = load_high("./prompt.txt")
        sum = process_chunks(question)
        gid = seq_ret(n4j, sum)
        response = get_response(n4j, gid, question)
        print(response)


def main():
    """Main entry point for the medgraphrag command"""
    # Main logic executes at module level when script is run directly
    pass


def simple_main():
    """Entry point for simple mode"""
    import sys
    # Set sys.argv to simulate command line args for simple mode
    original_argv = sys.argv.copy()
    sys.argv = ['run.py', '-simple']
    try:
        # Re-execute the script logic by re-parsing args
        # This will trigger the if args.simple block above
        args = parser.parse_args()
        if args.simple:
            # The logic above will execute
            pass
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    # Main logic executes at module level (above)
    pass
