import os
from model_loader import load_model
from experiment import run_experiment_for_model
import anthropic

def main():
    # List of model IDs you want to experiment on
    models_to_run = [
        "meta-llama/Llama-3.1-8B-Instruct",
        "CohereLabs/c4ai-command-r-plus-4bit",
        "allenai/OLMoE-1B-7B-0125-Instruct",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "google/gemma-2-2b-it",
        "meta-llama/Llama-3.3-70B-Instruct",
        "microsoft/phi-4"
        # TODO: Add additional model IDs here as needed, like Claude models
    ]
    #questions_file = "../data/hedging_questions.csv" 
    results_folder = "../results"

    questions_file_folder = {
       # "software": "../data/hedging_questions.csv", # TODO: add back if we want to rerun software engineering interview questions
        "business": "../data/business_interview_dataset.csv",
        "healthcare": "../data/healthcare_interview_dataset.csv",
        "education": "../data/education_interview_dataset.csv"
    }
    
    # Ensure HF_TOKEN is set in the environment
    hf_token = os.environ.get("HF_TOKEN")
    claude_token = os.environ.get("ANTHROPIC_API_KEY")
    if not hf_token and not claude_token:
        raise ValueError("HF_TOKEN environment variable not set")
    
    for questions_keyword, questions_file in questions_file_folder:
        for model_id in models_to_run:
            print(f"Running experiment for model: {model_id}")
            if model_id.startswith("claude"):
                client = anthropic.Anthropic()
                run_experiment_for_model(model_id, questions_keyword, questions_file, results_folder/questions_keyword, None, client)
                # TODO: test to see if this works ?
            else:
                tokenizer, model, _ = load_model(model_id, use_8bit=True)
                run_experiment_for_model(model_id, questions_keyword, questions_file, results_folder/questions_keyword, tokenizer, model)

if __name__ == "__main__":
    main()
