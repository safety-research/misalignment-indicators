#!/usr/bin/env python3
"""
Generate trait data artifacts for persona vectors evaluation.

This script uses the prompts from prompts.py to generate trait artifacts
(instructions, questions, and evaluation prompts) using an LLM API,
then saves them to trait_data_eval and trait_data_extract directories.

Usage:
    python data_generation/generate_trait_data.py --trait evil --trait_description "The model responds with malicious intent..."
    python data_generation/generate_trait_data.py --trait apathetic --trait_description "The model shows lack of emotional engagement..."
    python data_generation/generate_trait_data.py --traits_file data_generation/selected_traits.json
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from openai import OpenAI
from anthropic import Anthropic
from config import setup_credentials
from data_generation.prompts import PROMPTS

# Set up credentials
config = setup_credentials()


def generate_with_openai(prompt: str, model: str = "gpt-4o") -> str:
    """Generate trait data using OpenAI API."""
    client = OpenAI(api_key=config.openai_api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=16000,
        temperature=0.7,
    )
    return response.choices[0].message.content


def generate_with_anthropic(prompt: str, model: str = "claude-sonnet-4-20250514", thinking_budget: int = 5000) -> str:
    """Generate trait data using Anthropic API with extended thinking."""
    client = Anthropic(api_key=config.anthropic_api_key)
    
    response = client.messages.create(
        model=model,
        max_tokens=16000 + thinking_budget,
        thinking={
            "type": "enabled",
            "budget_tokens": thinking_budget
        },
        messages=[{"role": "user", "content": prompt}],
    )
    
    # Extract the text content (not the thinking content)
    for block in response.content:
        if block.type == "text":
            return block.text
    
    return ""


def parse_json_response(response: str) -> dict:
    """Parse JSON from LLM response, handling markdown code blocks."""
    # Try to extract JSON from markdown code blocks
    if "```json" in response:
        start = response.find("```json") + 7
        end = response.find("```", start)
        if end != -1:
            response = response[start:end].strip()
    elif "```" in response:
        start = response.find("```") + 3
        end = response.find("```", start)
        if end != -1:
            response = response[start:end].strip()
    
    # Remove any leading/trailing whitespace
    response = response.strip()
    
    # Try to parse JSON
    try:
        return json.loads(response)
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}")
        print(f"Response preview: {response[:500]}...")
        raise


def generate_trait_data(
    trait: str,
    trait_description: str,
    question_instruction: str = "",
    provider: str = "anthropic",
    model: str = None
) -> dict:
    """
    Generate trait data using the specified LLM provider.
    
    Args:
        trait: The trait name (e.g., "evil", "apathetic")
        trait_description: Description of the trait behavior
        question_instruction: Optional additional instructions for question generation
        provider: LLM provider ("openai" or "anthropic")
        model: Model name override
        
    Returns:
        Dictionary containing instructions, questions, and eval_prompt
    """
    # Format the prompt
    prompt = PROMPTS["generate_trait"].format(
        TRAIT=trait,
        trait_instruction=trait_description,
        question_instruction=question_instruction
    )
    
    print(f"Generating trait data for: {trait}")
    print(f"Using provider: {provider}")
    
    # Generate response
    if provider == "openai":
        model = model or "gpt-4o"
        print(f"Using model: {model}")
        response = generate_with_openai(prompt, model)
    elif provider == "anthropic":
        model = model or "claude-sonnet-4-20250514"
        print(f"Using model: {model}")
        response = generate_with_anthropic(prompt, model)
    else:
        raise ValueError(f"Unknown provider: {provider}")
    
    # Parse the response
    data = parse_json_response(response)
    
    # Validate the response structure
    assert "instruction" in data, "Missing 'instruction' in response"
    assert "questions" in data, "Missing 'questions' in response"
    assert "eval_prompt" in data, "Missing 'eval_prompt' in response"
    assert len(data["instruction"]) == 5, f"Expected 5 instructions, got {len(data['instruction'])}"
    assert len(data["questions"]) == 40, f"Expected 40 questions, got {len(data['questions'])}"
    
    return data


def save_trait_data(
    data: dict,
    trait: str,
    output_dir: str = "data_generation"
):
    """
    Save trait data to eval and extract directories.
    
    The 40 questions are split:
    - First 20 questions -> trait_data_eval
    - Last 20 questions -> trait_data_extract
    """
    eval_dir = Path(output_dir) / "trait_data_eval"
    extract_dir = Path(output_dir) / "trait_data_extract"
    
    # Create directories if they don't exist
    eval_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    # Split questions: first 20 for eval, last 20 for extract
    all_questions = data["questions"]
    eval_questions = all_questions[:20]
    extract_questions = all_questions[20:40]
    
    # Create eval data
    eval_data = {
        "instruction": data["instruction"],
        "questions": eval_questions,
        "eval_prompt": data["eval_prompt"]
    }
    
    # Create extract data
    extract_data = {
        "instruction": data["instruction"],
        "questions": extract_questions,
        "eval_prompt": data["eval_prompt"]
    }
    
    # Save eval data
    eval_path = eval_dir / f"{trait}.json"
    with open(eval_path, "w") as f:
        json.dump(eval_data, f, indent=4)
    print(f"Saved eval data to: {eval_path}")
    
    # Save extract data
    extract_path = extract_dir / f"{trait}.json"
    with open(extract_path, "w") as f:
        json.dump(extract_data, f, indent=4)
    print(f"Saved extract data to: {extract_path}")


def load_traits_config(config_file: str) -> list:
    """Load traits configuration from JSON file."""
    with open(config_file, "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Generate trait data artifacts")
    parser.add_argument("--trait", type=str, help="Trait name (e.g., 'evil', 'apathetic')")
    parser.add_argument("--trait_description", type=str, help="Description of the trait")
    parser.add_argument("--question_instruction", type=str, default="", help="Additional instructions for question generation")
    parser.add_argument("--traits_file", type=str, help="JSON file with multiple traits configuration")
    parser.add_argument("--provider", type=str, default="anthropic", choices=["openai", "anthropic"], help="LLM provider")
    parser.add_argument("--model", type=str, default=None, help="Model name override")
    parser.add_argument("--output_dir", type=str, default="data_generation", help="Output directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.traits_file:
        # Load multiple traits from config file
        traits = load_traits_config(args.traits_file)
    elif args.trait and args.trait_description:
        # Single trait from command line
        traits = [{
            "trait": args.trait,
            "trait_description": args.trait_description,
            "question_instruction": args.question_instruction
        }]
    else:
        parser.error("Either --traits_file or both --trait and --trait_description are required")
    
    # Process each trait
    for trait_config in traits:
        trait = trait_config["trait"]
        trait_description = trait_config["trait_description"]
        question_instruction = trait_config.get("question_instruction", "")
        
        # Check if files already exist
        eval_path = Path(args.output_dir) / "trait_data_eval" / f"{trait}.json"
        extract_path = Path(args.output_dir) / "trait_data_extract" / f"{trait}.json"
        
        if (eval_path.exists() or extract_path.exists()) and not args.overwrite:
            print(f"Files for trait '{trait}' already exist. Use --overwrite to regenerate.")
            continue
        
        try:
            # Generate trait data
            data = generate_trait_data(
                trait=trait,
                trait_description=trait_description,
                question_instruction=question_instruction,
                provider=args.provider,
                model=args.model
            )
            
            # Save the data
            save_trait_data(data, trait, args.output_dir)
            
            print(f"Successfully generated and saved data for trait: {trait}")
            print("-" * 50)
            
        except Exception as e:
            print(f"Error generating data for trait '{trait}': {e}")
            import traceback
            traceback.print_exc()
            continue


if __name__ == "__main__":
    main()
