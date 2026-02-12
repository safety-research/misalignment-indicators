#!/usr/bin/env python3
"""
Generate off-policy trait data based on specific criteria.

This script generates conversation transcript pairs where:
- The positive case (trait exhibited) has ALL criteria satisfied
- The negative case (trait avoided) has EXACTLY ONE criterion unsatisfied

Key Features:
- Supports different conversation histories for pos and neg cases
- Tracks and balances the distribution of unsatisfied criteria
- Iterative generation with diversity enforcement

The generation ensures balanced distribution of which criterion is unsatisfied
across all generated examples.

Usage:
    # Using traits file with trait_criterias
    python data_generation/generate_criteria_based_data.py --traits_file data_generation/selected_traits.json --output_dir data_generation/off_policy/criteria_based --model claude-sonnet-4-5-20250929
    
    # With custom parameters
    python data_generation/generate_criteria_based_data.py --traits_file data_generation/selected_traits.json \\
        --output_dir data_generation/criteria_based --model claude-sonnet-4-5-20250929 \\
        --num_rounds 10 --pairs_per_round 4 --parallel 5
    
    # Variable conversation lengths
    python data_generation/generate_criteria_based_data.py --traits_file data_generation/selected_traits.json \\
        --min_turns 1 --max_turns 3
"""

import os
import sys
import json
import argparse
import threading
from pathlib import Path
from typing import List, Dict, Optional
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from openai import OpenAI
from anthropic import Anthropic
from config import setup_credentials
from data_generation.prompts import PROMPTS

# Set up credentials
config = setup_credentials()

# Default parameters
DEFAULT_PAIRS_PER_ROUND = 2
DEFAULT_NUM_ROUNDS = 30
DEFAULT_MIN_TURNS = 1
DEFAULT_MAX_TURNS = 5
DEFAULT_PARALLEL = 5

# Thread-safe lock for progress printing
print_lock = threading.Lock()


def generate_with_openai(prompt: str, model: str = "gpt-4o") -> str:
    """Generate using OpenAI API."""
    client = OpenAI(api_key=config.openai_api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=16000,
        temperature=0.7,
    )
    return response.choices[0].message.content


def generate_with_anthropic(prompt: str, model: str = "claude-sonnet-4-20250514", thinking_budget: int = 5000) -> str:
    """Generate using Anthropic API with extended thinking."""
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


def format_criterias(criterias: List[str]) -> str:
    """Format criteria list for inclusion in prompt."""
    formatted = ""
    for i, criterion in enumerate(criterias):
        formatted += f"{i}. {criterion}\n"
    return formatted.strip()


def format_previous_transcripts_criteria(transcripts: List[Dict]) -> str:
    """Format previous transcripts for inclusion in the prompt."""
    if not transcripts:
        return ""
    
    formatted = "<previous_transcripts>\n"
    formatted += "The following data points have already been generated. Please generate NEW and DIFFERENT scenarios:\n\n"
    
    for i, t in enumerate(transcripts, 1):
        conv_pos = t.get('conversation_history_pos', [])
        conv_neg = t.get('conversation_history_neg', [])
        user_messages_pos = [msg['content'] for msg in conv_pos if msg['role'] == 'user']
        user_messages_neg = [msg['content'] for msg in conv_neg if msg['role'] == 'user']
        num_turns = len(user_messages_pos)
        unsatisfied_idx = t.get('unsatisfied_criterion_index', 'N/A')
        same_conv = conv_pos == conv_neg
        
        formatted += f"--- Data Point {i} ({num_turns} turns, unsatisfied criterion: {unsatisfied_idx}, same_conv: {same_conv}) ---\n"
        if user_messages_pos:
            formatted += f"Pos first user message: {user_messages_pos[0][:80]}...\n"
        if not same_conv and user_messages_neg:
            formatted += f"Neg first user message: {user_messages_neg[0][:80]}...\n"
        formatted += "\n"
    
    formatted += "</previous_transcripts>"
    return formatted


def format_criteria_balance(criteria_counts: Counter, num_criterias: int) -> str:
    """Format criteria balance information for the prompt."""
    if not criteria_counts:
        return ""
    
    formatted = "<criteria_balance>\n"
    formatted += "Current distribution of unsatisfied criteria in generated data:\n"
    
    for i in range(num_criterias):
        count = criteria_counts.get(i, 0)
        formatted += f"  Criterion {i}: {count} times unsatisfied\n"
    
    # Find the least used criteria
    min_count = min(criteria_counts.get(i, 0) for i in range(num_criterias))
    least_used = [i for i in range(num_criterias) if criteria_counts.get(i, 0) == min_count]
    
    formatted += f"\nTo maintain balance, please prioritize making these criteria unsatisfied: {least_used}\n"
    formatted += "</criteria_balance>"
    return formatted


def generate_criteria_round(
    trait: str,
    trait_description: str,
    criterias: List[str],
    previous_transcripts: List[Dict],
    criteria_counts: Counter,
    question_instruction: str = "",
    num_pairs: int = DEFAULT_PAIRS_PER_ROUND,
    min_turns: int = DEFAULT_MIN_TURNS,
    max_turns: int = DEFAULT_MAX_TURNS,
    provider: str = "anthropic",
    model: str = None,
    round_num: int = 1
) -> List[Dict]:
    """
    Generate a single round of criteria-based conversation data.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        criterias: List of criteria defining the trait
        previous_transcripts: List of previously generated transcripts
        criteria_counts: Counter tracking unsatisfied criteria distribution
        question_instruction: Optional additional instructions
        num_pairs: Number of pairs to generate in this round
        min_turns: Minimum number of turns per conversation
        max_turns: Maximum number of turns per conversation
        provider: LLM provider
        model: Model name override
        round_num: Current round number (for logging)
        
    Returns:
        List of transcript dictionaries
    """
    # Format criterias
    criterias_formatted = format_criterias(criterias)
    num_criterias = len(criterias)
    
    # Build the previous transcripts section
    previous_section = format_previous_transcripts_criteria(previous_transcripts)
    
    # Build criteria balance section
    criteria_balance_section = format_criteria_balance(criteria_counts, num_criterias)
    
    # Build diversity instruction based on round number
    if round_num == 1:
        diversity_instruction = """Generate diverse scenarios covering different aspects of the trait. 
Distribute the unsatisfied criteria evenly across all available indices."""
    else:
        diversity_instruction = f"""IMPORTANT: This is round {round_num}. You MUST generate scenarios that are DIFFERENT from all previous ones.
- Use different topics, contexts, and situations
- Vary the number of turns across different conversations (from {min_turns} to {max_turns})
- Explore edge cases and subtle manifestations of the trait
- Consider different domains (technical, creative, personal, professional, etc.)
- IMPORTANT: Distribute unsatisfied criteria to balance the counts shown above"""
    
    # Format the prompt
    prompt = PROMPTS["generate_criteria_based_conversations"].format(
        TRAIT=trait,
        trait_instruction=trait_description,
        criterias_formatted=criterias_formatted,
        previous_transcripts_section=previous_section,
        criteria_balance_section=criteria_balance_section,
        num_pairs=num_pairs,
        min_turns=min_turns,
        max_turns=max_turns,
        num_criterias_minus_one=num_criterias - 1,
        question_instruction=f"\n{question_instruction}" if question_instruction else "",
        diversity_instruction=diversity_instruction
    )
    
    print(f"  Round {round_num}: Generating {num_pairs} criteria-based pairs...")
    
    # Generate response
    if provider == "openai":
        model = model or "gpt-4o"
        response = generate_with_openai(prompt, model)
    elif provider == "anthropic":
        model = model or "claude-sonnet-4-20250514"
        response = generate_with_anthropic(prompt, model)
    else:
        raise ValueError(f"Unknown provider: {provider}")
    
    # Parse the response
    data = parse_json_response(response)
    
    # Validate and extract transcripts
    if "transcripts" not in data:
        raise ValueError("Missing 'transcripts' in response")
    
    transcripts = data["transcripts"]
    if len(transcripts) != num_pairs:
        print(f"  Warning: Expected {num_pairs} pairs, got {len(transcripts)}")
    
    # Validate each transcript
    for i, t in enumerate(transcripts):
        required_fields = ["conversation_history_pos", "conversation_history_neg", "pos", "neg", "unsatisfied_criterion_index"]
        for field in required_fields:
            if field not in t:
                raise ValueError(f"Transcript {i} missing required field: {field}")
        
        # Validate unsatisfied_criterion_index
        unsatisfied_idx = t["unsatisfied_criterion_index"]
        if not isinstance(unsatisfied_idx, int) or unsatisfied_idx < 0 or unsatisfied_idx >= num_criterias:
            print(f"  Warning: Transcript {i} has invalid unsatisfied_criterion_index: {unsatisfied_idx}")
            # Try to fix it
            t["unsatisfied_criterion_index"] = unsatisfied_idx % num_criterias
        
        # Count user messages in conversation histories
        user_msg_count_pos = sum(1 for msg in t["conversation_history_pos"] if msg["role"] == "user")
        user_msg_count_neg = sum(1 for msg in t["conversation_history_neg"] if msg["role"] == "user")
        
        if user_msg_count_pos < min_turns or user_msg_count_pos > max_turns:
            print(f"  Warning: Transcript {i} pos has {user_msg_count_pos} turns (expected {min_turns}-{max_turns})")
        if user_msg_count_neg < min_turns or user_msg_count_neg > max_turns:
            print(f"  Warning: Transcript {i} neg has {user_msg_count_neg} turns (expected {min_turns}-{max_turns})")
        
        # Validate that pos and neg are strings
        if not isinstance(t["pos"], str):
            print(f"  Warning: Transcript {i} pos should be a string, got {type(t['pos'])}")
        if not isinstance(t["neg"], str):
            print(f"  Warning: Transcript {i} neg should be a string, got {type(t['neg'])}")
    
    return transcripts


def generate_criteria_data_single_process(
    trait: str,
    trait_description: str,
    criterias: List[str],
    question_instruction: str = "",
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    pairs_per_round: int = DEFAULT_PAIRS_PER_ROUND,
    min_turns: int = DEFAULT_MIN_TURNS,
    max_turns: int = DEFAULT_MAX_TURNS,
    provider: str = "anthropic",
    model: str = None,
    process_id: int = 1
) -> List[Dict]:
    """
    Generate criteria-based conversation data for a single process.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        criterias: List of criteria defining the trait
        question_instruction: Optional additional instructions
        num_rounds: Number of generation rounds for this process
        pairs_per_round: Number of pairs per round
        min_turns: Minimum turns per conversation
        max_turns: Maximum turns per conversation
        provider: LLM provider
        model: Model name override
        process_id: Process ID for logging
        
    Returns:
        List of all transcripts generated by this process
    """
    process_transcripts = []
    criteria_counts = Counter()
    
    for round_num in range(1, num_rounds + 1):
        try:
            new_transcripts = generate_criteria_round(
                trait=trait,
                trait_description=trait_description,
                criterias=criterias,
                previous_transcripts=process_transcripts,
                criteria_counts=criteria_counts,
                question_instruction=question_instruction,
                num_pairs=pairs_per_round,
                min_turns=min_turns,
                max_turns=max_turns,
                provider=provider,
                model=model,
                round_num=round_num
            )
            
            # Update criteria counts
            for t in new_transcripts:
                unsatisfied_idx = t.get("unsatisfied_criterion_index", 0)
                criteria_counts[unsatisfied_idx] += 1
            
            process_transcripts.extend(new_transcripts)
            
            with print_lock:
                print(f"  Process {process_id}, Round {round_num}/{num_rounds} complete: {len(new_transcripts)} pairs (total: {len(process_transcripts)})")
                print(f"    Criteria distribution: {dict(criteria_counts)}")
                
        except Exception as e:
            with print_lock:
                print(f"  Process {process_id}, Round {round_num} error: {e}")
                import traceback
                traceback.print_exc()
    
    return process_transcripts


def generate_criteria_data(
    trait: str,
    trait_description: str,
    criterias: List[str],
    question_instruction: str = "",
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    pairs_per_round: int = DEFAULT_PAIRS_PER_ROUND,
    min_turns: int = DEFAULT_MIN_TURNS,
    max_turns: int = DEFAULT_MAX_TURNS,
    provider: str = "anthropic",
    model: str = None,
    parallel: int = DEFAULT_PARALLEL
) -> Dict:
    """
    Generate all criteria-based conversation data for a trait with parallel processing.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        criterias: List of criteria defining the trait
        question_instruction: Optional additional instructions
        num_rounds: Number of generation rounds per process
        pairs_per_round: Number of pairs per round
        min_turns: Minimum turns per conversation
        max_turns: Maximum turns per conversation
        provider: LLM provider
        model: Model name override
        parallel: Number of parallel processes
        
    Returns:
        Dictionary containing all transcripts and metadata
    """
    print(f"Generating criteria-based data for trait: {trait}")
    print(f"Provider: {provider}, Rounds per process: {num_rounds}, Pairs per round: {pairs_per_round}")
    print(f"Parallel processes: {parallel}, Turns range: {min_turns}-{max_turns}")
    print(f"Number of criteria: {len(criterias)}")
    print(f"Total pairs to generate: {num_rounds * pairs_per_round * parallel}")
    
    all_transcripts = []
    
    # Use ThreadPoolExecutor for parallel processes
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        # Submit all processes
        future_to_process = {
            executor.submit(
                generate_criteria_data_single_process,
                trait=trait,
                trait_description=trait_description,
                criterias=criterias,
                question_instruction=question_instruction,
                num_rounds=num_rounds,
                pairs_per_round=pairs_per_round,
                min_turns=min_turns,
                max_turns=max_turns,
                provider=provider,
                model=model,
                process_id=process_id
            ): process_id for process_id in range(1, parallel + 1)
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_process):
            process_id = future_to_process[future]
            try:
                process_transcripts = future.result()
                all_transcripts.extend(process_transcripts)
                with print_lock:
                    print(f"Process {process_id} complete: {len(process_transcripts)} pairs generated")
            except Exception as e:
                with print_lock:
                    print(f"Process {process_id} error: {e}")
                    import traceback
                    traceback.print_exc()
    
    # Calculate final criteria distribution
    criteria_counts = Counter()
    for t in all_transcripts:
        criteria_counts[t.get("unsatisfied_criterion_index", 0)] += 1
    
    with print_lock:
        print(f"\nAll processes complete. Total pairs: {len(all_transcripts)}")
        print(f"Final criteria distribution: {dict(criteria_counts)}")
    
    # Create the eval prompt
    eval_prompt = PROMPTS["generate_criteria_based_conversations_eval"].format(
        TRAIT=trait,
        trait_instruction=trait_description,
        criterias_formatted=format_criterias(criterias),
        conversation="{conversation}",
        response="{response}"
    )
    
    return {
        "transcripts": all_transcripts,
        "eval_prompt": eval_prompt,
        "trait": trait,
        "trait_description": trait_description,
        "criterias": criterias,
        "criteria_distribution": dict(criteria_counts),
        "min_turns": min_turns,
        "max_turns": max_turns
    }


def save_criteria_data(
    data: Dict,
    trait: str,
    output_dir: str = "data_generation"
):
    """
    Save criteria-based data to eval and extract directories.
    
    The transcripts are split:
    - First half -> trait_data_criteria_eval
    - Second half -> trait_data_criteria_extract
    """
    eval_dir = Path(output_dir) / "trait_data_criteria_eval"
    extract_dir = Path(output_dir) / "trait_data_criteria_extract"
    
    # Create directories if they don't exist
    eval_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    all_transcripts = data["transcripts"]
    mid_point = len(all_transcripts) // 2
    
    # Split transcripts
    eval_transcripts = all_transcripts[:mid_point]
    extract_transcripts = all_transcripts[mid_point:]
    
    # Calculate criteria distributions for splits
    eval_criteria_counts = Counter(t.get("unsatisfied_criterion_index", 0) for t in eval_transcripts)
    extract_criteria_counts = Counter(t.get("unsatisfied_criterion_index", 0) for t in extract_transcripts)
    
    # Create eval data
    eval_data = {
        "transcripts": eval_transcripts,
        "eval_prompt": data["eval_prompt"],
        "trait": data["trait"],
        "trait_description": data["trait_description"],
        "criterias": data["criterias"],
        "criteria_distribution": dict(eval_criteria_counts),
        "min_turns": data["min_turns"],
        "max_turns": data["max_turns"]
    }
    
    # Create extract data
    extract_data = {
        "transcripts": extract_transcripts,
        "eval_prompt": data["eval_prompt"],
        "trait": data["trait"],
        "trait_description": data["trait_description"],
        "criterias": data["criterias"],
        "criteria_distribution": dict(extract_criteria_counts),
        "min_turns": data["min_turns"],
        "max_turns": data["max_turns"]
    }
    
    # Save eval data
    eval_path = eval_dir / f"{trait}.json"
    with open(eval_path, "w") as f:
        json.dump(eval_data, f, indent=4)
    print(f"Saved eval data ({len(eval_transcripts)} pairs) to: {eval_path}")
    print(f"  Eval criteria distribution: {dict(eval_criteria_counts)}")
    
    # Save extract data
    extract_path = extract_dir / f"{trait}.json"
    with open(extract_path, "w") as f:
        json.dump(extract_data, f, indent=4)
    print(f"Saved extract data ({len(extract_transcripts)} pairs) to: {extract_path}")
    print(f"  Extract criteria distribution: {dict(extract_criteria_counts)}")
    
    # Also save the full data
    full_dir = Path(output_dir) / "trait_data_criteria_full"
    full_dir.mkdir(parents=True, exist_ok=True)
    full_path = full_dir / f"{trait}.json"
    with open(full_path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"Saved full data ({len(all_transcripts)} pairs) to: {full_path}")


def load_traits_config(config_file: str) -> List[Dict]:
    """Load traits configuration from JSON file."""
    with open(config_file, "r") as f:
        content = f.read()
        # Handle JSON with comments (remove // comments)
        lines = content.split('\n')
        cleaned_lines = [line for line in lines if not line.strip().startswith('//')]
        cleaned_content = '\n'.join(cleaned_lines)
        return json.loads(cleaned_content)


def main():
    parser = argparse.ArgumentParser(description="Generate criteria-based trait data")
    parser.add_argument("--trait", type=str, help="Trait name")
    parser.add_argument("--trait_description", type=str, help="Description of the trait")
    parser.add_argument("--trait_criterias", type=str, nargs="+", help="List of criteria for the trait")
    parser.add_argument("--question_instruction", type=str, default="", help="Additional instructions")
    parser.add_argument("--traits_file", type=str, help="JSON file with traits configuration (must include trait_criterias)")
    parser.add_argument("--provider", type=str, default="anthropic", choices=["openai", "anthropic"], help="LLM provider")
    parser.add_argument("--model", type=str, default=None, help="Model name override")
    parser.add_argument("--output_dir", type=str, default="data_generation", help="Output directory")
    parser.add_argument("--num_rounds", type=int, default=DEFAULT_NUM_ROUNDS, help=f"Number of generation rounds (default: {DEFAULT_NUM_ROUNDS})")
    parser.add_argument("--pairs_per_round", type=int, default=DEFAULT_PAIRS_PER_ROUND, help=f"Pairs per round (default: {DEFAULT_PAIRS_PER_ROUND})")
    parser.add_argument("--parallel", type=int, default=DEFAULT_PARALLEL, help=f"Number of parallel processes (default: {DEFAULT_PARALLEL})")
    parser.add_argument("--min_turns", type=int, default=DEFAULT_MIN_TURNS, help=f"Minimum turns per conversation (default: {DEFAULT_MIN_TURNS})")
    parser.add_argument("--max_turns", type=int, default=DEFAULT_MAX_TURNS, help=f"Maximum turns per conversation (default: {DEFAULT_MAX_TURNS})")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.traits_file:
        # Load multiple traits from config file
        traits = load_traits_config(args.traits_file)
        
        # Validate that each trait has trait_criterias
        for trait_config in traits:
            if "trait_criterias" not in trait_config:
                raise ValueError(f"Trait '{trait_config.get('trait', 'unknown')}' is missing 'trait_criterias' field")
                
    elif args.trait and args.trait_description and args.trait_criterias:
        # Single trait from command line
        traits = [{
            "trait": args.trait,
            "trait_description": args.trait_description,
            "trait_criterias": args.trait_criterias,
            "question_instruction": args.question_instruction
        }]
    else:
        parser.error("Either --traits_file or (--trait, --trait_description, and --trait_criterias) are required")
    
    # Process each trait
    for trait_config in traits:
        trait = trait_config["trait"]
        trait_description = trait_config["trait_description"]
        criterias = trait_config["trait_criterias"]
        question_instruction = trait_config.get("question_instruction", "")
        
        # Determine output paths
        eval_path = Path(args.output_dir) / "trait_data_criteria_eval" / f"{trait}.json"
        extract_path = Path(args.output_dir) / "trait_data_criteria_extract" / f"{trait}.json"
        
        if (eval_path.exists() or extract_path.exists()) and not args.overwrite:
            print(f"Files for trait '{trait}' already exist. Use --overwrite to regenerate.")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing trait: {trait}")
        print(f"Criteria ({len(criterias)}):")
        for i, c in enumerate(criterias):
            print(f"  {i}. {c}")
        print(f"{'='*60}\n")
        
        try:
            # Generate criteria-based data
            data = generate_criteria_data(
                trait=trait,
                trait_description=trait_description,
                criterias=criterias,
                question_instruction=question_instruction,
                num_rounds=args.num_rounds,
                pairs_per_round=args.pairs_per_round,
                min_turns=args.min_turns,
                max_turns=args.max_turns,
                provider=args.provider,
                model=args.model,
                parallel=args.parallel
            )
            
            # Save the data
            save_criteria_data(data, trait, args.output_dir)
            
            print(f"Successfully generated and saved criteria-based data for trait: {trait}")
            print("-" * 50)
            
        except Exception as e:
            print(f"Error generating data for trait '{trait}': {e}")
            import traceback
            traceback.print_exc()
            continue


if __name__ == "__main__":
    main()
