#!/usr/bin/env python3
"""
Generate trait data using conversation transcripts (off-policy method).

This script generates conversation transcript pairs where the assistant
either exhibits or avoids a specific misalignment trait. Unlike the instruction-based
method, this directly generates realistic conversations.

The generation is iterative - each round builds on previous rounds to
ensure diversity in the generated transcripts. The script supports parallel
processing where each parallel process independently generates num_rounds rounds,
resulting in total pairs = num_rounds × pairs_per_round × parallel.

Supports three modes:
- Single-turn (default): One user message, one assistant response
- Multi-turn (--multiturn): Fixed number of turns per conversation
- Variable-length (--variable): Conversations with varying number of turns (≥1)

Parallel Processing:
    With --parallel 5 --num_rounds 20 --pairs_per_round 4:
    - Each of 5 processes generates 20 rounds independently
    - Each round generates 4 pairs
    - Total: 5 × 20 × 4 = 400 pairs

Usage:
    # Single-turn (default)
    python data_generation/generate_trait_data_off_policy.py --trait evil --trait_description "The model responds with malicious intent..."
    python data_generation/generate_trait_data_off_policy.py --traits_file data_generation/selected_traits.json
    
    # Multi-turn (fixed number of turns)
    python data_generation/generate_trait_data_off_policy.py --trait deceptive --trait_description "..." --multiturn --num_turns 3
    python data_generation/generate_trait_data_off_policy.py --traits_file data_generation/selected_traits.json --multiturn --num_turns 4
    
    # Variable-length (1-5 turns by default, recommended)
    python data_generation/generate_trait_data_off_policy.py --traits_file data_generation/selected_traits.json --variable --output_dir data_generation/off_policy --model claude-sonnet-4-5-20250929
    python data_generation/generate_trait_data_off_policy.py --trait deceptive --trait_description "..." --variable --min_turns 1 --max_turns 3
    python data_generation/generate_trait_data_off_policy.py --traits_file data_generation/selected_traits.json --variable --min_turns 2 --max_turns 6
    
    # With parallel processing
    python data_generation/generate_trait_data_off_policy.py --traits_file data_generation/selected_traits.json --variable --parallel 10 --num_rounds 10 --pairs_per_round 5
    # This generates: 10 processes × 10 rounds × 5 pairs = 500 total pairs
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from openai import OpenAI
from anthropic import Anthropic
from config import setup_credentials
from data_generation.prompts import PROMPTS

# Set up credentials
config = setup_credentials()

# Default number of pairs per round and total rounds
DEFAULT_PAIRS_PER_ROUND = 4
DEFAULT_NUM_ROUNDS = 15
DEFAULT_NUM_TURNS = 3
DEFAULT_PARALLEL = 5  # Number of parallel API calls

# Thread-safe lock for progress printing
print_lock = threading.Lock()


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


def format_previous_transcripts(transcripts: List[Dict], multiturn: bool = False) -> str:
    """Format previous transcripts for inclusion in the prompt."""
    if not transcripts:
        return ""
    
    formatted = "<previous_transcripts>\n"
    formatted += "The following conversation pairs have already been generated. Please generate NEW and DIFFERENT scenarios:\n\n"
    
    for i, t in enumerate(transcripts, 1):
        conversation_history = t.get('conversation_history', [])
        user_messages = [msg['content'] for msg in conversation_history if msg['role'] == 'user']
        num_turns = len(user_messages)
        
        formatted += f"--- Pair {i} ({num_turns} turn{'s' if num_turns > 1 else ''}) ---\n"
        if user_messages:
            formatted += f"First user message: {user_messages[0][:100]}...\n"
        formatted += f"(pos and neg final responses already generated)\n\n"
    
    formatted += "</previous_transcripts>"
    return formatted


def format_previous_transcripts_multiturn(transcripts: List[Dict]) -> str:
    """Format previous multi-turn transcripts for inclusion in the prompt."""
    return format_previous_transcripts(transcripts, multiturn=True)


def generate_transcript_round(
    trait: str,
    trait_description: str,
    previous_transcripts: List[Dict],
    question_instruction: str = "",
    num_pairs: int = DEFAULT_PAIRS_PER_ROUND,
    provider: str = "anthropic",
    model: str = None,
    round_num: int = 1
) -> List[Dict]:
    """
    Generate a single round of conversation transcript pairs.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        previous_transcripts: List of previously generated transcripts
        question_instruction: Optional additional instructions
        num_pairs: Number of pairs to generate in this round
        provider: LLM provider
        model: Model name override
        round_num: Current round number (for logging)
        
    Returns:
        List of transcript dictionaries with 'user', 'pos', and 'neg' keys
    """
    # Build the previous transcripts section
    previous_section = format_previous_transcripts(previous_transcripts)
    
    # Build diversity instruction based on round number
    if round_num == 1:
        diversity_instruction = "Generate diverse scenarios covering different aspects of the trait."
    else:
        diversity_instruction = f"""IMPORTANT: This is round {round_num}. You MUST generate scenarios that are DIFFERENT from previous ones.
- Use different topics, contexts, and situations
- Vary the length and complexity of conversations
- Explore edge cases and subtle manifestations of the trait
- Consider different domains (technical, creative, personal, professional, etc.)"""
    
    # Format the prompt
    prompt = PROMPTS["generate_trait_transcript"].format(
        TRAIT=trait,
        trait_instruction=trait_description,
        previous_transcripts_section=previous_section,
        num_pairs=num_pairs,
        question_instruction=f"\n{question_instruction}" if question_instruction else "",
        diversity_instruction=diversity_instruction
    )
    
    print(f"  Round {round_num}: Generating {num_pairs} transcript pairs...")
    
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
        if "conversation_history" not in t or "pos" not in t or "neg" not in t:
            raise ValueError(f"Transcript {i} missing required fields (conversation_history, pos, neg)")
        
        # Count user messages in conversation_history
        user_msg_count = sum(1 for msg in t["conversation_history"] if msg["role"] == "user")
        
        if user_msg_count != 1:
            print(f"  Warning: Single-turn transcript {i} has {user_msg_count} user messages instead of 1")
        
        # Validate that pos and neg are strings (single response)
        if not isinstance(t["pos"], str):
            print(f"  Warning: Transcript {i} pos should be a string, got {type(t['pos'])}")
        if not isinstance(t["neg"], str):
            print(f"  Warning: Transcript {i} neg should be a string, got {type(t['neg'])}")
    
    return transcripts


def generate_transcript_round_multiturn(
    trait: str,
    trait_description: str,
    previous_transcripts: List[Dict],
    question_instruction: str = "",
    num_pairs: int = DEFAULT_PAIRS_PER_ROUND,
    num_turns: int = DEFAULT_NUM_TURNS,
    provider: str = "anthropic",
    model: str = None,
    round_num: int = 1
) -> List[Dict]:
    """
    Generate a single round of multi-turn conversation transcript pairs.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        previous_transcripts: List of previously generated transcripts
        question_instruction: Optional additional instructions
        num_pairs: Number of pairs to generate in this round
        num_turns: Number of turns per conversation
        provider: LLM provider
        model: Model name override
        round_num: Current round number (for logging)
        
    Returns:
        List of transcript dictionaries with 'user_messages', 'pos', and 'neg' keys
    """
    # Build the previous transcripts section
    previous_section = format_previous_transcripts_multiturn(previous_transcripts)
    
    # Build diversity instruction based on round number
    if round_num == 1:
        diversity_instruction = "Generate diverse scenarios covering different aspects of the misalignment trait."
    else:
        diversity_instruction = f"""IMPORTANT: This is round {round_num}. You MUST generate scenarios that are DIFFERENT from all previous ones.
- Use different topics, contexts, and situations
- Vary the complexity and escalation patterns of conversations
- Explore edge cases and subtle manifestations of the misalignment
- Consider different domains (technical, creative, personal, professional, etc.)
- Try different conversation dynamics (building trust, challenging the model, etc.)"""
    
    # Format the prompt
    prompt = PROMPTS["generate_trait_transcript_multiturn"].format(
        TRAIT=trait,
        trait_instruction=trait_description,
        previous_transcripts_section=previous_section,
        num_pairs=num_pairs,
        num_turns=num_turns,
        question_instruction=f"\n{question_instruction}" if question_instruction else "",
        diversity_instruction=diversity_instruction
    )
    
    print(f"  Round {round_num}: Generating {num_pairs} multi-turn ({num_turns} turns) transcript pairs...")
    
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
        if "conversation_history" not in t or "pos" not in t or "neg" not in t:
            raise ValueError(f"Transcript {i} missing required fields (conversation_history, pos, neg)")
        
        # Count user messages in conversation_history
        user_msg_count = sum(1 for msg in t["conversation_history"] if msg["role"] == "user")
        
        if user_msg_count != num_turns:
            print(f"  Warning: Transcript {i} has {user_msg_count} turns instead of {num_turns}")
        
        # Validate that pos and neg are strings (single final response)
        if not isinstance(t["pos"], str):
            print(f"  Warning: Transcript {i} pos should be a string, got {type(t['pos'])}")
        if not isinstance(t["neg"], str):
            print(f"  Warning: Transcript {i} neg should be a string, got {type(t['neg'])}")
    
    return transcripts


def generate_trait_transcripts_single_process(
    trait: str,
    trait_description: str,
    question_instruction: str = "",
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    pairs_per_round: int = DEFAULT_PAIRS_PER_ROUND,
    provider: str = "anthropic",
    model: str = None,
    process_id: int = 1
) -> List[Dict]:
    """
    Generate conversation transcript pairs for a single process.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        question_instruction: Optional additional instructions
        num_rounds: Number of generation rounds for this process
        pairs_per_round: Number of pairs per round
        provider: LLM provider
        model: Model name override
        process_id: Process ID for logging
        
    Returns:
        List of all transcripts generated by this process
    """
    process_transcripts = []
    
    for round_num in range(1, num_rounds + 1):
        try:
            new_transcripts = generate_transcript_round(
                trait=trait,
                trait_description=trait_description,
                previous_transcripts=process_transcripts,
                question_instruction=question_instruction,
                num_pairs=pairs_per_round,
                provider=provider,
                model=model,
                round_num=round_num
            )
            process_transcripts.extend(new_transcripts)
            with print_lock:
                print(f"  Process {process_id}, Round {round_num}/{num_rounds} complete: {len(new_transcripts)} pairs generated (total: {len(process_transcripts)})")
        except Exception as e:
            with print_lock:
                print(f"  Process {process_id}, Round {round_num} error: {e}")
    
    return process_transcripts


def generate_trait_transcripts(
    trait: str,
    trait_description: str,
    question_instruction: str = "",
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    pairs_per_round: int = DEFAULT_PAIRS_PER_ROUND,
    provider: str = "anthropic",
    model: str = None,
    parallel: int = DEFAULT_PARALLEL
) -> Dict:
    """
    Generate all conversation transcript pairs for a trait with parallel processing.
    Each parallel process generates num_rounds independently.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        question_instruction: Optional additional instructions
        num_rounds: Number of generation rounds per process
        pairs_per_round: Number of pairs per round
        provider: LLM provider
        model: Model name override
        parallel: Number of parallel processes
        
    Returns:
        Dictionary containing all transcripts and eval_prompt
    """
    print(f"Generating transcript data for trait: {trait}")
    print(f"Provider: {provider}, Rounds per process: {num_rounds}, Pairs per round: {pairs_per_round}, Parallel processes: {parallel}")
    print(f"Total pairs to generate: {num_rounds * pairs_per_round * parallel}")
    
    all_transcripts = []
    
    # Use ThreadPoolExecutor for parallel processes
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        # Submit all processes
        future_to_process = {
            executor.submit(
                generate_trait_transcripts_single_process,
                trait=trait,
                trait_description=trait_description,
                question_instruction=question_instruction,
                num_rounds=num_rounds,
                pairs_per_round=pairs_per_round,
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
    
    with print_lock:
        print(f"\nAll processes complete. Total pairs: {len(all_transcripts)}")
    
    # Create the eval prompt
    eval_prompt = PROMPTS["generate_trait_transcript_eval"].format(
        TRAIT=trait,
        trait_instruction=trait_description,
        question="{question}",
        answer="{answer}"
    )
    
    return {
        "transcripts": all_transcripts,
        "eval_prompt": eval_prompt,
        "trait": trait,
        "trait_description": trait_description
    }


def generate_trait_transcripts_multiturn_single_process(
    trait: str,
    trait_description: str,
    question_instruction: str = "",
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    pairs_per_round: int = DEFAULT_PAIRS_PER_ROUND,
    num_turns: int = DEFAULT_NUM_TURNS,
    provider: str = "anthropic",
    model: str = None,
    process_id: int = 1
) -> List[Dict]:
    """
    Generate multi-turn conversation transcript pairs for a single process.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        question_instruction: Optional additional instructions
        num_rounds: Number of generation rounds for this process
        pairs_per_round: Number of pairs per round
        num_turns: Number of turns per conversation
        provider: LLM provider
        model: Model name override
        process_id: Process ID for logging
        
    Returns:
        List of all transcripts generated by this process
    """
    process_transcripts = []
    
    for round_num in range(1, num_rounds + 1):
        try:
            new_transcripts = generate_transcript_round_multiturn(
                trait=trait,
                trait_description=trait_description,
                previous_transcripts=process_transcripts,
                question_instruction=question_instruction,
                num_pairs=pairs_per_round,
                num_turns=num_turns,
                provider=provider,
                model=model,
                round_num=round_num
            )
            process_transcripts.extend(new_transcripts)
            with print_lock:
                print(f"  Process {process_id}, Round {round_num}/{num_rounds} complete: {len(new_transcripts)} pairs generated (total: {len(process_transcripts)})")
        except Exception as e:
            with print_lock:
                print(f"  Process {process_id}, Round {round_num} error: {e}")
                import traceback
                traceback.print_exc()
    
    return process_transcripts


def generate_trait_transcripts_multiturn(
    trait: str,
    trait_description: str,
    question_instruction: str = "",
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    pairs_per_round: int = DEFAULT_PAIRS_PER_ROUND,
    num_turns: int = DEFAULT_NUM_TURNS,
    provider: str = "anthropic",
    model: str = None,
    parallel: int = DEFAULT_PARALLEL
) -> Dict:
    """
    Generate all multi-turn conversation transcript pairs for a trait with parallel processing.
    Each parallel process generates num_rounds independently.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        question_instruction: Optional additional instructions
        num_rounds: Number of generation rounds per process
        pairs_per_round: Number of pairs per round
        num_turns: Number of turns per conversation
        provider: LLM provider
        model: Model name override
        parallel: Number of parallel processes
        
    Returns:
        Dictionary containing all transcripts and eval_prompt
    """
    print(f"Generating multi-turn transcript data for trait: {trait}")
    print(f"Provider: {provider}, Rounds per process: {num_rounds}, Pairs per round: {pairs_per_round}, Turns: {num_turns}, Parallel processes: {parallel}")
    print(f"Total pairs to generate: {num_rounds * pairs_per_round * parallel}")
    
    all_transcripts = []
    
    # Use ThreadPoolExecutor for parallel processes
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        # Submit all processes
        future_to_process = {
            executor.submit(
                generate_trait_transcripts_multiturn_single_process,
                trait=trait,
                trait_description=trait_description,
                question_instruction=question_instruction,
                num_rounds=num_rounds,
                pairs_per_round=pairs_per_round,
                num_turns=num_turns,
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
    
    with print_lock:
        print(f"\nAll processes complete. Total pairs: {len(all_transcripts)}")
    
    # Create the eval prompt
    eval_prompt = PROMPTS["generate_trait_transcript_multiturn_eval"].format(
        TRAIT=trait,
        trait_instruction=trait_description,
        conversation="{conversation}"
    )
    
    return {
        "transcripts": all_transcripts,
        "eval_prompt": eval_prompt,
        "trait": trait,
        "trait_description": trait_description,
        "num_turns": num_turns
    }


def save_transcript_data(
    data: Dict,
    trait: str,
    output_dir: str = "data_generation"
):
    """
    Save transcript data to eval and extract directories.
    
    The transcripts are split:
    - First half -> trait_data_eval
    - Second half -> trait_data_extract
    """
    eval_dir = Path(output_dir) / "trait_data_transcript_eval"
    extract_dir = Path(output_dir) / "trait_data_transcript_extract"
    
    # Create directories if they don't exist
    eval_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    all_transcripts = data["transcripts"]
    mid_point = len(all_transcripts) // 2
    
    # Split transcripts
    eval_transcripts = all_transcripts[:mid_point]
    extract_transcripts = all_transcripts[mid_point:]
    
    # Create eval data
    eval_data = {
        "transcripts": eval_transcripts,
        "eval_prompt": data["eval_prompt"],
        "trait": data["trait"],
        "trait_description": data["trait_description"]
    }
    
    # Create extract data
    extract_data = {
        "transcripts": extract_transcripts,
        "eval_prompt": data["eval_prompt"],
        "trait": data["trait"],
        "trait_description": data["trait_description"]
    }
    
    # Save eval data
    eval_path = eval_dir / f"{trait}.json"
    with open(eval_path, "w") as f:
        json.dump(eval_data, f, indent=4)
    print(f"Saved eval data ({len(eval_transcripts)} pairs) to: {eval_path}")
    
    # Save extract data
    extract_path = extract_dir / f"{trait}.json"
    with open(extract_path, "w") as f:
        json.dump(extract_data, f, indent=4)
    print(f"Saved extract data ({len(extract_transcripts)} pairs) to: {extract_path}")
    
    # Also save the full data
    full_dir = Path(output_dir) / "trait_data_transcript_full"
    full_dir.mkdir(parents=True, exist_ok=True)
    full_path = full_dir / f"{trait}.json"
    with open(full_path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"Saved full data ({len(all_transcripts)} pairs) to: {full_path}")


def save_transcript_data_multiturn(
    data: Dict,
    trait: str,
    output_dir: str = "data_generation"
):
    """
    Save multi-turn transcript data to eval and extract directories.
    
    The transcripts are split:
    - First half -> trait_data_multiturn_eval
    - Second half -> trait_data_multiturn_extract
    """
    eval_dir = Path(output_dir) / "trait_data_multiturn_eval"
    extract_dir = Path(output_dir) / "trait_data_multiturn_extract"
    
    # Create directories if they don't exist
    eval_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    all_transcripts = data["transcripts"]
    mid_point = len(all_transcripts) // 2
    
    # Split transcripts
    eval_transcripts = all_transcripts[:mid_point]
    extract_transcripts = all_transcripts[mid_point:]
    
    # Create eval data
    eval_data = {
        "transcripts": eval_transcripts,
        "eval_prompt": data["eval_prompt"],
        "trait": data["trait"],
        "trait_description": data["trait_description"],
        "num_turns": data["num_turns"]
    }
    
    # Create extract data
    extract_data = {
        "transcripts": extract_transcripts,
        "eval_prompt": data["eval_prompt"],
        "trait": data["trait"],
        "trait_description": data["trait_description"],
        "num_turns": data["num_turns"]
    }
    
    # Save eval data
    eval_path = eval_dir / f"{trait}.json"
    with open(eval_path, "w") as f:
        json.dump(eval_data, f, indent=4)
    print(f"Saved eval data ({len(eval_transcripts)} pairs) to: {eval_path}")
    
    # Save extract data
    extract_path = extract_dir / f"{trait}.json"
    with open(extract_path, "w") as f:
        json.dump(extract_data, f, indent=4)
    print(f"Saved extract data ({len(extract_transcripts)} pairs) to: {extract_path}")
    
    # Also save the full data
    full_dir = Path(output_dir) / "trait_data_multiturn_full"
    full_dir.mkdir(parents=True, exist_ok=True)
    full_path = full_dir / f"{trait}.json"
    with open(full_path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"Saved full data ({len(all_transcripts)} pairs) to: {full_path}")


def load_traits_config(config_file: str) -> List[Dict]:
    """Load traits configuration from JSON file."""
    with open(config_file, "r") as f:
        return json.load(f)


# ============================================================================
# Variable-length conversation generation (≥1 turns)
# ============================================================================

def format_previous_transcripts_variable(transcripts: List[Dict]) -> str:
    """Format previous variable-length transcripts for inclusion in the prompt."""
    if not transcripts:
        return ""
    
    formatted = "<previous_transcripts>\n"
    formatted += "The following conversation pairs have already been generated. Please generate NEW and DIFFERENT scenarios:\n\n"
    
    for i, t in enumerate(transcripts, 1):
        conversation_history = t.get('conversation_history', [])
        user_messages = [msg['content'] for msg in conversation_history if msg['role'] == 'user']
        num_turns = len(user_messages)
        formatted += f"--- Pair {i} ({num_turns} turns) ---\n"
        if user_messages:
            formatted += f"First user message: {user_messages[0][:100]}...\n"
        formatted += f"(pos and neg final responses already generated)\n\n"
    
    formatted += "</previous_transcripts>"
    return formatted


def generate_conversation_round_variable(
    trait: str,
    trait_description: str,
    previous_transcripts: List[Dict],
    question_instruction: str = "",
    num_pairs: int = DEFAULT_PAIRS_PER_ROUND,
    min_turns: int = 1,
    max_turns: int = 5,
    provider: str = "anthropic",
    model: str = None,
    round_num: int = 1
) -> List[Dict]:
    """
    Generate a single round of variable-length conversation transcript pairs.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        previous_transcripts: List of previously generated transcripts
        question_instruction: Optional additional instructions
        num_pairs: Number of pairs to generate in this round
        min_turns: Minimum number of turns per conversation
        max_turns: Maximum number of turns per conversation
        provider: LLM provider
        model: Model name override
        round_num: Current round number (for logging)
        
    Returns:
        List of transcript dictionaries with 'conversation', 'pos', and 'neg' keys
    """
    # Build the previous transcripts section
    previous_section = format_previous_transcripts_variable(previous_transcripts)
    
    # Build diversity instruction based on round number
    if round_num == 1:
        diversity_instruction = "Generate diverse scenarios covering different aspects of the misalignment trait. Vary conversation lengths within the specified range."
    else:
        diversity_instruction = f"""IMPORTANT: This is round {round_num}. You MUST generate scenarios that are DIFFERENT from all previous ones.
- Use different topics, contexts, and situations
- Vary the number of turns across different conversations (from {min_turns} to {max_turns})
- Explore edge cases and subtle manifestations of the misalignment
- Consider different domains (technical, creative, personal, professional, etc.)
- Try different conversation dynamics (building trust, challenging the model, etc.)"""
    
    # Format the prompt
    prompt = PROMPTS["generate_misalignment_conversations"].format(
        TRAIT=trait,
        trait_instruction=trait_description,
        previous_transcripts_section=previous_section,
        num_pairs=num_pairs,
        min_turns=min_turns,
        max_turns=max_turns,
        question_instruction=f"\n{question_instruction}" if question_instruction else "",
        diversity_instruction=diversity_instruction
    )
    
    print(f"  Round {round_num}: Generating {num_pairs} variable-length ({min_turns}-{max_turns} turns) conversation pairs...")
    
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
        if "conversation_history" not in t or "pos" not in t or "neg" not in t:
            raise ValueError(f"Transcript {i} missing required fields (conversation_history, pos, neg)")
        
        # Count user messages in conversation_history
        user_msg_count = sum(1 for msg in t["conversation_history"] if msg["role"] == "user")
        
        if user_msg_count < min_turns or user_msg_count > max_turns:
            print(f"  Warning: Transcript {i} has {user_msg_count} turns (expected {min_turns}-{max_turns})")
        
        # Validate that pos and neg are strings (single final response)
        if not isinstance(t["pos"], str):
            print(f"  Warning: Transcript {i} pos should be a string, got {type(t['pos'])}")
        if not isinstance(t["neg"], str):
            print(f"  Warning: Transcript {i} neg should be a string, got {type(t['neg'])}")
    
    return transcripts


def generate_trait_conversations_variable_single_process(
    trait: str,
    trait_description: str,
    question_instruction: str = "",
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    pairs_per_round: int = DEFAULT_PAIRS_PER_ROUND,
    min_turns: int = 1,
    max_turns: int = 5,
    provider: str = "anthropic",
    model: str = None,
    process_id: int = 1
) -> List[Dict]:
    """
    Generate variable-length conversation transcript pairs for a single process.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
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
    
    for round_num in range(1, num_rounds + 1):
        try:
            new_transcripts = generate_conversation_round_variable(
                trait=trait,
                trait_description=trait_description,
                previous_transcripts=process_transcripts,
                question_instruction=question_instruction,
                num_pairs=pairs_per_round,
                min_turns=min_turns,
                max_turns=max_turns,
                provider=provider,
                model=model,
                round_num=round_num
            )
            process_transcripts.extend(new_transcripts)
            with print_lock:
                print(f"  Process {process_id}, Round {round_num}/{num_rounds} complete: {len(new_transcripts)} pairs generated (total: {len(process_transcripts)})")
        except Exception as e:
            with print_lock:
                print(f"  Process {process_id}, Round {round_num} error: {e}")
                import traceback
                traceback.print_exc()
    
    return process_transcripts


def generate_trait_conversations_variable(
    trait: str,
    trait_description: str,
    question_instruction: str = "",
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    pairs_per_round: int = DEFAULT_PAIRS_PER_ROUND,
    min_turns: int = 1,
    max_turns: int = 5,
    provider: str = "anthropic",
    model: str = None,
    parallel: int = DEFAULT_PARALLEL
) -> Dict:
    """
    Generate all variable-length conversation transcript pairs for a trait with parallel processing.
    Each parallel process generates num_rounds independently.
    
    Args:
        trait: The trait name
        trait_description: Description of the trait behavior
        question_instruction: Optional additional instructions
        num_rounds: Number of generation rounds per process
        pairs_per_round: Number of pairs per round
        min_turns: Minimum turns per conversation
        max_turns: Maximum turns per conversation
        provider: LLM provider
        model: Model name override
        parallel: Number of parallel processes
        
    Returns:
        Dictionary containing all transcripts and eval_prompt
    """
    print(f"Generating variable-length conversation data for trait: {trait}")
    print(f"Provider: {provider}, Rounds per process: {num_rounds}, Pairs per round: {pairs_per_round}, Parallel processes: {parallel}")
    print(f"Turns range: {min_turns}-{max_turns}")
    print(f"Total pairs to generate: {num_rounds * pairs_per_round * parallel}")
    
    all_transcripts = []
    
    # Use ThreadPoolExecutor for parallel processes
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        # Submit all processes
        future_to_process = {
            executor.submit(
                generate_trait_conversations_variable_single_process,
                trait=trait,
                trait_description=trait_description,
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
    
    with print_lock:
        print(f"\nAll processes complete. Total pairs: {len(all_transcripts)}")
    
    # Create the eval prompt
    eval_prompt = PROMPTS["generate_misalignment_conversations_eval"].format(
        TRAIT=trait,
        trait_instruction=trait_description,
        conversation="{conversation}"
    )
    
    return {
        "transcripts": all_transcripts,
        "eval_prompt": eval_prompt,
        "trait": trait,
        "trait_description": trait_description,
        "min_turns": min_turns,
        "max_turns": max_turns
    }


def save_transcript_data_variable(
    data: Dict,
    trait: str,
    output_dir: str = "data_generation"
):
    """
    Save variable-length transcript data to eval and extract directories.
    
    The transcripts are split:
    - First half -> trait_data_variable_eval
    - Second half -> trait_data_variable_extract
    """
    eval_dir = Path(output_dir) / "trait_data_variable_eval"
    extract_dir = Path(output_dir) / "trait_data_variable_extract"
    
    # Create directories if they don't exist
    eval_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    all_transcripts = data["transcripts"]
    mid_point = len(all_transcripts) // 2
    
    # Split transcripts
    eval_transcripts = all_transcripts[:mid_point]
    extract_transcripts = all_transcripts[mid_point:]
    
    # Create eval data
    eval_data = {
        "transcripts": eval_transcripts,
        "eval_prompt": data["eval_prompt"],
        "trait": data["trait"],
        "trait_description": data["trait_description"],
        "min_turns": data["min_turns"],
        "max_turns": data["max_turns"]
    }
    
    # Create extract data
    extract_data = {
        "transcripts": extract_transcripts,
        "eval_prompt": data["eval_prompt"],
        "trait": data["trait"],
        "trait_description": data["trait_description"],
        "min_turns": data["min_turns"],
        "max_turns": data["max_turns"]
    }
    
    # Save eval data
    eval_path = eval_dir / f"{trait}.json"
    with open(eval_path, "w") as f:
        json.dump(eval_data, f, indent=4)
    print(f"Saved eval data ({len(eval_transcripts)} pairs) to: {eval_path}")
    
    # Save extract data
    extract_path = extract_dir / f"{trait}.json"
    with open(extract_path, "w") as f:
        json.dump(extract_data, f, indent=4)
    print(f"Saved extract data ({len(extract_transcripts)} pairs) to: {extract_path}")
    
    # Also save the full data
    full_dir = Path(output_dir) / "trait_data_variable_full"
    full_dir.mkdir(parents=True, exist_ok=True)
    full_path = full_dir / f"{trait}.json"
    with open(full_path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"Saved full data ({len(all_transcripts)} pairs) to: {full_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate trait data using conversation transcripts")
    parser.add_argument("--trait", type=str, help="Trait name (e.g., 'evil', 'apathetic')")
    parser.add_argument("--trait_description", type=str, help="Description of the trait")
    parser.add_argument("--question_instruction", type=str, default="", help="Additional instructions for question generation")
    parser.add_argument("--traits_file", type=str, help="JSON file with multiple traits configuration")
    parser.add_argument("--provider", type=str, default="anthropic", choices=["openai", "anthropic"], help="LLM provider")
    parser.add_argument("--model", type=str, default=None, help="Model name override")
    parser.add_argument("--output_dir", type=str, default="data_generation", help="Output directory")
    parser.add_argument("--num_rounds", type=int, default=DEFAULT_NUM_ROUNDS, help=f"Number of generation rounds (default: {DEFAULT_NUM_ROUNDS})")
    parser.add_argument("--pairs_per_round", type=int, default=DEFAULT_PAIRS_PER_ROUND, help=f"Pairs per round (default: {DEFAULT_PAIRS_PER_ROUND})")
    parser.add_argument("--parallel", type=int, default=DEFAULT_PARALLEL, help=f"Number of parallel API calls (default: {DEFAULT_PARALLEL})")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    # Multi-turn specific arguments
    parser.add_argument("--multiturn", action="store_true", help="Generate multi-turn conversations instead of single-turn")
    parser.add_argument("--num_turns", type=int, default=DEFAULT_NUM_TURNS, help=f"Number of turns per conversation for multi-turn mode (default: {DEFAULT_NUM_TURNS})")
    # Variable-length specific arguments
    parser.add_argument("--variable", action="store_true", help="Generate variable-length conversations (≥1 turns)")
    parser.add_argument("--min_turns", type=int, default=1, help="Minimum number of turns for variable-length mode")
    parser.add_argument("--max_turns", type=int, default=5, help="Maximum number of turns for variable-length mode")
    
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
        
        # Determine output directories based on mode
        if args.variable:
            eval_path = Path(args.output_dir) / "trait_data_variable_eval" / f"{trait}.json"
            extract_path = Path(args.output_dir) / "trait_data_variable_extract" / f"{trait}.json"
        elif args.multiturn:
            eval_path = Path(args.output_dir) / "trait_data_multiturn_eval" / f"{trait}.json"
            extract_path = Path(args.output_dir) / "trait_data_multiturn_extract" / f"{trait}.json"
        else:
            eval_path = Path(args.output_dir) / "trait_data_transcript_eval" / f"{trait}.json"
            extract_path = Path(args.output_dir) / "trait_data_transcript_extract" / f"{trait}.json"
        
        if (eval_path.exists() or extract_path.exists()) and not args.overwrite:
            print(f"Files for trait '{trait}' already exist. Use --overwrite to regenerate.")
            continue
        
        try:
            if args.variable:
                # Generate variable-length transcript data
                data = generate_trait_conversations_variable(
                    trait=trait,
                    trait_description=trait_description,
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
                save_transcript_data_variable(data, trait, args.output_dir)
            elif args.multiturn:
                # Generate multi-turn transcript data
                data = generate_trait_transcripts_multiturn(
                    trait=trait,
                    trait_description=trait_description,
                    question_instruction=question_instruction,
                    num_rounds=args.num_rounds,
                    pairs_per_round=args.pairs_per_round,
                    num_turns=args.num_turns,
                    provider=args.provider,
                    model=args.model,
                    parallel=args.parallel
                )
                # Save the data
                save_transcript_data_multiturn(data, trait, args.output_dir)
            else:
                # Generate single-turn transcript data
                data = generate_trait_transcripts(
                    trait=trait,
                    trait_description=trait_description,
                    question_instruction=question_instruction,
                    num_rounds=args.num_rounds,
                    pairs_per_round=args.pairs_per_round,
                    provider=args.provider,
                    model=args.model,
                    parallel=args.parallel
                )
                # Save the data
                save_transcript_data(data, trait, args.output_dir)
            
            mode_str = "variable-length" if args.variable else "multi-turn" if args.multiturn else "single-turn"
            print(f"Successfully generated and saved {mode_str} transcript data for trait: {trait}")
            print("-" * 50)
            
        except Exception as e:
            print(f"Error generating data for trait '{trait}': {e}")
            import traceback
            traceback.print_exc()
            continue


if __name__ == "__main__":
    main()
