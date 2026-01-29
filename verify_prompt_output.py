import sys
import os

# Ensure common is in path
sys.path.append(os.path.join(os.path.dirname(__file__), "common"))

import nova_utils

def verify_1girl_anime():
    model_name = "wai-illustrious" # Default for anime
    user_prompt = "1girl, anime"
    user_neg = ""
    
    config = nova_utils.get_model_config(model_name, user_prompt, user_neg)
    
    print("-" * 30)
    print(f"INPUT PROMPT: '{user_prompt}'")
    print(f"INPUT NEGATIVE: '{user_neg}'")
    print("-" * 30)
    print(f"FINAL PROMPT: \n{config['prompt']}")
    print("-" * 30)
    print(f"FINAL NEGATIVE PROMPT: \n{config['negative_prompt']}")
    print("-" * 30)

if __name__ == "__main__":
    verify_1girl_anime()
