import sys
import os

# Ensure common is in path
sys.path.append(os.path.join(os.path.dirname(__file__), "common"))

import nova_utils

def test_conflict_resolution():
    model_name = "generic"
    # User wants blurry background, so 'blurry' should be removed from universal negatives
    user_prompt = "portrait with blurry background"
    user_neg = ""
    
    config = nova_utils.get_model_config(model_name, user_prompt, user_neg)
    
    assert "blurry" not in config["negative_prompt"]
    assert "(bad quality:1.4)" in config["negative_prompt"]
    print("Test Passed: Conflict resolution removed 'blurry' due to positive prompt.")

def test_heuristic_pixel_art():
    model_name = "generic"
    user_prompt = "retro 8-bit pixel art character"
    user_neg = ""
    
    config = nova_utils.get_model_config(model_name, user_prompt, user_neg)
    
    assert "smooth, gradients" in config["negative_prompt"] # Pixel art negatives matches
    assert "(photographic:1.4)" in config["negative_prompt"]
    assert "lowres" not in config["negative_prompt"] # 'pixel' conflict removes 'lowres'
    assert "(jpeg artifacts:1.3)" in config["negative_prompt"] # We still want to avoid jpeg artifacts
    
    print("Test Passed: Pixel art heuristics correct.")

def test_heuristic_sketch():
    model_name = "generic"
    user_prompt = "pencil sketch of a building"
    user_neg = ""
    
    config = nova_utils.get_model_config(model_name, user_prompt, user_neg)
    
    assert "drawing, sketch" not in config["negative_prompt"] # Conflict resolution should strip these
    assert "color" in config["negative_prompt"] # Sketch negative payload
    assert "(warped walls:1.2)" in config["negative_prompt"] # Architecture detected
    print("Test Passed: Sketch and architecture heuristics correct.")

def test_wai_illustrious_overrides():
    model_name = "wai-illustrious"
    user_prompt = "1girl"
    user_neg = "sketch" # User explicitly adds sketch to negative
    
    config = nova_utils.get_model_config(model_name, user_prompt, user_neg)
    
    assert "sketch" in config["negative_prompt"] # Should persist if user added it and no conflict
    assert "(photorealistic:1.4)" in config["negative_prompt"]
    print("Test Passed: Wai-Illustrious overrides correct.")

if __name__ == "__main__":
    test_conflict_resolution()
    test_heuristic_pixel_art()
    test_heuristic_sketch()
    test_wai_illustrious_overrides()
