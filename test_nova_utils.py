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
    assert "jpeg artifacts" in config["negative_prompt"] # We still want to avoid jpeg artifacts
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

def test_lighting_detection():
    model_name = "generic"
    user_prompt = "a cyberpunk street with neon lights"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "dull" in config["negative_prompt"] # Neon negatives
    assert "natural lighting" in config["negative_prompt"]
    print("Test Passed: Lighting heuristics correct.")

def test_composition_detection():
    model_name = "generic"
    user_prompt = "close up portrait of a man"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "landscape" in config["negative_prompt"] # Portrait negatives
    assert "wide shot" in config["negative_prompt"]
    print("Test Passed: Composition heuristics correct.")

def test_text_conflict_resolution():
    model_name = "generic"
    user_prompt = "a neon sign with text saying hello"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "text" not in config["negative_prompt"] # Should be removed
    assert "watermark" not in config["negative_prompt"] # Sign/Text removes these
    assert "error" not in config["negative_prompt"] # Should be removed in Phase 5 to allow text generation
    print("Test Passed: Text conflict resolution correct.")

def test_turbo_booster():
    model_name = "generic"
    user_prompt = "a cat" # Very short prompt
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "turbo booster" not in config["prompt"] # Shouldn't contain the name variable
    assert "8k" in config["prompt"] # Should be injected
    assert "cinematic" in config["prompt"]
    print("Test Passed: Smart Enhancer (Turbo Booster) injected.")

def test_era_detection():
    model_name = "generic"
    user_prompt = "a 1950s diner"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "digital" in config["negative_prompt"] # Vintage negatives
    assert "futuristic" in config["negative_prompt"]
    print("Test Passed: Era (Vintage) heuristics correct.")

def test_color_detection():
    model_name = "generic"
    user_prompt = "grayscale sketch"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "colorful" in config["negative_prompt"] # Monochrome negatives
    assert "vibrant" in config["negative_prompt"]
    print("Test Passed: Color (Monochrome) heuristics correct.")

def test_medium_detection():
    model_name = "generic"
    user_prompt = "3d render of a robot"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "drawing" in config["negative_prompt"] # 3D Negatives
    assert "anime" in config["negative_prompt"]
    print("Test Passed: Medium (3D) heuristics correct.")

def test_mood_detection():
    model_name = "generic"
    user_prompt = "a cute fluffy bunny"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "horror" in config["negative_prompt"] # Cute Negatives
    assert "blood" in config["negative_prompt"]
    print("Test Passed: Mood (Cute) heuristics correct.")

def test_scenery_mode():
    model_name = "generic"
    user_prompt = "beautiful landscape, mountains, no humans"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "1girl" in config["negative_prompt"] # Scenery Negatives from Safeguard
    assert "face" in config["negative_prompt"]
    print("Test Passed: Scenery Mode Safeguards correct.")

def test_lofi_bypass():
    model_name = "generic"
    user_prompt = "vhs glitch style aesthetic, analog horror"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "jpeg artifacts" not in config["negative_prompt"] # Should be bypassed
    assert "noise" not in config["negative_prompt"]
    assert "censored" not in config["negative_prompt"] # Verified removal of censorship terms
    print("Test Passed: Lo-Fi/Glitch aesthetics bypass correct.")

def test_clean_artifacts():
    model_name = "generic"
    user_prompt = "a beautiful portrait"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "jpeg artifacts" in config["negative_prompt"] # Default artifact negatives applied
    assert "pixelated" in config["negative_prompt"]
    print("Test Passed: Clean artifact negatives applied.")

def test_new_text_logic():
    model_name = "generic"
    user_prompt = "a logo design"
    
    config = nova_utils.get_model_config(model_name, user_prompt, "")
    assert "watermark" not in config["negative_prompt"] # Logo request removes text negatives
    print("Test Passed: Text/Logo safety correct.")

if __name__ == "__main__":
    test_conflict_resolution()
    test_heuristic_pixel_art()
    test_heuristic_sketch()
    test_wai_illustrious_overrides()
    test_lighting_detection()
    test_composition_detection()
    test_text_conflict_resolution()
    test_turbo_booster()
    test_era_detection()
    test_color_detection()
    test_medium_detection()
    test_mood_detection()
    test_scenery_mode()
    test_lofi_bypass()
    test_clean_artifacts()
    test_new_text_logic()
