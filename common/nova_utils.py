import re

# --- Constants & Payloads ---

UNIVERSAL_QUALITY_NEGATIVE = (
    "(bad quality:1.4), (worst quality:1.4), (low quality:1.3), lowres, "
    "watermark, signature, username, text, error, (jpeg artifacts:1.3), "
    "blurry, out of focus, cropped, cut off, censorship, censored"
)

GENERAL_COHERENCE_NEGATIVE = "(deformed:1.4), (mutated:1.4), disfigured, (glitch:1.2), (mangled:1.2)"

ANATOMY_NEGATIVE = (
    "malformed limbs, missing limbs, extra limbs, floating limbs, "
    "disconnected limbs, extra fingers, missing fingers, fused fingers, "
    "too many fingers, long neck, mutation, mutated hands, mutated feet, "
    "(bad anatomy:1.4), (bad proportions:1.3), conjoined, twin, clones, duplicates"
)

# Style-specific Negatives
ANIME_NEGATIVES = "(photorealistic:1.4), real life, photograph, (3d render:1.3), realistic"
PHOTO_NEGATIVES = "(anime:1.4), (cartoon:1.4), (illustration:1.4), (2d:1.4), drawing, sketch"

# Artistic Style Payloads
PIXEL_ART_NEGATIVES = "smooth, gradients, (photographic:1.4), realistic, high detail"
SKETCH_NEGATIVES = "color, (photorealistic:1.4), smooth, finished, polished"
OIL_PAINTING_NEGATIVES = "digital, clean lines, (photograph:1.4), 3d render"

# --- Utility Functions ---

def normalize_prompt(prompt: str) -> str:
    """Handles lowercase, deduplication, and cleanup of prompt strings."""
    if not prompt: return ""
    tags = [t.strip().lower() for t in prompt.split(",")]
    seen = {}
    unique_tags = []
    for t in tags:
        if not t or t in seen: continue
        seen[t] = True
        unique_tags.append(t)
    return ", ".join(unique_tags)

def resolve_prompt_conflicts(positive: str, negative: str) -> str:
    """
    Removes terms from negative prompt if they are intentionally requested in positive.
    e.g., If user wants 'blurry', we remove 'blurry' from negative.
    """
    pos_lower = positive.lower()
    neg_tags = [t.strip() for t in negative.split(",")]
    resolved_neg = []
    
    # Common contradictory pairs
    conflicts = {
        "blurry": ["blurry", "out of focus", "blur"],
        "sketch": ["sketch", "drawing", "unfinished"],
        "abstract": ["abstract", "glitch", "deformed"],
        "grainy": ["jpeg artifacts", "noise", "grainy"],
        "monochrome": ["monochrome", "grayscale", "black and white"],
        "pixel": ["pixel", "lowres", "pixel art"]
    }
    
    for tag in neg_tags:
        skip = False
        tag_clean = re.sub(r'[\(\):0-9\.]', '', tag).strip().lower() # Strip weights
        
        for pos_key, neg_matches in conflicts.items():
            if pos_key in pos_lower:
                if any(m in tag_clean for m in neg_matches):
                    skip = True
                    break
        
        if not skip:
            resolved_neg.append(tag)
            
    return ", ".join(resolved_neg)

def detect_heuristics(prompt: str) -> dict:
    """Advanced heuristic detection via regex."""
    p = prompt.lower()
    
    def has_any(keywords):
        return any(re.search(rf"\b{k}\b", p) for k in keywords)

    return {
        "style": (
            "anime" if has_any(["anime", "manga", "illustrious", "cel shaded", "2d"]) else
            "photo" if has_any(["photograph", "real life", "dslr", "4k", "raw photo"]) else
            "pixel" if has_any(["pixel", "8-bit", "16-bit", "pixel art"]) else
            "sketch" if has_any(["sketch", "pencil", "charcoal", "drawing"]) else
            "oil" if has_any(["oil painting", "canvas", "impasto"]) else
            "unknown"
        ),
        "subject": (
            "character" if has_any(["girl", "boy", "man", "woman", "person", "human", "character", "solo", "1girl", "1boy"]) else
            "architecture" if has_any(["building", "city", "house", "interior", "room", "street"]) else
            "landscape"
        ),
        "lighting": (
            "neon" if has_any(["neon", "cyberpunk", "glow"]) else
            "dark" if has_any(["dark", "low light", "night", "shadowy"]) else
            "cinematic" if has_any(["cinematic", "dynamic lighting", "volumetric"]) else
            "normal"
        )
    }

def get_model_config(model_name: str, user_prompt: str, user_negative_prompt: str) -> dict:
    """
    Hyper-Advanced prompt processing with conflict resolution and deep heuristics.
    """
    norm_prompt = normalize_prompt(user_prompt)
    norm_user_neg = normalize_prompt(user_negative_prompt)
    
    h = detect_heuristics(norm_prompt)
    
    # 1. Base Strategy
    neg_parts = []
    if norm_user_neg and len(norm_user_neg) >= 3:
        neg_parts.append(norm_user_neg)
    
    neg_parts.append(UNIVERSAL_QUALITY_NEGATIVE)
    
    # 2. Add Coherence based on user intent
    if not norm_user_neg:
        neg_parts.append(GENERAL_COHERENCE_NEGATIVE)
    
    if h["subject"] == "character":
        neg_parts.append(ANATOMY_NEGATIVE)
    elif h["subject"] == "architecture":
        neg_parts.append("(deformed architecture:1.2), (warped walls:1.2), (bending buildings:1.2)")

    # 3. Style Specifics
    if h["style"] == "anime" or "illustrious" in model_name:
        neg_parts.append(ANIME_NEGATIVES)
    elif h["style"] == "photo":
        neg_parts.append(PHOTO_NEGATIVES)
    elif h["style"] == "pixel":
        neg_parts.append(PIXEL_ART_NEGATIVES)
    elif h["style"] == "sketch":
        neg_parts.append(SKETCH_NEGATIVES)
    elif h["style"] == "oil":
        neg_parts.append(OIL_PAINTING_NEGATIVES)

    # 4. Assemble and Resolve Conflicts
    raw_negative = ", ".join([p for p in neg_parts if p])
    resolved_negative = resolve_prompt_conflicts(norm_prompt, raw_negative)
    final_negative = normalize_prompt(resolved_negative)

    config = {
        "prompt": norm_prompt,
        "negative_prompt": final_negative,
        "steps": 30,
        "cfg": 7.0,
        "scheduler": "Euler a",
        "hires_fix": False
    }

    # 5. Model Overrides
    if model_name == "nova-furry-xl":
        config["prompt"] = normalize_prompt(f"masterpiece, best quality, furry, anthro, {norm_prompt}")
        config["negative_prompt"] = normalize_prompt(f"{final_negative}, human, bad ai-generated")
    elif model_name == "wai-illustrious":
        config["hires_fix"] = True
        config["prompt"] = normalize_prompt(f"{norm_prompt}, masterpiece, best quality")
        config["negative_prompt"] = normalize_prompt(f"{final_negative}, worst detail, sketch")

    return config

