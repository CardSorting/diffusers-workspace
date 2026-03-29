import re

# --- Constants & Payloads ---

# Phase 5: Refined Universal (No Censorship)
UNIVERSAL_QUALITY_NEGATIVE = (
    "(bad quality:1.4), (worst quality:1.4), (low quality:1.3), lowres, "
    "blurry, out of focus, cropped, cut off"
)

# Separated Payloads for Precision Control
ARTIFACT_NEGATIVES = "jpeg artifacts, compression artifacts, dithering, pixelated, noise, grain"
TEXT_NEGATIVES = "watermark, signature, username, text, error, logo, words, letters"
CHROMATIC_NEGATIVES = "chromatic aberration, color fringing"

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

# Composition Payloads
PORTRAIT_NEGATIVES = "landscape, (wide shot:1.2), panoramic, distant, multiple subjects"
LANDSCAPE_NEGATIVES = "portrait, (close up:1.2), macro, face, 1girl, 1boy"

# Lighting Payloads
DARK_NEGATIVES = "(bright:1.2), sunny, overexposed, day, daylight"
NEON_NEGATIVES = "dull, bland, natural lighting, sunlight"
CINEMATIC_NEGATIVES = "flat lighting, plain, boring, (soft lighting:1.2)"

# Phase 3 Payloads
TURBO_BOOSTER = "highly detailed, sharp focus, 8k, cinematic, masterpiece"
VINTAGE_NEGATIVES = "modern, futuristic, digital, 3d render, contemporary"
MODERN_NEGATIVES = "vintage, rustic, antique, wooden, old, retro"
MONOCHROME_NEGATIVES = "color, vibrant, saturation, colorful, chromatic"
VIBRANT_NEGATIVES = "monochrome, bw, dull, washed out, pale, grayscale"

# Phase 4 Payloads
_3D_NEGATIVES = "drawing, sketch, flat, 2d, anime, cartoon, illustration, painting"
ORIGAMI_NEGATIVES = "photorealistic, painting, drawing, sketch, 3d render"
HORROR_NEGATIVES = "cheerful, cute, bright, happy, smile, vibrant, colorful"
CUTE_NEGATIVES = "horror, scary, blood, dark, gloomy, monster, creepy"
SCENERY_NEGATIVES = "1girl, 1boy, person, human, face, body, character, crowd"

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
        "blurry": ["blurry", "out of focus", "blur", "dof"],
        "sketch": ["sketch", "drawing", "unfinished"],
        "abstract": ["abstract", "glitch", "deformed"],
        "grainy": ["jpeg artifacts", "noise", "grainy", "grain"],
        "raw": ["jpeg artifacts", "noise", "grainy", "grain", "bad quality"], # Raw often implies intended noise
        "monochrome": ["monochrome", "grayscale", "black and white"],
        "pixel": ["pixel", "lowres", "pixel art"],
        "text": ["text", "signature", "username", "watermark", "font"],
        "sign": ["text", "signature", "watermark"],
        "logo": ["text", "watermark"]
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

    # Subject detection for scenery logic
    is_character = has_any(["girl", "boy", "man", "woman", "person", "human", "character", "solo", "1girl", "1boy"])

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
            "character" if is_character else
            "architecture" if has_any(["building", "city", "house", "interior", "room", "street"]) else
            "landscape"
        ),
        "lighting": (
            "neon" if has_any(["neon", "cyberpunk", "glow"]) else
            "dark" if has_any(["dark", "low light", "night", "shadowy"]) else
            "cinematic" if has_any(["cinematic", "dynamic lighting", "volumetric"]) else
            "normal"
        ),
        "composition": (
            "portrait" if has_any(["portrait", "close up", "face", "headshot"]) else
            "wide" if has_any(["wide shot", "landscape", "panoramic", "distant"]) else
            "normal"
        ),
        "era": (
            "vintage" if has_any(["vintage", "retro", "19th century", "1950s", "antique", "old"]) else
            "modern" if has_any(["modern", "futuristic", "cyberpunk", "spaceship", "sci-fi"]) else
            "neutral"
        ),
        "color": (
            "monochrome" if has_any(["monochrome", "grayscale", "black and white", "sketch", "lineart"]) else
            "vibrant" if has_any(["vibrant", "colorful", "neon", "saturated"]) else
            "neutral"
        ),
        "medium": (
            "3d" if has_any(["blender", "unreal engine", "3d render", "cgi"]) else
            "origami" if has_any(["origami", "papercut", "clay", "plasticine"]) else
            "normal"
        ),
        "mood": (
            "horror" if has_any(["horror", "creepy", "dark", "scary", "ghost"]) else
            "cute" if has_any(["cute", "kawaii", "chibi", "adorable"]) else
            "neutral"
        ),
        "aesthetics": (
            "lofi" if has_any(["lofi", "lo-fi", "vhs", "glitch", "analog", "noise", "grain"]) else
            "clean"
        ),
        "has_text": has_any(["text", "sign", "logo", "words", "letters", "font"]),
        "is_scenery_mode": has_any(["no humans", "scenery", "landscape", "environment"]) and not is_character,
        "is_short": len(p.split(",")) < 3 and len(p.split(" ")) < 7,
        "is_video_motion": has_any(["motion", "zoom", "panning", "flying", "walking", "moving", "drone shot"]),
        "is_minimalist": len(p.strip().split()) <= 2 # Only 1 or 2 words total
    }

def agentic_dreamer(prompt: str, h: dict, arch: str) -> str:
    """Phase 8 Agentic Evolution: Autonomously expand minimalist prompts."""
    # 2026-era heuristic "dreaming" expansion
    themes = {
        "cat": "majestic feline with intricate fur, glowing eyes, cinematic lighting, masterpiece",
        "girl": "beautiful aesthetic character, detailed facial features, expressive eyes, elegant attire, soft cinematic lighting",
        "boy": "handsome aesthetic character, detailed features, expressive eyes, modern fashion, dynamic lighting",
        "landscape": "breathtaking wide vista, atmospheric perspective, epic scale, hyper-detailed environment, 8k resolution",
        "cyberpunk": "neon-drenched rain-slicked city streets, futuristic technology, cybernetic enhancements, volumetric fog",
        "anime": "high-quality japanese animation style, vibrant colors, expressive lineart, cel-shaded depth, iconic aesthetic",
        "horror": "bone-chilling atmosphere, eerie shadows, supernatural presence, unsettling environment, dark cinematic feel",
        "scifi": "futuristic spacecraft, interstellar travel, advanced alien technology, cosmic nebula background, sharp focus"
    }
    
    dreamed_subject = prompt
    for key, expansion in themes.items():
        if key in prompt.lower():
            dreamed_subject = expansion
            break
            
    if arch == "sdxl":
        # Tag-based dreaming
        return f"{dreamed_subject}, highly detailed, flagship quality, sharp focus, 8k, best quality"
    else:
        # Prose-based dreaming (Flux/SD3/Video)
        return f"A high-fidelity, professional-grade visual of {dreamed_subject}, captured with cinematic precision and stunning artistic detail."

from .config import MODELS_CONFIG

def get_model_config(model_name: str, user_prompt: str, user_negative_prompt: str) -> dict:
    """
    Hyper-Advanced prompt processing with Modality-Aware Heuristics.
    Phase 7: Omni-Modal Support (Image + Video).
    """
    norm_prompt = normalize_prompt(user_prompt)
    norm_user_neg = normalize_prompt(user_negative_prompt)
    
    m_config = MODELS_CONFIG.get(model_name, {"arch": "sdxl", "modality": "image"})
    arch = m_config["arch"]
    modality = m_config["modality"]
    
    h = detect_heuristics(norm_prompt)
    
    # 0. Phase 8: Agentic Dreaming
    effective_prompt = norm_prompt
    if h["is_minimalist"]:
        effective_prompt = agentic_dreamer(norm_prompt, h, arch)
    elif arch == "sdxl":
        if h["is_short"] and "quality" not in norm_prompt and "masterpiece" not in norm_prompt:
            effective_prompt = f"{norm_prompt}, {TURBO_BOOSTER}"
    elif arch in ["flux", "sd3", "cog", "ltx"]:
        if h["is_short"]:
             effective_prompt = f"a high-quality, professional-grade visual of {norm_prompt}, detailed, flagship quality"

    # 1. Base Strategy
    neg_parts = []
    if norm_user_neg and len(norm_user_neg) >= 3:
        neg_parts.append(norm_user_neg)
    
    neg_parts.append(UNIVERSAL_QUALITY_NEGATIVE)
    
    # 2. Add Coherence based on user intent
    if not norm_user_neg:
        neg_parts.append(GENERAL_COHERENCE_NEGATIVE)
    
    if h["is_scenery_mode"]:
        neg_parts.append(SCENERY_NEGATIVES)
    elif h["subject"] == "character":
        neg_parts.append(ANATOMY_NEGATIVE)
    elif h["subject"] == "architecture":
        neg_parts.append("(deformed architecture:1.2), (warped walls:1.2), (bending buildings:1.2)")

    # 3. Phase 5: Artifact Precision & Text Safety
    # Only add artifact negatives if user didn't ask for lofi/glitch aesthetics
    if h["aesthetics"] == "clean":
        neg_parts.append(ARTIFACT_NEGATIVES)
        # Only add chromatic aberration negatives if not specific styles that use it
        if h["style"] not in ["photo", "sketch"] and h["lighting"] not in ["neon", "cinematic"]:
            neg_parts.append(CHROMATIC_NEGATIVES)
            
    # Only add text negatives if user didn't ask for text
    if not h["has_text"]:
        neg_parts.append(TEXT_NEGATIVES)

    # 4. Style Specifics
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

    # 5. Deep Heuristics (Lighting, Comp, Era, Color, Medium, Mood)
    if h["lighting"] == "dark": neg_parts.append(DARK_NEGATIVES)
    elif h["lighting"] == "neon": neg_parts.append(NEON_NEGATIVES)
    elif h["lighting"] == "cinematic": neg_parts.append(CINEMATIC_NEGATIVES)
        
    if h["composition"] == "portrait": neg_parts.append(PORTRAIT_NEGATIVES)
    elif h["composition"] == "wide": neg_parts.append(LANDSCAPE_NEGATIVES)
    
    if h["era"] == "vintage": neg_parts.append(VINTAGE_NEGATIVES)
    elif h["era"] == "modern": neg_parts.append(MODERN_NEGATIVES)
    
    if h["color"] == "monochrome": neg_parts.append(MONOCHROME_NEGATIVES)
    elif h["color"] == "vibrant": neg_parts.append(VIBRANT_NEGATIVES)
    
    if h["medium"] == "3d": neg_parts.append(_3D_NEGATIVES)
    elif h["medium"] == "origami": neg_parts.append(ORIGAMI_NEGATIVES)
    
    if h["mood"] == "horror": neg_parts.append(HORROR_NEGATIVES)
    elif h["mood"] == "cute": neg_parts.append(CUTE_NEGATIVES)

    # 6. Assemble and Resolve Conflicts
    raw_negative = ", ".join([p for p in neg_parts if p])
    resolved_negative = resolve_prompt_conflicts(effective_prompt, raw_negative)
    final_negative = normalize_prompt(resolved_negative)

    config = {
        "prompt": normalize_prompt(effective_prompt),
        "negative_prompt": final_negative,
        "steps": 30,
        "cfg": 7.0,
        "scheduler": "Euler a",
        "hires_fix": False
    }

    # 7. Model Overrides
    if model_name == "nova-furry-xl":
        config["prompt"] = normalize_prompt(f"masterpiece, best quality, furry, anthro, {effective_prompt}")
        config["negative_prompt"] = normalize_prompt(f"{final_negative}, human, bad ai-generated")
    elif model_name == "wai-illustrious":
        config["hires_fix"] = True
        config["prompt"] = normalize_prompt(f"{effective_prompt}, masterpiece, best quality")
        config["negative_prompt"] = normalize_prompt(f"{final_negative}, worst detail, sketch")
    elif model_name == "chenkin-noob-xl":
        config["hires_fix"] = False
        config["cfg"] = 4.0
        config["steps"] = 25
        config["scheduler"] = "FlowMatchEuler"
        config["prompt"] = normalize_prompt(f"{effective_prompt}, masterpiece, best quality, aesthetic")
        config["negative_prompt"] = normalize_prompt(f"{final_negative}, worst quality, normal quality, bad anatomy, low resolution")
    elif model_name == "nova-3d-cg-xl":
        config["hires_fix"] = True
        config["cfg"] = 7.0
        config["steps"] = 30
        config["prompt"] = normalize_prompt(f"{effective_prompt}, 3d render, cgi, detailed, masterpiece")
        config["negative_prompt"] = normalize_prompt(f"{final_negative}, 2d, sketch, drawing, low quality")

    return config
