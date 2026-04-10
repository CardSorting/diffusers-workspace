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
    """Phase 9: Deep Heuristic Intelligence via Semantic Mapping."""
    p = prompt.lower()
    
    def has_any(keywords):
        return any(re.search(rf"\b{k}\b", p) for k in keywords)

    # Subject detection for scenery logic
    is_character = has_any(["girl", "boy", "man", "woman", "person", "human", "character", "solo", "1girl", "1boy", "anthro", "furry"])

    return {
        "style": (
            "anime" if has_any(["anime", "manga", "illustrious", "cel shaded", "2d", "vibrant anime"]) else
            "photo" if has_any(["photograph", "real life", "dslr", "4k", "raw photo", "8k", "highres photo"]) else
            "pixel" if has_any(["pixel", "8-bit", "16-bit", "pixel art"]) else
            "sketch" if has_any(["sketch", "pencil", "charcoal", "drawing", "monochrome sketch"]) else
            "oil" if has_any(["oil painting", "canvas", "impasto", "textured painting"]) else
            "unknown"
        ),
        "subject": (
            "character" if is_character else
            "architecture" if has_any(["building", "city", "house", "interior", "room", "street", "skyscraper"]) else
            "nature" if has_any(["forest", "mountain", "ocean", "river", "tree", "bioluminescent"]) else
            "landscape"
        ),
        "lighting": (
            "neon" if has_any(["neon", "cyberpunk", "glow", "luminescent"]) else
            "dark" if has_any(["dark", "low light", "night", "shadowy", "gloomy"]) else
            "cinematic" if has_any(["cinematic", "dynamic lighting", "volumetric", "god rays", "dramatic lighting"]) else
            "studio" if has_any(["studio lighting", "soft lighting", "backlit", "rim lighting"]) else
            "normal"
        ),
        "composition": (
            "portrait" if has_any(["portrait", "close up", "face", "headshot", "tight shot"]) else
            "wide" if has_any(["wide shot", "landscape", "panoramic", "distant", "aerial shot"]) else
            "normal"
        ),
        "era": (
            "vintage" if has_any(["vintage", "retro", "19th century", "1950s", "antique", "old", "victorian"]) else
            "modern" if has_any(["modern", "futuristic", "cyberpunk", "spaceship", "sci-fi", "contemporary"]) else
            "neutral"
        ),
        "color": (
            "monochrome" if has_any(["monochrome", "grayscale", "black and white", "sketch", "lineart"]) else
            "vibrant" if has_any(["vibrant", "colorful", "neon", "saturated", "technicolor"]) else
            "neutral"
        ),
        "medium": (
            "3d" if has_any(["blender", "unreal engine", "3d render", "cgi", "octane render"]) else
            "origami" if has_any(["origami", "papercut", "clay", "plasticine", "felt"]) else
            "normal"
        ),
        "mood": (
            "horror" if has_any(["horror", "creepy", "dark", "scary", "ghost", "eldritch"]) else
            "cute" if has_any(["cute", "kawaii", "chibi", "adorable", "moe"]) else
            "neutral"
        ),
        "aesthetics": (
            "lofi" if has_any(["lofi", "lo-fi", "vhs", "glitch", "analog", "noise", "grain", "retro-tech"]) else
            "clean"
        ),
        "has_text": has_any(["text", "sign", "logo", "words", "letters", "font"]),
        "is_scenery_mode": has_any(["no humans", "scenery", "landscape", "environment"]) and not is_character,
        "is_short": len(p.split(",")) < 3 and len(p.split(" ")) < 7,
        "is_video_motion": has_any(["motion", "zoom", "panning", "flying", "walking", "moving", "drone shot"]),
        "is_minimalist": len(p.strip().split()) <= 2 # Only 1 or 2 words total
    }

def agentic_dreamer(prompt: str, h: dict, arch: str, modality: str = "image") -> str:
    """Phase 9 Agentic Evolution: Nested Dreaming for Modular Prompt Architecture."""
    
    SUBJECTS = {
        "cat": "majestic feline with intricate fur and glowing eyes",
        "girl": "beautiful aesthetic character with detailed facial features and elegant attire",
        "boy": "handsome aesthetic character with expressive features and modern fashion",
        "human": "a high-fidelity character with complex textures and realistic proportions",
        "character": "a striking aesthetic character with deep personality and intricate detail",
        "landscape": "a breathtaking wide vista with atmospheric perspective and epic scale",
        "city": "an expansive urban environment with complex architecture and deep streets",
        "forest": "a dense ancient woodland with dappled sunlight and bioluminescent fungi",
        "ocean": "a vast rolling sea with crystalline waves and deep turquoise water"
    }
    
    STYLES = {
        "anime": "high-quality japanese animation style with vibrant colors and expressive lineart",
        "photo": "a professional-grade realistic photograph captured with stunning precision",
        "pixel": "exquisite high-resolution pixel art with sharp colors and nostalgic charm",
        "sketch": "a detailed artistic sketch with expressive charcoal strokes and raw energy",
        "oil": "a rich textured oil painting with visible brushstrokes and impasto depth",
        "3d": "a clean high-fidelity 3d render with realistic materials and octane lighting",
        "origami": "an intricate papercraft creation with complex folds and soft paper textures",
        "horror": "a bone-chilling supernatural scene with eerie shadows and unsettling atmosphere"
    }

    ENVIRONMENTS = {
        "cyberpunk": "neon-drenched rain-slicked futuristic streets with volumetric fog",
        "scifi": "advanced interstellar technology and cosmic nebula backgrounds",
        "vintage": "a nostalgic sepia-toned classic world with rustic warmth and grain",
        "nature": "a pristine untouched wilderness with hyper-detailed organic elements"
    }

    # Dreaming Sequence (Phase 9)
    dreamed_subject = None
    for k, v in SUBJECTS.items():
        if k in prompt.lower():
            dreamed_subject = v
            break
    if not dreamed_subject: dreamed_subject = prompt

    dreamed_style = ""
    for k, v in STYLES.items():
        if k in prompt.lower():
            dreamed_style = f" in a {v}"
            break
            
    dreamed_env = ""
    for k, v in ENVIRONMENTS.items():
        if k in prompt.lower():
            dreamed_env = f", set within a {v}"
            break

    # Assemble Final Dreamed Sequence
    dreamed_logic = f"{dreamed_subject}{dreamed_style}{dreamed_env}"

    if modality == "video":
        # Multi-frame motion dreaming
        return f"A cinematically captured video tracking across {dreamed_logic}, featuring subtle motion and fluid transitions."

    if arch == "sdxl":
        return f"{dreamed_logic}, highly detailed, flagship quality, sharp focus, 8k, best quality, masterpiece"
    else:
        # Prose-based dreaming (Flux/SD3)
        return f"A professional, high-fidelity visual of {dreamed_logic}, captured with cinematic precision and stunning artistic detail."

def calculate_dynamic_params(arch: str, h: dict, is_distilled: bool = False) -> tuple:
    """Phase 9: Autonomous Parameter Scaling based on Prompt Complexity."""
    from .config import DEFAULT_SAMPLER_CONFIG
    
    preset = DEFAULT_SAMPLER_CONFIG.get(f"{arch}_distilled" if is_distilled else arch, {})
    steps = preset.get("steps", 30)
    cfg = preset.get("cfg", 7.0)
    
    # Heuristic Adjustments
    if h["is_minimalist"]:
        steps = int(steps * 0.8) # Faster for simple stuff
    elif h["style"] in ["oil", "3d", "photo"]:
        steps = int(steps * 1.2) # More detail for complex mediums
        
    if h["mood"] == "horror":
        cfg += 1.0 # High contrast for horror
    elif h["style"] == "sketch":
        cfg -= 1.0 # Softer for sketches
        
    # Boundary control
    steps = max(4 if is_distilled else 15, min(steps, 60))
    cfg = max(1.0, min(cfg, 12.0))
    
    return steps, cfg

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
    
    # 0. Phase 9: Agentic Omni-Dreaming
    effective_prompt = norm_prompt
    is_distilled = m_config.get("is_distilled", False)
    
    if h["is_minimalist"] or (h["is_short"] and arch != "sdxl"):
        effective_prompt = agentic_dreamer(norm_prompt, h, arch, modality)
    elif arch == "sdxl" and h["is_short"] and "quality" not in norm_prompt:
        effective_prompt = f"{norm_prompt}, {TURBO_BOOSTER}"

    # 0.1 Dynamic Parameter Scaling
    dynamic_steps, dynamic_cfg = calculate_dynamic_params(arch, h, is_distilled)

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
    elif h["subject"] == "nature":
        neg_parts.append("(unnatural plants:1.2), (cluttered environment:1.2)")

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
        "steps": dynamic_steps,
        "cfg": dynamic_cfg,
        "scheduler": m_config.get("scheduler", "Euler a"),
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
        config["cfg"] = 5.5
        config["steps"] = 28
        config["scheduler"] = "Euler a"
        config["prompt"] = normalize_prompt(f"{effective_prompt}, masterpiece, best quality, newest, high resolution, aesthetic, excellent, year 2026")
        config["negative_prompt"] = normalize_prompt(f"{final_negative}, nsfw, worst quality, old, early, low quality, lowres, signature, username, logo, bad hands, mutated hands")
    elif model_name == "nova-3d-cg-xl":
        config["hires_fix"] = True
        config["cfg"] = 7.0
        config["steps"] = 30
        config["prompt"] = normalize_prompt(f"{effective_prompt}, 3d render, cgi, detailed, masterpiece")
        config["negative_prompt"] = normalize_prompt(f"{final_negative}, 2d, sketch, drawing, low quality")

    return config
