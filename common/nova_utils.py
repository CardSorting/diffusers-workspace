def get_model_config(model_name: str, user_prompt: str, user_negative_prompt: str) -> dict:
    """
    Returns model-specific defaults and processes prompts with activation tags.
    """
    config = {
        "prompt": user_prompt,
        "negative_prompt": user_negative_prompt,
        "steps": 30, # Default
        "cfg": 7.0,  # Default
        "scheduler": "Euler a", # Default
        "hires_fix": False
    }

    if model_name == "nova-furry-xl":
        activation_prompt = (
            "masterpiece, best quality, amazing quality, very aesthetic, high resolution, "
            "ultra-detailed, absurdres, newest, scenery, furry, anthro, detailed fluffy fur, volumetric lighting"
        )
        activation_negative = (
            "human, multiple tails, modern, recent, old, oldest, graphic, cartoon, text, painting, crayon, "
            "graphite, abstract, glitch, deformed, mutated, ugly, disfigured, long body, lowres, bad anatomy, "
            "bad hands, missing fingers, extra digits, fewer digits, cropped, very displeasing, "
            "(worst quality, bad quality:1.2), bad anatomy, sketch, jpeg artifacts, signature, watermark, "
            "username, simple background, conjoined, bad ai-generated"
        )
        
        config["prompt"] = f"{activation_prompt}, {user_prompt}"
        if user_negative_prompt:
             config["negative_prompt"] = f"{user_negative_prompt}, {activation_negative}"
        else:
             config["negative_prompt"] = activation_negative

    elif model_name == "wai-illustrious":
        # Required settings
        config["steps"] = 30 # Range 15-30
        config["cfg"] = 7.0  # Range 5-7
        config["scheduler"] = "Euler a"
        config["hires_fix"] = True # Enable custom high-res workflow
        
        # User specified prompts
        activation_prompt = "masterpiece,best quality,amazing quality"
        activation_negative = "bad quality,worst quality,worst detail,sketch,censor"
        
        config["prompt"] = f"{user_prompt}, {activation_prompt}"
        if user_negative_prompt:
             config["negative_prompt"] = f"{user_negative_prompt}, {activation_negative}"
        else:
             config["negative_prompt"] = activation_negative


    return config

