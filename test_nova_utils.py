import nova_utils

def test_wai_illustrious_config():
    model_name = "wai-illustrious"
    user_prompt = "1girl, solo"
    user_neg = "ugly"
    
    config = nova_utils.get_model_config(model_name, user_prompt, user_neg)
    
    print("Config:", config)
    
    assert "masterpiece,best quality,amazing quality" in config["prompt"]
    assert "bad quality,worst quality" in config["negative_prompt"]
    assert config["steps"] == 30
    assert config["cfg"] == 7.0
    assert config["hires_fix"] is True
    
    print("Test Passed: wai-illustrious config correct.")

def test_other_model_config():
    model_name = "generic"
    user_prompt = "cat"
    user_neg = ""
    
    config = nova_utils.get_model_config(model_name, user_prompt, user_neg)
    
    assert config["prompt"] == "cat"
    assert config["hires_fix"] is False
    
    print("Test Passed: generic model config correct.")

if __name__ == "__main__":
    test_wai_illustrious_config()
    test_other_model_config()
