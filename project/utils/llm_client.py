import os
import base64
import requests
import json
from ..config import LLM_API_KEY, LLM_API_BASE

class LLMClient:
    def __init__(self, api_key=None, base_url=None):
        self.api_key = api_key or LLM_API_KEY
        self.base_url = base_url or LLM_API_BASE
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    def chat_completion(self, model, messages, temperature=0.7, max_tokens=2048, json_mode=False):
        """
        Standard chat completion for text-based models (Planner).
        """
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        # Remove json_mode enforcement for compatibility
        # if json_mode:
        #    payload["response_format"] = {"type": "json_object"}

        try:
            # Mocking the response for demonstration if no real API is reachable
            if self.api_key == "your-api-key-here":
                print(f"[Mock LLM] Calling {model} with {len(messages)} messages.")
                return self._mock_response(model, messages)

            response = requests.post(
                f"{self.base_url}/chat/completions", 
                headers=self.headers, 
                json=payload,
                timeout=60 # Add timeout to prevent hanging
            )
            response.raise_for_status()
            
            # Debug: Print raw response if it's not JSON or empty
            try:
                return response.json()["choices"][0]["message"]["content"]
            except json.JSONDecodeError as jde:
                print(f"JSON Decode Error. Raw response: {response.text}")
                raise jde
        except Exception as e:
            print(f"Error calling LLM API: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"LLM API Response Content: {e.response.text}")
            
            # If the API fails, return a safe fallback instead of None to prevent crashes
            if json_mode:
                return "{}"
            else:
                return "Error: API Call Failed"

    def vision_completion(self, model, prompt, image_path, system_prompt="You are a helpful assistant."):
        """
        Vision-Language Model completion (Pilot).
        Accepts a local image path, converts to base64, and sends to API.
        """
        try:
            with open(image_path, "rb") as image_file:
                 base64_image = base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            print(f"Error reading image: {e}")
            return "Error: Image Read Failed"
        
        # Check if the API supports OpenAI-style Vision payload
        # Some providers (like DashScope/Qwen-VL) might need specific handling
        # For now, we assume standard OpenAI vision format
        
        content_payload = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_image}"
                }
            }
        ]
        
        # NOTE: DashScope Qwen-VL-Max format might require 'content' to be a list for user message.
        # However, standard OpenAI format is exactly as above.
        # But if the server returns 500, it might be due to image size or format.
        # Let's add a check for image size? No, just raw payload.
        # Or maybe the system prompt shouldn't be separate?
        # Qwen-VL typically supports system prompt.
        
        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": content_payload
            }
        ]

        # Call chat completion
        # Note: We don't use self.chat_completion directly because the payload structure for vision 
        # might need to be passed differently (e.g. some libs don't support 'content' as list in generic calls)
        # But here we assume the underlying API handles it.
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.7, # Lowered temp for stability as requested
            "max_tokens": 1024
        }
        
        try:
            if self.api_key == "your-api-key-here":
                return "[[HOVER: 1]] (Mock Vision Response)"

            response = requests.post(
                f"{self.base_url}/chat/completions", 
                headers=self.headers, 
                json=payload,
                timeout=60 # Add timeout
            )
            response.raise_for_status()
            
            try:
                content = response.json()["choices"][0]["message"]["content"]
                if not content:
                    return "[[HOVER: 1]] (Empty Response)"
                return content
            except json.JSONDecodeError as jde:
                print(f"JSON Decode Error (Vision). Raw response: {response.text}")
                raise jde
        except Exception as e:
            print(f"Error calling Vision API: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"Vision API Response Content: {e.response.text}")
            # Return a safe fallback command to keep the drone hovering instead of crashing the script
            return "[[HOVER: 1]] (API Error Fallback)"

    def _encode_image(self, image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def _mock_response(self, model, messages):
        """
        Returns a mock response based on the model type for testing without API keys.
        """
        last_msg = messages[-1]['content']
        if isinstance(last_msg, list): # Vision input
            return json.dumps({
                "vx": 0.5,
                "vy": 0.0,
                "yaw_rate": 0.0,
                "reasoning": "Path is clear ahead."
            })
        else: # Text input (Planner)
            return json.dumps({
                "tasks": [
                    {"action": "takeoff", "target": "none", "params": {"altitude": 5}},
                    {"action": "move_forward", "target": "building", "params": {"distance": 10}}
                ]
            })
