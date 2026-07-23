from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import os

app = Flask(__name__)
CORS(app)

# ==================== КОНФИГ (через переменные окружения) ====================
MASTER_KEY = os.getenv('MASTER_KEY')
GITHUB_TOKEN = os.getenv('GITHUB_TOKEN')
ANYAPI_KEY = os.getenv('ANYAPI_KEY')

GITHUB_URL = "https://models.github.ai/inference/chat/completions"
ANYAPI_URL = "https://api.anyapi.ai/v1/chat/completions"

# ==================== МОДЕЛИ ====================
GITHUB_MODELS = {
    "github/gpt-4.1": "openai/gpt-4.1",
    "github/gpt-4o": "openai/gpt-4o",
    "github/gpt-4o-mini": "openai/gpt-4o-mini",
    "github/phi-4-multimodal": "microsoft/phi-4-multimodal-instruct",
    "github/codestral-2501": "mistral-ai/codestral-2501",
    "github/mistral-small-2503": "mistral-ai/mistral-small-2503"
}

ANYAPI_MODELS = {
    "anyapi/llama-3.3-70b": "meta-llama/llama-3.3-70b-instruct",
    "anyapi/llama-3.1-70b": "meta-llama/llama-3.1-70b-instruct",
    "anyapi/llama-3.1-8b": "meta-llama/llama-3.1-8b-instruct",
    "anyapi/phi-4": "microsoft/phi-4",
    "anyapi/gemma-3-27b": "google/gemma-3-27b-it",
    "anyapi/gemma-3-12b": "google/gemma-3-12b-it",
    "anyapi/qwen-72b": "qwen/qwen-2.5-72b-instruct",
    "anyapi/qwen-7b": "qwen/qwen-2.5-7b-instruct"
}

ALL_MODELS = {**GITHUB_MODELS, **ANYAPI_MODELS}

user_history = {}
MAX_HISTORY = 30

def get_history(user_id):
    if user_id not in user_history:
        user_history[user_id] = []
    return user_history[user_id]

def add_to_history(user_id, role, content):
    history = get_history(user_id)
    history.append({"role": role, "content": content})
    if len(history) > MAX_HISTORY:
        history.pop(0)

def clear_history(user_id):
    user_history[user_id] = []

def check_api_key():
    api_key = request.headers.get('X-API-Key')
    return api_key == MASTER_KEY

# ==================== AI ====================
def chat_github(user_id, prompt, model):
    history = get_history(user_id)
    model_full = GITHUB_MODELS.get(model, "openai/gpt-4o")
    
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Content-Type": "application/json"
    }
    
    messages = history + [{"role": "user", "content": prompt}]
    
    data = {
        "model": model_full,
        "messages": messages,
        "max_tokens": 500,
        "temperature": 0.7
    }
    
    try:
        r = requests.post(GITHUB_URL, headers=headers, json=data, timeout=60)
        if r.status_code == 200:
            result = r.json()
            response = result["choices"][0]["message"]["content"]
            add_to_history(user_id, "user", prompt)
            add_to_history(user_id, "assistant", response)
            return {"success": True, "response": response}
        else:
            return {"success": False, "error": f"HTTP {r.status_code}"}
    except Exception as e:
        return {"success": False, "error": str(e)}

def chat_anyapi(user_id, prompt, model):
    history = get_history(user_id)
    model_full = ANYAPI_MODELS.get(model, "meta-llama/llama-3.3-70b-instruct")
    
    headers = {
        "Authorization": f"Bearer {ANYAPI_KEY}",
        "Content-Type": "application/json"
    }
    
    messages = history + [{"role": "user", "content": prompt}]
    
    data = {
        "model": model_full,
        "messages": messages,
        "max_tokens": 500,
        "temperature": 0.7
    }
    
    try:
        r = requests.post(ANYAPI_URL, headers=headers, json=data, timeout=60)
        if r.status_code == 200:
            result = r.json()
            response = result["choices"][0]["message"]["content"]
            add_to_history(user_id, "user", prompt)
            add_to_history(user_id, "assistant", response)
            return {"success": True, "response": response}
        else:
            return {"success": False, "error": f"HTTP {r.status_code}"}
    except Exception as e:
        return {"success": False, "error": str(e)}

def chat_with_fallback(user_id, prompt, model):
    if model in GITHUB_MODELS:
        result = chat_github(user_id, prompt, model)
        if result.get("success"):
            return result
    elif model in ANYAPI_MODELS:
        result = chat_anyapi(user_id, prompt, model)
        if result.get("success"):
            return result
    
    return {"success": False, "error": "Все AI-сервисы недоступны"}

# ==================== ЭНДПОИНТЫ ====================
@app.route('/chat', methods=['POST'])
def chat():
    if not check_api_key():
        return jsonify({"error": "Неверный API-ключ"}), 403
    
    data = request.get_json()
    if not data:
        return jsonify({"error": "Нет данных"}), 400
    
    user_id = data.get('user_id')
    prompt = data.get('prompt', '').strip()
    model = data.get('model', 'github/gpt-4o')
    
    if not user_id:
        return jsonify({"error": "Не указан user_id"}), 400
    
    if not prompt:
        return jsonify({"error": "Пустой запрос"}), 400
    
    if model not in ALL_MODELS:
        return jsonify({
            "error": f"Модель '{model}' не найдена",
            "available_models": list(ALL_MODELS.keys())
        }), 400
    
    result = chat_with_fallback(user_id, prompt, model)
    
    if result.get("success"):
        return jsonify({
            "success": True,
            "response": result["response"],
            "model": model
        })
    else:
        return jsonify({
            "success": False,
            "error": result.get("error", "Неизвестная ошибка")
        }), 503

@app.route('/clear', methods=['POST'])
def clear():
    if not check_api_key():
        return jsonify({"error": "Неверный API-ключ"}), 403
    
    data = request.get_json()
    if not data:
        return jsonify({"error": "Нет данных"}), 400
    
    user_id = data.get('user_id')
    if not user_id:
        return jsonify({"error": "Не указан user_id"}), 400
    
    clear_history(user_id)
    return jsonify({"success": True, "message": "История очищена"})

@app.route('/models', methods=['GET'])
def models():
    if not check_api_key():
        return jsonify({"error": "Неверный API-ключ"}), 403
    
    return jsonify({
        "success": True,
        "models": ALL_MODELS,
        "count": len(ALL_MODELS)
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
