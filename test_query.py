import requests

url = "http://127.0.0.1:8000/ask"
payload = {
    "question": "What is the capital of France?" 
}

try:
    response = requests.post(url, json=payload, timeout=10)
    print("Status Code:", response.status_code)
    print("Response JSON:", response.json())
except Exception as e:
    print("Request failed:", e)
