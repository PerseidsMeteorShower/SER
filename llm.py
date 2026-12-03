import asyncio
import httpx
import json
import os
from urllib.parse import quote, urlencode


with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"),
          "r", encoding="utf-8") as config_file:
    config = json.load(config_file)
API_KEY = config["api_key"]
AZURE_ENDPOINT = (
    config["azure_endpoint"].rstrip("/")
    + "/openai/deployments/" + quote(config["deployment"], safe="")
    + "/chat/completions?" + urlencode({"api-version": config["api_version"]})
)


async def llm_async(full_question, examples):
    max_retries = 100
    retry_delay = 10
    filtered_bool = False

    messages = []
    for example in examples:
        user_message = {"role": "user", "content": example[0]}
        assistant_message = {"role": "assistant", "content": json.dumps(example[1])}
        messages.append(user_message)
        messages.append(assistant_message)
    messages.append({"role": "user", "content": full_question})

    for i in range(max_retries):
        try:
            api_key = API_KEY
            endpoint = AZURE_ENDPOINT
            headers = {
                "Content-Type": "application/json",
                "api-key": api_key
            }
            payload = {
                "messages": messages,
                "temperature": 0.0
            }

            async with httpx.AsyncClient() as client:
                response = await client.post(endpoint, headers=headers, json=payload, timeout=60)
                response.raise_for_status()
                result = response.json()
                contents = result["choices"][0]["message"]["content"]

            pass
        except Exception as e:
            error_message = str(e)
            
            if "Error code: 400" in error_message and "content_filter" in error_message:
                contents = 'filtered'
                print('filtered')
                filtered_bool = True
                break
            elif "400" in error_message:
                contents = 'filtered 400'
                print('filtered 400')
                filtered_bool = True
                break
            
            
            else:
                print(f"error:", error_message)
                if i < max_retries - 1:
                    print(f"Retrying after {retry_delay} seconds...")
                    await asyncio.sleep(retry_delay)
                    print(f"Attempting retry #{i+2}...")
                else:
                    print("Maximum retry limit reached, exit program.")
                    contents = error_message
                    filtered_bool = True
                    break
        else:
            break

    return contents, filtered_bool, messages
