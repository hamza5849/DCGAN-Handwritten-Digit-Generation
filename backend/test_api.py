
import requests
import base64

url = "http://127.0.0.1:5000/generate"

response = requests.post(
    url,
    json={"num_images": 16}
)

if response.status_code == 200:
    data = response.json()

    image_data = base64.b64decode(data["image"])

    with open("api_generated_digits.png", "wb") as file:
        file.write(image_data)

    print("SUCCESS!")
    print("Generated images:", data["num_images"])
    print("Saved: api_generated_digits.png")

else:
    print("ERROR:", response.status_code)
    print(response.text)
