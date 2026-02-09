# Create this as src/api/simulate_traffic.py
import requests
import time
import random

API_URL = "http://localhost:8000/predict"

def simulate():
    print("🚀 Starting Real-World Traffic Simulation... (Ctrl+C to stop)")
    while True:
        # Simulate different types of users
        is_fraudulent_scenario = random.random() < 0.1 # 10% chance of "suspicious" data
        
        if is_fraudulent_scenario:
            amount = random.uniform(5000, 15000)
            distance = random.uniform(100, 500)
        else:
            amount = random.uniform(10, 500)
            distance = random.uniform(1, 50)

        payload = {"amount": amount, "distance_from_home": distance}
        
        try:
            start = time.time()
            res = requests.post(API_URL, json=payload)
            latency = (time.time() - start) * 1000
            
            data = res.json()
            status = "🚩 FRAUD" if data["is_fraud"] else "✅ OK   "
            print(f"{status} | Amt: ${amount:7.2f} | Dist: {distance:5.1f}km | Prob: {data['probability']:.4f} | Latency: {latency:.1f}ms")
            
        except Exception as e:
            print(f"❌ Error: {e}")

        time.sleep(random.uniform(0.5, 2.0)) # Random delay between hits

if __name__ == "__main__":
    simulate()