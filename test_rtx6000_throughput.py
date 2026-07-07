import modal
import time
import asyncio
from common import models

# Connect to the deployed application
app_name = "sdxl-multi-model-rtx6000"
try:
    Model = modal.Cls.from_name(app_name, "OmniInferenceRTX6000")
except Exception as e:
    print(f"Error looking up app '{app_name}'. Make sure you have deployed it first.")
    raise e

async def run_inference(i):
    print(f"[Req {i}] Sending request...")
    start = time.time()
    try:
        # Using a simple prompt
        img_bytes = await Model().process_job.remote.aio(
            job_id=f"test-{i}",
            input_data=models.JobInput(
                prompt="A futuristic RTX6000 GPU chip glowing with power, cyberpunk style, 8k resolution, highly detailed",
                model="sdxl-lightning",
                steps=8,
                width=1024,
                height=1024
            )
        )
        duration = time.time() - start
        print(f"[Req {i}] Finished in {duration:.2f}s")
        return duration
    except Exception as e:
        print(f"[Req {i}] Failed: {e}")
        return None

async def main():
    print("--- Starting RTX6000 Concurrency Test (6 Simultaneous Requests) ---")
    start_total = time.time()
    
    # Launch 6 tasks to max out the Semaphore(2) or queue
    tasks = [run_inference(i) for i in range(6)]
    results = await asyncio.gather(*tasks)
    
    total_time = time.time() - start_total
    successful = [r for r in results if r is not None]
    
    print("\n--- Results ---")
    print(f"Total Wall Time: {total_time:.2f}s")
    if successful:
        avg_time = sum(successful) / len(successful)
        print(f"Average Latency: {avg_time:.2f}s")
        print(f"Effective Throughput: {(len(successful) / total_time) * 60:.2f} images/minute")
    else:
        print("All requests failed.")

if __name__ == "__main__":
    asyncio.run(main())
