import json
import os
from datasets import load_dataset
from tqdm import tqdm

def load_cord_pilot(num_samples=50):
    print("Downloading CORD-v2 validation split from Hugging Face...")
    dataset = load_dataset("naver-clova-ix/cord-v2", split="validation")

    raw_img_dir = os.path.join("data", "raw", "cord")
    processed_dir = os.path.join("data", "processed")
    os.makedirs(raw_img_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    unified_records = []
    saved_count = 0

    for idx, item in enumerate(tqdm(dataset, desc="Processing CORD")):
        if saved_count >= num_samples:
            break

        # Parse the ground truth JSON string
        gt_data = json.loads(item["ground_truth"])
        gt_parse = gt_data.get("gt_parse", {})

        # Extract total_price safely
        total_section = gt_parse.get("total", {})
        if isinstance(total_section, list):
            total_section = total_section[0] if total_section else {}
        
        total_price = total_section.get("total_price")
        if not total_price:
            continue  # Skip receipts without a clear total

        # Save receipt image locally
        sample_id = f"cord_{saved_count + 1:04d}"
        img_path = os.path.join(raw_img_dir, f"{sample_id}.png").replace("\\", "/")
        item["image"].save(img_path)

        # Save in our Unified Schema
        record = {
            "sample_id": sample_id,
            "dataset": "CORD",
            "image_path": img_path,
            "question": "What is the total amount?",
            "ground_truth": str(total_price).strip(),
            "field_type": "AMOUNT"
        }
        unified_records.append(record)
        saved_count += 1

    output_json = os.path.join(processed_dir, "cord_pilot.json")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(unified_records, f, indent=2, ensure_ascii=False)

    print(f"\nSUCCESS: Saved {len(unified_records)} receipts to {raw_img_dir}/")
    print(f"Unified benchmark file created at: {output_json}")
    print("\nSample record:")
    print(json.dumps(unified_records[0], indent=2))

if __name__ == "__main__":
    load_cord_pilot(num_samples=50)
    